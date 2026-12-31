//! Run frozen intentions against the same long-term memory API as the daemon.
//! Launched by evaluate.py in a fresh private working directory.
#[path = "../shakespeare/cluster.rs"]
#[allow(dead_code)]
mod cluster;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    fs::{self, File},
    io::Write,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
    time::{Duration, Instant},
};
use tachikoma_blackboard::Blackboard;
use tachikoma_core::{Embedder, Reranker, Save, TextModels};
use tachikoma_models::LocalModels;
use tachikoma_rag::Memory;
use tachikoma_store_pg::PgStore;
use tokio::time::{sleep, timeout};

struct Measured {
    inner: LocalModels,
    documents: AtomicUsize,
    queries: AtomicUsize,
    rankings: AtomicUsize,
    input_bytes: AtomicUsize,
}

impl TextModels for Measured {}

impl Embedder for Measured {
    fn model_id(&self) -> &'static str {
        self.inner.model_id()
    }

    fn documents(&self, passages: Vec<(&str, &str)>) -> Result<Vec<Vec<f32>>> {
        self.documents.fetch_add(1, Relaxed);
        self.inner.documents(passages)
    }

    fn query(&self, text: &str) -> Result<Vec<f32>> {
        self.queries.fetch_add(1, Relaxed);
        self.inner.query(text)
    }
}

impl Reranker for Measured {
    fn rerank(&self, text: &str, candidates: Vec<&str>) -> Result<Vec<f64>> {
        self.rankings.fetch_add(1, Relaxed);
        self.input_bytes.store(
            text.len() + candidates.iter().map(|s| s.len()).sum::<usize>(),
            Relaxed,
        );
        self.inner.rerank(text, candidates)
    }
}

fn memory_error(error: tachikoma_rag::MemoryError) -> anyhow::Error {
    use tachikoma_rag::MemoryError::*;
    match error {
        Inference(e) | Store(e) => e,
        InvalidInput(message) | InvalidRoute(message) => anyhow::anyhow!(message),
        Media(_) | Saturated => anyhow::anyhow!("unexpected media or capacity failure"),
    }
}

async fn ingest(memory: &Memory, save: Save) -> Result<()> {
    let ids: Vec<_> = (1..=save.spans.len())
        .map(|i| format!("{}:{i}", save.source_id))
        .collect();
    let job = memory.save(save).await.map_err(memory_error)?;
    loop {
        let receipt = memory.status(job.job_id).await.map_err(memory_error)?;
        match receipt.status.as_str() {
            "queued" | "running" => sleep(Duration::from_millis(10)).await,
            "succeeded" => {
                ensure!(
                    receipt.passage_ids == ids && receipt.embedding_count as usize == ids.len()
                );
                return Ok(());
            }
            _ => anyhow::bail!("ingestion failed: {:?}", receipt.error),
        }
    }
}

/// Only query text and the requested metadata scope cross the scoring boundary.
async fn search(memory: &Memory, models: &Measured, intent: &Value) -> Result<Value> {
    let request = serde_json::from_value(json!({
        "namespace":"logseq", "scope":"long_term", "mode":"hybrid",
        "query": intent["query"], "filters": {"metadata":intent["metadata"]},
        "top_k":5, "rerank":true,
    }))?;
    let start = Instant::now();
    let response = memory.query(request).await.map_err(memory_error)?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    ensure!(response.degradation_reasons.is_empty() && response.rerank_skipped_reason.is_none());
    let trace = serde_json::to_value(&response.trace)?;
    let pool = trace.as_object().context("missing trace")?;
    let ranked: Vec<_> = pool
        .iter()
        .filter(|(_, t)| t["rerank_score"].is_number())
        .map(|(id, _)| id)
        .collect();
    ensure!(pool.values().any(|t| t["vector_rank"].is_number()));
    ensure!(ranked.len() == pool.len().min(50));
    let hits: Vec<_> = response
        .blocks
        .into_iter()
        .rev()
        .map(|b| b.passage_id)
        .collect();
    Ok(
        json!({"hits":hits,"pool_count":pool.len(),"pool":pool.keys().collect::<Vec<_>>(),"ranked":ranked,"ms":ms,
        "embed":models.queries.swap(0, Relaxed),"rerank":models.rankings.swap(0, Relaxed)}),
    )
}

#[tokio::main]
async fn main() -> Result<()> {
    let selection = std::env::var("LOGSEQ_SELECTION")?;
    let models = Arc::new(Measured {
        inner: LocalModels::load(".")?,
        documents: 0.into(),
        queries: 0.into(),
        rankings: 0.into(),
        input_bytes: 0.into(),
    });
    let cluster = cluster::Cluster::start()?;
    let store = PgStore::connect(&cluster.database()).await?;
    let (mut memory, writer) = Memory::start(
        Arc::new(Blackboard::default()),
        Arc::new(store),
        Some(models.clone()),
    );
    let trial = std::env::var("LOGSEQ_TRIAL").unwrap_or_default();
    if !trial.is_empty() {
        memory.hybrid_trial = serde_json::from_value(json!(trial))?;
    }
    for line in fs::read_to_string("documents.jsonl")?.lines() {
        timeout(
            Duration::from_secs(300),
            ingest(&memory, serde_json::from_str(line)?),
        )
        .await??;
    }
    let warm = search(&memory, &models, &json!({"query":"warm up","metadata":{}})).await?;
    fs::write(
        "setup.json",
        serde_json::to_vec(&json!({
            "document_calls":models.documents.load(Relaxed), "model":models.model_id(),
            "warm_embed":warm["embed"],"warm_rerank":warm["rerank"]
        }))?,
    )?;
    let mut results = File::create_new("results.jsonl")?;
    for (ordinal, line) in fs::read_to_string("intents.jsonl")?.lines().enumerate() {
        let intent: Value = serde_json::from_str(line)?;
        let mut value = search(&memory, &models, &intent).await?;
        // Persist the actual request after timing. No labels enter the worker.
        if !trial.is_empty() {
            value["trial"] = json!(memory.hybrid_trial);
            value["input_bytes"] = json!(models.input_bytes.load(Relaxed));
        }
        value["selection"] = json!(selection);
        value["intent"] = intent;
        value["ordinal"] = ordinal.into();
        writeln!(results, "{value}")?;
    }
    drop(memory);
    writer.await?;
    cluster.stop()
}
