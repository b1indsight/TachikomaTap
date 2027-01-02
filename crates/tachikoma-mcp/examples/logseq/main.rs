//! Run frozen intentions against the same long-term memory API as the daemon.
//! Launched by evaluate.py in a fresh private working directory.
#[path = "../shakespeare/cluster.rs"]
#[allow(dead_code)]
mod cluster;

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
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
use tachikoma_rag::{Chunking, Memory};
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

async fn ingest(memory: &Memory, save: Save, arm: &str) -> Result<Vec<String>> {
    ensure!(
        save.spans.is_empty() == matches!(arm, "recursive" | "recursive-matched"),
        "Unexpected span policy"
    );
    let source = save.source_id.clone();
    let spans = save.spans.len();
    let job = memory.save(save).await.map_err(memory_error)?;
    loop {
        let receipt = memory.status(job.job_id).await.map_err(memory_error)?;
        match receipt.status.as_str() {
            "queued" | "running" => sleep(Duration::from_millis(10)).await,
            "succeeded" => {
                let ids = receipt.passage_ids;
                ensure!(!ids.is_empty() && (!matches!(arm, "" | "spans") || ids.len() == spans));
                ensure!(receipt.embedding_count as usize == ids.len());
                ensure!(
                    ids.iter()
                        .enumerate()
                        .all(|(i, id)| *id == format!("{source}:{}", i + 1))
                );
                return Ok(ids);
            }
            _ => anyhow::bail!("ingestion failed: {:?}", receipt.error),
        }
    }
}

/// Inspect the committed layout once, outside query timing. This database is
/// private to the example and has no concurrent writers after ingestion.
async fn export_layout(database: &str, mut receipts: BTreeSet<String>) -> Result<()> {
    let (client, connection) = tokio_postgres::connect(database, tokio_postgres::NoTls).await?;
    let driver = tokio::spawn(connection);
    let rows = client
        .query(
            "SELECT source_id || ':' || position, row_to_json(layout)::text FROM (
            SELECT source_id, position, revision, parent_id, parent_order, heading_path,
                   start_byte, end_byte, overlap_prefix_len, content, joiner, suffix,
                   passages.metadata AS metadata, parent_title
            FROM shakespeare_demo.documents JOIN shakespeare_demo.passages USING(document_id)
            WHERE namespace='logseq' AND embedding IS NOT NULL
        ) layout ORDER BY source_id, position",
            &[],
        )
        .await?;
    let mut file = File::create_new("layout.jsonl")?;
    for row in rows {
        ensure!(
            receipts.remove(row.get::<_, &str>(0)),
            "Unacknowledged passage"
        );
        writeln!(file, "{}", row.get::<_, &str>(1))?;
    }
    ensure!(receipts.is_empty(), "Missing indexed passage");
    drop(client);
    driver.await??;
    Ok(())
}

/// Only query text and the requested metadata scope cross the scoring boundary.
async fn search(
    memory: &Memory,
    models: &Measured,
    intent: &Value,
    evidence: bool,
    minimum: Option<f64>,
) -> Result<Value> {
    let mut args = json!({
        "namespace":"logseq", "scope":"long_term", "mode":"hybrid",
        "query": intent["query"], "filters": {"metadata":intent["metadata"]},
        "top_k":5, "rerank":true,
    });
    if let Some(cutoff) = minimum {
        ensure!(cutoff.is_finite(), "Expected finite minimum rerank score");
        args["min_rerank_score"] = json!(cutoff);
    }
    let request = serde_json::from_value(args)?;
    // A filtered query may skip the reranker entirely, even after warm-up.
    models.input_bytes.store(0, Relaxed);
    let start = Instant::now();
    let (response, status) = memory
        .query_with_evidence(request)
        .await
        .map_err(memory_error)?;
    let ms = start.elapsed().as_secs_f64() * 1000.;
    ensure!(response.degradation_reasons.is_empty() && response.rerank_skipped_reason.is_none());
    let trace = serde_json::to_value(&response.trace)?;
    let pool = trace.as_object().context("missing trace")?;
    let ranked: Vec<_> = pool
        .iter()
        .filter(|(_, t)| t["rerank_score"].is_number())
        .map(|(id, _)| id)
        .collect();
    // Replay checks the filtered depth against the frozen inventory.
    ensure!(
        (pool.is_empty() && intent["metadata"]["kind"].is_string())
            || pool.values().any(|t| t["vector_rank"].is_number())
    );
    ensure!(ranked.len() == pool.len().min(50));
    let hits: Vec<_> = response
        .blocks
        .into_iter()
        .rev()
        .map(|b| b.passage_id)
        .collect();
    let mut result = json!({
        "hits": hits, "pool_count": pool.len(), "pool": pool.keys().collect::<Vec<_>>(),
        "ranked": ranked, "ms": ms, "embed": models.queries.swap(0, Relaxed),
        "rerank": models.rankings.swap(0, Relaxed)
    });
    if let Some(status) = status {
        ensure!(hits.is_empty() == response.formatted_context.is_empty());
        result["evidence_status"] = json!(status);
    }
    if evidence || minimum.is_some() {
        result["trace"] = trace;
    }
    if evidence {
        result["context"] = response.formatted_context.into();
    }
    Ok(result)
}

#[tokio::main]
async fn main() -> Result<()> {
    let selection = std::env::var("LOGSEQ_SELECTION")?;
    let minimum = std::env::var("LOGSEQ_MIN_RERANK_SCORE").unwrap_or_default();
    let minimum = if minimum.is_empty() {
        None
    } else {
        Some(minimum.parse::<f64>()?)
    };
    let models = Arc::new(Measured {
        inner: LocalModels::load(".")?,
        documents: 0.into(),
        queries: 0.into(),
        rankings: 0.into(),
        input_bytes: 0.into(),
    });
    let cluster = cluster::Cluster::start()?;
    let store = PgStore::connect(&cluster.database()).await?;
    let arm = std::env::var("LOGSEQ_CHUNKING").unwrap_or_default();
    let evidence = !arm.is_empty();
    let chunking = match arm.as_str() {
        "" | "spans" | "recursive-matched" | "recursive" => Chunking::default(),
        "tree" => Chunking::default().with_outline_spans(),
        _ => anyhow::bail!("Unknown chunking policy"),
    };
    let (mut memory, writer) = Memory::with_chunking(
        Arc::new(Blackboard::default()),
        Arc::new(store),
        Some(models.clone()),
        chunking,
    );
    let trial = std::env::var("LOGSEQ_TRIAL").unwrap_or_default();
    if !trial.is_empty() {
        memory.hybrid_trial = serde_json::from_value(json!(trial))?;
    }
    ensure!(!evidence || trial == "control");
    let mut receipts = BTreeSet::new();
    for line in fs::read_to_string("documents.jsonl")?.lines() {
        let ids = timeout(
            Duration::from_secs(300),
            ingest(&memory, serde_json::from_str(line)?, &arm),
        )
        .await??;
        if evidence {
            for id in ids {
                ensure!(receipts.insert(id), "Repeated receipt");
            }
        }
    }
    if evidence {
        export_layout(&cluster.database(), receipts).await?;
    }
    let warm = search(
        &memory,
        &models,
        &json!({"query":"warm up","metadata":{}}),
        false,
        minimum,
    )
    .await?;
    let mut setup = json!({
        "document_calls":models.documents.load(Relaxed), "model":models.model_id(),
        "warm_embed":warm["embed"],"warm_rerank":warm["rerank"]
    });
    if evidence {
        setup["chunking"] = json!(arm);
        setup["defaults"] = json!(chunking);
    }
    fs::write("setup.json", serde_json::to_vec(&setup)?)?;
    let mut results = File::create_new("results.jsonl")?;
    for (ordinal, line) in fs::read_to_string("intents.jsonl")?.lines().enumerate() {
        let intent: Value = serde_json::from_str(line)?;
        let mut value = search(&memory, &models, &intent, evidence, minimum).await?;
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
