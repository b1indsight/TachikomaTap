//! Run all measured queries through the same HTTP endpoint as the smoke test.
mod decompose;

use super::{Client, Cluster, Daemon};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::Path,
    process::Command,
    sync::Arc,
    time::{Duration, Instant},
};
use tachikoma_models::LocalModels;
use tokio::time::timeout;

const TOP_K: usize = 5;
const QUESTIONS: &str = include_str!("questions.tsv");
const ROUTES: [(&str, bool); 4] = [
    ("lexical_bm25", false),
    ("vector", false),
    ("hybrid", false),
    ("hybrid", true),
];

async fn ingest(client: &Client, root: &Path) -> Result<()> {
    let mut counts = BTreeMap::<String, usize>::new();
    let mut total = 0;
    for (i, line) in fs::read_to_string(root.join("sections.jsonl"))
        .context("Run evaluation/prepare.py first")?
        .lines()
        .enumerate()
    {
        let section: Value = serde_json::from_str(line)?;
        let id = section["source_id"]
            .as_str()
            .context("missing source")?
            .to_owned();
        let play = id.split_once(':').context("missing section")?.0;
        let n = section["spans"]
            .as_array()
            .context("missing speech boundaries")?
            .len();
        let expected: Vec<_> = (1..=n).map(|j| format!("{id}:{j}")).collect();
        let job = client
            .save_document(section)
            .await
            .with_context(|| id.clone())?;
        ensure!(
            job["passage_ids"] == json!(expected) && job["embedding_count"] == n,
            "Incomplete section {id}"
        );
        total += n;
        *counts.entry(play.to_owned()).or_default() += n;
        if i % 50 == 0 {
            println!("Ingested {total} speeches through {id}");
        }
    }
    ensure!(
        counts.len() == 37 && total == 31014,
        "Unexpected inventory: {counts:?}"
    );
    println!(
        "{} plays, {total} speeches and embeddings committed",
        counts.len()
    );
    fs::write(
        root.join("coverage.json"),
        serde_json::to_vec_pretty(&counts)?,
    )?;
    Ok(())
}

fn request(text: &str, mode: &str, rerank: bool) -> Value {
    json!({"namespace":"shakespeare-eval","scope":"long_term","mode":mode,
        "query":text,"query_modality":"text","top_k":TOP_K,"rerank":rerank})
}

/// Check the vector path and metadata boundary on a fresh daemon before any writes.
async fn probe(client: &Client) -> Result<Value> {
    let mut args = request("sleep perchance", "vector", false);
    args["filters"] = json!({"metadata":{"play":"The Tragedy of Hamlet, Prince of Denmark"}});
    let result = client.call("memory_query", args).await?;
    let blocks = result["blocks"].as_array().context("missing blocks")?;
    ensure!(
        blocks.len() == 5
            && blocks.iter().all(|b| b["source"]
                .as_str()
                .is_some_and(|s| s.starts_with("hamlet:")))
    );
    Ok(json!([blocks, result["formatted_context"]]))
}

async fn search(client: &Client, q: &str, mode: &str, rerank: bool) -> Result<Value> {
    let args = request(q, mode, rerank);

    let mut result = timeout(Duration::from_secs(180), client.call("memory_query", args)).await??;

    ensure!(result["degraded"] == false, "Degradation in {mode} for {q}");
    if mode != "lexical_bm25" {
        let trace = result["trace"]
            .as_object()
            .context("missing candidate trace")?;
        ensure!(
            trace
                .values()
                .filter(|t| t["vector_rank"].is_number())
                .count()
                == 50,
            "Missing vector pool"
        );
        if rerank {
            ensure!(
                trace
                    .values()
                    .filter(|t| t["rerank_score"].is_number())
                    .count()
                    == 50,
                "Incomplete reranking"
            );
        }
    }
    let blocks = result["blocks"].as_array_mut().context("missing blocks")?;
    blocks.reverse();
    Ok(result)
}

/// Share the measured single request when no split applies. For a split, charge
/// both independent MCP calls and the merge, excluding the control request.
async fn decomposed(client: &Client, q: &str, control: &Value, elapsed: Duration) -> Result<Value> {
    let tick = Instant::now();
    let mut row = json!({"route":"decomposed","question":q});
    if let Some((left, right)) = decompose::split(q) {
        let a = search(client, left, "hybrid", true).await?;
        let b = search(client, right, "hybrid", true).await?;
        let hits = decompose::merge(
            a["blocks"].as_array().unwrap(),
            b["blocks"].as_array().unwrap(),
            TOP_K,
        );
        row["latency_ms"] = json!(tick.elapsed().as_secs_f64() * 1000.0);
        row["hits"] = json!(hits);
        row["subqueries"] = json!([
            {"query":left,"hits":a["blocks"],"trace":a["trace"],"context":a["formatted_context"]},
            {"query":right,"hits":b["blocks"],"trace":b["trace"],"context":b["formatted_context"]}
        ]);
    } else {
        row["latency_ms"] = json!((elapsed + tick.elapsed()).as_secs_f64() * 1000.0);
        row["hits"] = control["blocks"].clone();
        row["trace"] = control["trace"].clone();
    }
    Ok(row)
}

async fn measure(client: &Client, root: &Path) -> Result<()> {
    let mut log = File::create(root.join("retrieval.jsonl"))?;
    let questions: Vec<_> = QUESTIONS
        .lines()
        .skip(1)
        .map(|s| s.rsplit_once('\t').unwrap().1)
        .collect();
    ensure!(questions.len() == 160);
    for (mode, rerank) in ROUTES {
        let label = if rerank { "hybrid_rerank" } else { mode };
        println!("Warming {label}");
        client
            .call(
                "memory_query",
                request("Where does the king speak of fortune?", mode, rerank),
            )
            .await?;
        let start = Instant::now();
        for (i, q) in questions.iter().enumerate() {
            let tick = Instant::now();
            let result = search(client, q, mode, rerank).await?;
            let elapsed = tick.elapsed();
            writeln!(
                log,
                "{}",
                json!({"route":label,"question":q,
                "latency_ms":elapsed.as_secs_f64()*1000.0,
                "context":result["formatted_context"],
                "hits":result["blocks"],"trace":result["trace"]})
            )?;
            if rerank {
                let row = decomposed(client, q, &result, elapsed).await?;
                writeln!(log, "{row}")?;
            }
            if i == 0 || (i + 1) % 10 == 0 {
                println!(
                    "{label} {}/160 in {:.1}s",
                    i + 1,
                    start.elapsed().as_secs_f64()
                );
            }
        }
    }
    Ok(())
}

pub async fn run() -> Result<()> {
    let root = std::env::var("SHAKESPEARE_DATA").unwrap_or_else(|_| "target/shakespeare".into());
    let models = Arc::new(LocalModels::load(&root)?);
    let root = Path::new(&root);
    let cluster = Cluster::start()?;
    let daemon = Daemon::with_models(&cluster.database(), Some(models.clone())).await?;
    let reader = Client::connect(&daemon.url).await?;
    ingest(&reader, root).await?;
    let before = probe(&reader).await?;
    reader.close().await?;
    daemon.stop().await?;
    let daemon = Daemon::with_models(&cluster.database(), Some(models)).await?;
    let editor = Client::connect(&daemon.url).await?;
    ensure!(
        probe(&editor).await? == before,
        "Restart changed vector results"
    );
    measure(&editor, root).await?;
    editor.close().await?;
    daemon.stop().await?;
    cluster.stop()?;
    let python = std::env::var("PYO3_PYTHON").unwrap_or_else(|_| "python3".into());
    let status = Command::new(python)
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/examples/shakespeare/evaluation/score.py"
        ))
        .arg(root)
        .status()?;
    ensure!(status.success(), "Evaluation failed");
    Ok(())
}
