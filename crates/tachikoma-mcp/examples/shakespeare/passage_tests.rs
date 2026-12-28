//! Deterministic fixtures exercise the model contracts without downloading weights.

use super::{Client, Cluster, Daemon, lexical};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::Arc;
use tachikoma_core::{Embedder, Reranker, TextModels};

struct Fixture;

fn direction(index: usize) -> Vec<f32> {
    let mut vector = vec![0.0; 768];
    vector[index] = 1.0;
    vector
}

impl Embedder for Fixture {
    fn model_id(&self) -> &'static str {
        "test"
    }

    fn documents(&self, _: &str, texts: Vec<&str>) -> Result<Vec<Vec<f32>>> {
        ensure!(!texts.contains(&"failure"), "injected embedding failure");
        Ok(texts
            .iter()
            .map(|s| direction(usize::from(!s.contains("sleep"))))
            .collect())
    }

    fn query(&self, _: &str) -> Result<Vec<f32>> {
        Ok(direction(0))
    }
}

impl Reranker for Fixture {
    fn rerank(&self, query: &str, candidates: Vec<&str>) -> Result<Vec<f64>> {
        ensure!(query != "unavailable", "injected reranker failure");
        Ok(candidates
            .iter()
            .map(|s| if s.contains("dream") { 1.0 } else { 0.0 })
            .collect())
    }
}

impl TextModels for Fixture {}

fn scene(a: &str, b: &str) -> Value {
    let content = format!("{a}\n{b}");
    json!({"namespace":"shakespeare","agent_id":"reader","source_id":"scene",
           "title":"Hamlet","metadata":{"play":"Hamlet"},"content":content,
           "spans":[{"end":a.len(),"metadata":{}},{"end":content.len(),"metadata":{}}]})
}

async fn scenario() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture))).await?;
    let client = Client::connect(&daemon.url).await?;
    let original = scene("To sleep", "perchance to dream");
    let receipt = client.save_document(original.clone()).await?;
    ensure!(
        receipt["passage_ids"] == json!(["scene:1", "scene:2"]) && receipt["embedding_count"] == 2
    );
    ensure!(client.save_document(original).await?["passage_ids"] == receipt["passage_ids"]);

    let mut query = lexical("sleep", 1);
    query["mode"] = json!("hybrid");
    let result = client.call("memory_query", query.clone()).await?;
    ensure!(result["blocks"][0]["passage_id"] == "scene:1");
    let fusion = result["trace"]["scene:1"]["fusion_score"].as_f64().unwrap();
    ensure!((fusion - 2.0 / 61.0).abs() < 1e-12);
    query["rerank"] = json!(true);
    let result = client.call("memory_query", query.clone()).await?;
    ensure!(result["blocks"][0]["passage_id"] == "scene:2" && result["degraded"] == false);
    query["query"] = json!("unavailable");
    let fallback = client.call("memory_query", query.clone()).await?;
    ensure!(
        fallback["degradation_reason"] == "reranker_unavailable" && fallback["degraded"] == true
    );

    let error = client
        .save_document(scene("changed", "failure"))
        .await
        .unwrap_err();
    ensure!(error.to_string().contains("injected embedding failure"));
    for mode in ["lexical_bm25", "vector"] {
        let mut request = lexical("sleep", 5);
        request["mode"] = json!(mode);
        let hit = client.call("memory_query", request.clone()).await?;
        ensure!(hit["blocks"].as_array().unwrap().last().unwrap()["content"] == "To sleep");
        request["filters"] = json!({"metadata":{"play":"Macbeth"}});
        ensure!(client.call("memory_query", request).await?["blocks"] == json!([]));
    }

    let mut vector = lexical("sleep", 5);
    vector["mode"] = json!("vector");
    let before = client.call("memory_query", vector.clone()).await?;
    ensure!(before["blocks"].as_array().unwrap().len() == 2);
    let mut other = vector.clone();
    other["namespace"] = json!("other");
    ensure!(client.call("memory_query", other).await?["blocks"] == json!([]));
    ensure!(client.call("memory_query", vector.clone()).await? == before);

    let mut changed = scene("slings", "arrows");
    changed["content"] = json!("slings");
    changed["spans"].as_array_mut().unwrap().truncate(1);
    client.save_document(changed).await?;
    ensure!(client.call("memory_query", lexical("sleep", 5)).await?["blocks"] == json!([]));
    let result = client.call("memory_query", vector).await?;
    ensure!(
        result["blocks"].as_array().unwrap().len() == 1
            && result["blocks"][0]["content"] == "slings"
            && result["blocks"][0]["score"] == 0.0
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn atomic_replacement_and_reranking_before_cutoff() -> Result<()> {
    tokio::time::timeout(std::time::Duration::from_secs(30), scenario()).await?
}
