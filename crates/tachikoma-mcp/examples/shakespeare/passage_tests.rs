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

    fn documents(&self, passages: Vec<(&str, &str)>) -> Result<Vec<Vec<f32>>> {
        ensure!(
            !passages.iter().any(|(_, text)| *text == "failure"),
            "injected embedding failure"
        );
        Ok(passages
            .iter()
            .map(|(heading, s)| {
                direction(usize::from(
                    !s.contains("sleep") && !heading.contains("Ophelia"),
                ))
            })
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
    let context = result["formatted_context"].as_str().unwrap();
    ensure!(context.contains("To sleep\nperchance to dream</memory_block>"));
    ensure!(context.contains(r#"passage_id="scene:2" score="1""#));
    query["top_k"] = json!(2);
    let both = client.call("memory_query", query.clone()).await?;
    ensure!(both["blocks"].as_array().unwrap().len() == 2);
    ensure!(both["formatted_context"] == context);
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
    ensure!(
        !result["formatted_context"]
            .as_str()
            .unwrap()
            .contains("dream")
    );
    check_heading_and_overlap(&client).await?;
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn check_heading_and_overlap(client: &Client) -> Result<()> {
    // A repeated multibyte prefix must be removed by character count only in context.
    let mut save = scene("Rose & 月", "月light <falls>");
    save["title"] = json!("Hamlet | Act I & II");
    save["spans"][1]["heading_path"] = json!("Hamlet | Act I & II | Ophelia");
    save["spans"][1]["overlap_prefix_len"] = json!(1);
    client.save_document(save.clone()).await?;

    save["spans"][1]["overlap_prefix_len"] = json!(2);
    let error = client.save_document(save).await.unwrap_err();
    ensure!(error.to_string().contains("Overlap must match"));
    for mode in ["lexical_bm25", "vector"] {
        let mut query = lexical("Ophelia", 1);
        query["mode"] = json!(mode);
        let response = client.call("memory_query", query).await?;
        let hit = &response["blocks"][0];
        ensure!(hit["passage_id"] == "scene:2" && hit["content"] == "月light <falls>");
        ensure!(hit["heading_path"] == "Hamlet | Act I & II | Ophelia");
        let context = response["formatted_context"].as_str().unwrap();
        ensure!(context.contains(r#"heading="Hamlet | Act I &amp; II""#));
        ensure!(context.contains("Rose &amp; 月light &lt;falls&gt;</memory_block>"));
    }
    Ok(())
}

#[tokio::test]
async fn atomic_replacement_and_reranking_before_cutoff() -> Result<()> {
    tokio::time::timeout(std::time::Duration::from_secs(30), scenario()).await?
}
