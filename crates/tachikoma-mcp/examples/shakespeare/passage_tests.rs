//! Deterministic fixtures exercise the model contracts without downloading weights.

use super::{Client, Cluster, Daemon, lexical};
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use std::sync::Arc;
use tachikoma_core::{Embedder, Reranker, TextModels};
use tokio::sync::Notify;

#[derive(Default)]
struct Fixture {
    encoding: Notify,
    resume: Notify,
}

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
        if passages.iter().any(|(_, text)| *text == "hold documents") {
            self.encoding.notify_one();
            tokio::runtime::Handle::current().block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(15), self.resume.notified())
                    .await
            })?;
        }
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

    fn query(&self, text: &str) -> Result<Vec<f32>> {
        ensure!(!text.contains("offline"), "injected query failure");
        if text.contains("malformed") {
            return Ok(vec![f32::NAN; 768]);
        }
        if text == "sleep replace" {
            self.encoding.notify_one();
            tokio::runtime::Handle::current().block_on(async {
                tokio::time::timeout(std::time::Duration::from_secs(10), self.resume.notified())
                    .await
            })?;
        }
        Ok(direction(0))
    }
}

impl Reranker for Fixture {
    fn rerank(&self, query: &str, candidates: Vec<&str>) -> Result<Vec<f64>> {
        ensure!(!query.contains("unavailable"), "injected reranker failure");
        if query.contains("incomplete") {
            return Ok(vec![]);
        }
        if query == "precision" {
            return Ok(vec![f64::from(0.3608_f32); candidates.len()]);
        }
        if query.contains("Quartz7") {
            return Ok(candidates
                .iter()
                .map(
                    |s| match (s.contains("Quartz7"), query.contains("serial")) {
                        (true, true) => 0.4,
                        (true, false) => 0.39,
                        _ => -0.1,
                    },
                )
                .collect());
        }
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
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture::default()))).await?;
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
    // Include two children with different fusion scores. A degraded
    // listwise pass must leave the complete pre-rerank ordering intact.
    query["query"] = json!("sleep unavailable");
    query["rerank"] = json!(false);
    let fused = client.call("memory_query", query.clone()).await?;
    ensure!(
        fused["blocks"].as_array().unwrap().len() == 2
            && fused["trace"]["scene:1"]["fusion_score"].is_number()
    );
    query["rerank"] = json!(true);
    let fallback = client.call("memory_query", query.clone()).await?;
    ensure!(
        fallback["degradation_reason"] == "reranker_unavailable" && fallback["degraded"] == true
    );
    ensure!(fallback["blocks"] == fused["blocks"] && fallback["trace"] == fused["trace"]);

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
    ensure!(result["blocks"][0]["parent_id"] == receipt["document_id"]);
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

#[tokio::test]
async fn replay_trace_score_as_inclusive_cutoff_over_http() -> Result<()> {
    // Rounding the JSON number up by one ULP used to exclude the very
    // passage whose score a client copied from the preceding response.
    let db = Cluster::start()?;
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture::default()))).await?;
    let client = Client::connect(&daemon.url).await?;
    client.save_document(scene("First", "Second")).await?;
    let mut query = lexical("precision", 2);
    query["mode"] = json!("hybrid");
    query["rerank"] = json!(true);
    let baseline = client.call("memory_query", query.clone()).await?;
    query["min_rerank_score"] = baseline["trace"]["scene:1"]["rerank_score"].clone();
    let gated = client.call("memory_query", query).await?;
    assert_eq!(gated["evidence_status"], "accepted");
    assert_eq!(gated["blocks"], baseline["blocks"]);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn abstain_before_expanding_parents() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture::default()))).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut doc = scene(
        "Quartz7 serial number is printed on the box.",
        "Wind station",
    );
    doc["metadata"] = json!({"kind":"pages"});
    client.save_document(doc).await?;
    let mut query = lexical("Where is the Quartz7 serial number printed?", 5);
    query["mode"] = json!("hybrid");
    query["rerank"] = json!(true);
    query["filters"] = json!({"metadata":{"kind":"pages"}});
    query["min_rerank_score"] = json!(0.4);
    let accepted = client.call("memory_query", query.clone()).await?;
    assert_eq!(accepted["evidence_status"], "accepted");
    assert_eq!(accepted["blocks"].as_array().unwrap().len(), 1);
    assert_eq!(accepted["blocks"][0]["passage_id"], "scene:1");
    assert!(
        accepted["formatted_context"]
            .as_str()
            .unwrap()
            .contains("on the box")
    );

    // A related product mention must not expand the whole document when
    // the requested fact is missing. Failures must remain distinguishable.
    for (text, reason) in [
        ("When does the Quartz7 warranty expire?", None),
        ("Who is the diving instructor?", None),
        ("incomplete", Some("reranker_unavailable")),
        ("offline Quartz7", Some("embedding_unavailable")),
    ] {
        query["query"] = json!(text);
        let result = client.call("memory_query", query.clone()).await?;
        assert_eq!(
            result["evidence_status"],
            if reason.is_some() {
                "unavailable"
            } else {
                "insufficient"
            }
        );
        assert_eq!(result["degraded"], reason.is_some());
        assert_eq!(result["degradation_reason"], json!(reason));
        assert_eq!(result["blocks"], json!([]));
        assert_eq!(result["formatted_context"], "");
        assert_eq!(result["media_attachments"], json!([]));
        assert!(!result["trace"].as_object().unwrap().is_empty());
    }
    query["query"] = json!("Quartz7 warranty");
    let mut legacy = query.clone();
    legacy.as_object_mut().unwrap().remove("min_rerank_score");
    let result = client.call("memory_query", legacy).await?;
    assert!(result.get("evidence_status").is_none());
    assert_eq!(result["blocks"].as_array().unwrap().len(), 2);
    // A non-finite number serialized as null must not disable the cutoff.
    let mut invalid = query.clone();
    invalid["min_rerank_score"] = Value::Null;
    assert!(
        client
            .call("memory_query", invalid)
            .await
            .unwrap_err()
            .to_string()
            .contains("null")
    );
    // Flattening the original request must not let a misspelled cutoff
    // silently turn a gated query into an ordinary search.
    let mut typo = query.clone();
    typo.as_object_mut().unwrap().remove("min_rerank_score");
    typo["min_rerank_socre"] = json!(0.4);
    assert!(
        client
            .call("memory_query", typo)
            .await
            .unwrap_err()
            .to_string()
            .contains("unknown field")
    );
    query["filters"]["metadata"]["kind"] = json!("journals");
    let empty = client.call("memory_query", query.clone()).await?;
    assert_eq!(empty["evidence_status"], "insufficient");
    assert_eq!(empty["trace"], json!({}));
    assert_eq!(empty["formatted_context"], "");
    assert_eq!(empty["degraded"], false);
    query["rerank"] = json!(false);
    assert_eq!(
        client.rejection("memory_query", query).await?["code"],
        "INVALID_QUERY_ROUTING"
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn query_inference_failures() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture::default()))).await?;
    let client = Client::connect(&daemon.url).await?;
    client
        .save_document(scene("To sleep", "perchance to dream"))
        .await?;

    // A model error or invalid output used to masquerade as a database failure.
    for text in ["sleep offline", "sleep malformed"] {
        let mut query = lexical(text, 1);
        query["mode"] = json!("vector");
        let error = client.rejection("memory_query", query.clone()).await?;
        ensure!(error["code"] == "INFERENCE_ERROR", "{error}");
        query["mode"] = json!("hybrid");
        let result = client.call("memory_query", query).await?;
        let trace = &result["trace"]["scene:1"];
        ensure!(
            result["degraded"] == true && result["degradation_reason"] == "embedding_unavailable"
        );
        ensure!(
            trace["lexical_rank"] == 1
                && trace["vector_rank"].is_null()
                && trace["fusion_score"].is_null()
                && result["blocks"][0]["score"] == trace["lexical_score"]
        );
    }

    let mut query = lexical("sleep offline unavailable", 1);
    query["mode"] = json!("hybrid");
    query["rerank"] = json!(true);
    let result = client.call("memory_query", query).await?;
    ensure!(
        result["degradation_reasons"] == json!(["embedding_unavailable", "reranker_unavailable"])
    );
    ensure!(result["blocks"][0]["passage_id"] == "scene:1");
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn hybrid_rejects_mixed_revisions() -> Result<()> {
    let db = Cluster::start()?;
    let fixture = Arc::new(Fixture::default());
    let daemon = Daemon::with_models(&db.database(), Some(fixture.clone())).await?;
    let client = Client::connect(&daemon.url).await?;
    let writer = Client::connect(&daemon.url).await?;
    writer.save_document(scene("To sleep", "old")).await?;
    // Pause between searches. The new second child wins, so checking only
    // the selected parent's revision would leak mixed evidence in trace.
    let mut query = lexical("sleep replace", 1);
    query["mode"] = json!("hybrid");
    query["rerank"] = json!(true);
    // Even a cutoff above all scores cannot hide an inconsistent snapshot.
    query["min_rerank_score"] = json!(2.0);
    let replace = async {
        tokio::time::timeout(
            std::time::Duration::from_secs(10),
            fixture.encoding.notified(),
        )
        .await?;
        writer.save_document(scene("new", "dream")).await?;
        fixture.resume.notify_one();
        Ok::<_, anyhow::Error>(())
    };
    let (error, ()) = tokio::try_join!(client.rejection("memory_query", query), replace)?;
    ensure!(error["code"] == "STORAGE_ERROR");
    writer.close().await?;
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn dual_tier_hybrid_query() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::with_models(&db.database(), Some(Arc::new(Fixture::default()))).await?;
    let client = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    super::share_note(&client, &reader).await?;
    let receipt = client
        .save_document(scene("To sleep", "perchance to dream"))
        .await?;
    let mut distractor = scene("sleep", "dream");
    distractor["source_id"] = json!("other");
    distractor["metadata"]["play"] = json!("Macbeth");
    client.save_document(distractor).await?;

    let mut query = json!({
        "namespace":"shakespeare","session_id":"reading","scope":"both",
        "mode":"hybrid","query":"sleep",
        "filters":{"metadata":{"play":"Hamlet"}},"top_k":2,"rerank":true
    });
    let result = reader.call("memory_query", query.clone()).await?;
    let blocks = result["blocks"].as_array().unwrap();
    ensure!(blocks.len() == 2 && result["degraded"] == false);
    let (note, best) = (&blocks[0], &blocks[1]);
    ensure!(note["content"] == super::NOTE && note["tier"] == "short_term");
    ensure!(note.get("parent_id").is_none());
    ensure!(best["tier"] == "long_term" && best["passage_id"] == "scene:2");
    ensure!(best["parent_id"] == receipt["document_id"] && best["doc_id"] == best["parent_id"]);
    let trace = &result["trace"];
    ensure!(trace.as_object().unwrap().len() == 3);
    ensure!(trace["scene:1"]["lexical_rank"] == 1 && trace["scene:1"]["vector_rank"] == 1);
    ensure!(trace["scene:2"]["rerank_score"] == 1.0 && trace["scene:2"]["tier_rank"] == 1);
    ensure!(trace[note["passage_id"].as_str().unwrap()]["tier_score"] == 1.0);
    ensure!(best["score"] == json!(1.0 / 61.0) && note["score"] == json!(1.0 / 62.0));
    let context = result["formatted_context"].as_str().unwrap();
    ensure!(context.contains(&format!("parent_id={}", best["doc_id"])));
    ensure!(
        context.starts_with(r#"<memory_block tier="short_term""#)
            && context
                .trim_end()
                .ends_with("To sleep\nperchance to dream</memory_block>")
    );

    query["top_k"] = json!(1);
    ensure!(reader.call("memory_query", query.clone()).await?["blocks"] == json!([best]));
    query["top_k"] = json!(3);
    query["query"] = json!("sleep offline");
    let fallback = reader.call("memory_query", query.clone()).await?;
    ensure!(
        fallback["degradation_reason"] == "embedding_unavailable"
            && fallback["blocks"][0]["tier"] == "short_term"
            && fallback["blocks"][1]["passage_id"] == "scene:1"
            && fallback["trace"]["scene:1"]["rerank_score"] == 0.0
    );
    query["query"] = json!("sleep");
    query["session_id"] = json!("other");
    let isolated = reader.call("memory_query", query.clone()).await?;
    let hits = isolated["blocks"].as_array().unwrap();
    ensure!(hits.len() == 2 && hits.iter().all(|hit| hit["source"] == "scene"));
    query["session_id"] = json!("reading");
    query["namespace"] = json!("other");
    let empty = reader.call("memory_query", query.clone()).await?;
    ensure!(empty["blocks"] == json!([]) && empty["trace"] == json!({}));
    query["session_id"] = Value::Null;
    ensure!(reader.rejection("memory_query", query).await?["code"] == "INVALID_QUERY_ROUTING");
    reader.close().await?;
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn lexical_ties_keep_numeric_positions_across_limits_and_model_profiles() -> Result<()> {
    let db = Cluster::start()?;
    // The model profile used to widen the BM25 pool and re-sort tied
    // children by string ID, letting scene:10 displace scene:2.
    let passage = "sleep";
    let spans: Vec<_> = (1..=12)
        .map(|i| json!({"end": i * (passage.len() + 1) - 1, "metadata":{}}))
        .collect();
    let document = json!({
        "namespace":"shakespeare", "agent_id":"reader", "source_id":"scene",
        "title":"Hamlet", "content":([passage; 12].join("\n")), "spans":spans
    });

    let fixture: Arc<dyn TextModels> = Arc::new(Fixture::default());
    for models in [Some(fixture), None] {
        let daemon = Daemon::with_models(&db.database(), models).await?;
        let client = Client::connect(&daemon.url).await?;
        client.save_document(document.clone()).await?;
        for limit in [2, 10, 12, 51] {
            let mut query = lexical(passage, limit);
            query["scope"] = json!("both");
            query["session_id"] = json!("reading");
            let response = client.call("memory_query", query).await?;
            let positions: Vec<_> = response["blocks"]
                .as_array()
                .unwrap()
                .iter()
                .rev()
                .map(|hit| hit["position"].as_u64().unwrap())
                .collect();
            assert_eq!(positions, (1..=limit.min(12) as u64).collect::<Vec<_>>());
        }
        client.close().await?;
        daemon.stop().await?;
    }
    db.stop()
}

#[path = "indexed_memory.rs"]
mod indexed_memory;

#[tokio::test]
async fn blocked_text_inference_reports_incomplete_shutdown() -> Result<()> {
    use tokio::time::{Duration, timeout};
    let db = Cluster::start()?;
    let model = Arc::new(Fixture::default());
    let daemon = Daemon::with_models(&db.database(), Some(model.clone())).await?;
    let client = Client::connect(&daemon.url).await?;
    let job = client
        .call("memory_save", scene("hold documents", "later"))
        .await?;
    timeout(Duration::from_secs(3), model.encoding.notified()).await?;
    client.close().await?;
    let stopped = timeout(Duration::from_secs(8), daemon.stop()).await?;
    let retained = Arc::strong_count(&model);
    model.resume.notify_one();
    let error = stopped.unwrap_err().to_string();
    assert!(error.contains("inference"), "{error}");
    assert!(retained > 1);
    timeout(Duration::from_secs(2), async {
        while Arc::strong_count(&model) > 1 {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    let daemon = Daemon::with_models(&db.database(), Some(model.clone())).await?;
    let client = Client::connect(&daemon.url).await?;
    assert_eq!(
        client
            .call("memory_job_status", json!({"job_id":job["job_id"]}))
            .await?["status"],
        "failed"
    );
    client.save_document(scene("ready", "again")).await?;
    client.close().await?;
    daemon.stop().await?;
    assert_eq!(Arc::strong_count(&model), 1);
    db.stop()
}

#[tokio::test]
async fn hybrid_trials_recover_children_within_the_filtered_rerank_budget() -> Result<()> {
    use tachikoma_blackboard::Blackboard;
    use tachikoma_rag::{HybridTrial, Memory};
    use tachikoma_store_pg::PgStore;

    // A weak lexical match behind 50 repetitions also trails 50 dense-only
    // hits. Neither route alone can admit this child at the original depth.
    let db = Cluster::start()?;
    let fixture = Arc::new(Fixture::default());
    let daemon = Daemon::with_models(&db.database(), Some(fixture.clone())).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut parts = vec!["sensor reset after a long dream"];
    parts.extend(["sleep"; 50]);
    parts.extend(["sensor sensor"; 50]);
    // Keep both routes above 200 matches without displacing the rank-51 child.
    parts.extend(["sensor maintenance notes from an unrelated voyage across the ocean"; 150]);
    let mut end = 0;
    let mut spans: Vec<_> = parts
        .iter()
        .map(|s| {
            end += s.len() + 1;
            json!({"end":end-1,"metadata":{}})
        })
        .collect();
    // Only the heading distinguishes the second of two identical children.
    spans[2]["heading_path"] = json!("dream");
    let mut manual = scene("", "");
    manual["content"] = json!(parts.join("\n"));
    manual["spans"] = json!(spans);
    client.save_document(manual).await?;
    for (namespace, play, id) in [
        ("shakespeare", "Macbeth", "old"),
        ("other", "Hamlet", "foreign"),
    ] {
        let mut excluded = scene("dream sleep sensor sensor", "excluded");
        excluded["source_id"] = json!(id);
        excluded["namespace"] = json!(namespace);
        excluded["metadata"]["play"] = json!(play);
        client.save_document(excluded).await?;
    }
    client.close().await?;
    daemon.stop().await?;

    let store = PgStore::connect(&db.database()).await?;
    let (mut memory, writer) = Memory::start(
        Arc::new(Blackboard::default()),
        Arc::new(store),
        Some(fixture),
    );
    let mut request = json!({"namespace":"shakespeare","scope":"long_term","mode":"hybrid",
        "query":"sensor","filters":{"metadata":{"play":"Hamlet"}},"top_k":1,"rerank":true});
    for (trial, depth) in [
        (HybridTrial::Control, 50),
        (HybridTrial::Depth100, 100),
        (HybridTrial::Depth200, 200),
        (HybridTrial::Heading, 50),
    ] {
        memory.hybrid_trial = trial;
        let result = memory
            .query(serde_json::from_value(request.clone())?)
            .await
            .map_err(|_| anyhow::anyhow!("hybrid query failed"))?;
        ensure!(result.degradation_reasons.is_empty());
        ensure!(result.trace.keys().all(|k| k.starts_with("scene:")));
        ensure!(!result.formatted_context.contains("excluded"));
        let trace = serde_json::to_value(&result.trace)?;
        for (field, expected) in [
            ("lexical_rank", depth),
            ("vector_rank", depth),
            ("rerank_score", 50),
        ] {
            let count = trace
                .as_object()
                .unwrap()
                .values()
                .filter(|v| v[field].is_number())
                .count();
            assert_eq!(count, expected, "{field} count at depth {depth}");
        }
        match trial {
            HybridTrial::Control => ensure!(!result.trace.contains_key("scene:1")),
            HybridTrial::Heading => {
                ensure!(result.blocks[0].passage_id == "scene:3");
                ensure!(result.blocks[0].content == "sleep");
            }
            _ => {
                ensure!(
                    trace["scene:1"]["lexical_rank"] == 51 && trace["scene:1"]["vector_rank"] == 51
                );
                ensure!(result.blocks[0].passage_id == "scene:1");
            }
        }
    }
    // Removing only the explicit metadata constraint admits the old edition,
    // while the namespace boundary continues to exclude the other manual.
    request["filters"] = json!({});
    let open = memory
        .query(serde_json::from_value(request)?)
        .await
        .map_err(|_| anyhow::anyhow!("unfiltered query failed"))?;
    ensure!(open.trace.contains_key("old:1") && !open.trace.contains_key("foreign:1"));
    drop(memory);
    writer.await?;
    db.stop()
}
