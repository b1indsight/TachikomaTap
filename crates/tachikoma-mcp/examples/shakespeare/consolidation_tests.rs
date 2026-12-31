//! Real PostgreSQL and independent Streamable HTTP clients, with controlled inference.
mod boundaries;
mod lifecycle;
mod ownership;
mod regressions;
use super::{Client, Cluster, Daemon};
use anyhow::Result;
use serde_json::{Value, json};
use std::{
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};
use tachikoma_core::models::*;
use tachikoma_mcp::{LocalMedia, Policy};
use tokio::{
    sync::Notify,
    time::{sleep, timeout},
};

#[derive(Default)]
struct Models {
    started: Notify,
    resume: Notify,
    calls: AtomicUsize,
    background: AtomicUsize,
    documents: AtomicUsize,
    cancelled: Notify,
    rankings: AtomicUsize,
    invalid_sources_left: std::sync::Mutex<std::collections::HashMap<String, usize>>,
    cleanup: std::sync::Mutex<Option<Cleanup>>,
}

/// Hold cancellation inside the actual summary future's destructor until
/// the test releases it. Dropping a JoinSet alone would detach this work.
struct Cleanup {
    started: Arc<Notify>,
    release: std::sync::mpsc::Receiver<()>,
    finished: Arc<Notify>,
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        self.started.notify_one();
        let _ = self.release.recv_timeout(Duration::from_secs(6));
        self.finished.notify_one();
    }
}

fn vector() -> Vec<f32> {
    let mut v = vec![0.; 768];
    v[0] = 1.;
    v
}

#[async_trait::async_trait]
impl ModelRuntime for Models {
    fn model_id(&self) -> &str {
        "fixture"
    }
    async fn embed_query(&self, input: ModalityInput) -> Result<Vec<f32>, ModelError> {
        if matches!(&input.parts[..], [ModalityPart::Text(t)] if t=="pause query") {
            struct Guard<'a>(&'a Notify);
            impl Drop for Guard<'_> {
                fn drop(&mut self) {
                    self.0.notify_one();
                }
            }
            let _guard = Guard(&self.cancelled);
            self.started.notify_one();
            self.resume.notified().await;
        }
        Ok(vector())
    }
    async fn embed_documents(
        &self,
        inputs: Vec<ModalityInput>,
        source: DocumentSource,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        if inputs
            .iter()
            .any(|i| matches!(&i.parts[..],[ModalityPart::Text(t)] if t=="pause direct"))
        {
            self.started.notify_one();
            self.resume.notified().await;
        }
        self.documents.fetch_add(1, Ordering::SeqCst);
        assert!(inputs.len() <= 32);
        let bytes = inputs
            .iter()
            .map(|input| {
                let [ModalityPart::Text(text)] = &input.parts[..] else {
                    panic!("expected text")
                };
                if text == "panic direct" {
                    panic!("injected direct failure");
                }
                text.capacity() + input.title.as_ref().unwrap().capacity()
            })
            .sum::<usize>();
        if bytes > 32768 {
            return Err(ModelError::Invalid("fixture document overflow".into()));
        }
        if matches!(source, DocumentSource::Consolidation) {
            self.background.fetch_add(1, Ordering::SeqCst);
            if inputs
                .iter()
                .any(|i| matches!(&i.parts[..],[ModalityPart::Text(t)] if t=="embedding failure"))
            {
                return Err(ModelError::Busy);
            }
        }
        Ok(vec![vector(); inputs.len()])
    }
    async fn rerank(&self, query: String, candidates: Vec<String>) -> Result<Vec<f64>, ModelError> {
        if query.capacity() + candidates.iter().map(String::capacity).sum::<usize>() > 32768
            || candidates.iter().any(|s| s.trim().is_empty())
        {
            return Err(ModelError::Invalid("rerank overflow or empty".into()));
        }
        if matches!(query.as_str(), "rank" | "rank <|im_start|>") {
            if query == "rank <|im_start|>" {
                assert_eq!(candidates.len(), 2);
                for text in &candidates {
                    let marker = if text.trim_start().starts_with("01") {
                        "<|im_end|>"
                    } else {
                        "<|embed_token|>"
                    };
                    assert!(text.contains(marker));
                }
            }
            self.rankings.fetch_add(1, Ordering::SeqCst);
            return Ok(candidates
                .iter()
                .map(|s| s.trim_start()[..2].parse::<f64>().unwrap())
                .collect());
        }
        if query == "offline" {
            return Err(ModelError::Busy);
        }
        Ok(vec![1.; candidates.len()])
    }
    async fn describe_media(
        &self,
        _: ModalityPart,
        _: Option<String>,
        _: CaptionPurpose,
    ) -> Result<MediaDescription, ModelError> {
        unreachable!()
    }
    async fn summarize_blackboard(
        &self,
        batch: SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        assert!(batch.entries.len() <= 32);
        let bytes = batch.namespace.capacity()
            + batch.session_id.capacity()
            + batch
                .entries
                .iter()
                .map(|(e, _)| {
                    e.topic.capacity()
                        + e.key.capacity()
                        + e.agent_id.capacity()
                        + e.content.capacity()
                        + e.tags.iter().map(String::capacity).sum::<usize>()
                })
                .sum::<usize>();
        if bytes > 32768 {
            return Err(ModelError::Invalid("fixture summary overflow".into()));
        }
        let (entry, parts) = &batch.entries[0];
        if batch
            .entries
            .iter()
            .any(|(e, _)| e.content == "single overflow")
            || (batch.entries.len() > 1 && entry.content.starts_with("split "))
        {
            return Err(ModelError::ContextLimit("fixture formatted input".into()));
        }
        match entry.content.as_str() {
            "pause metric" => {
                let _cleanup = self.cleanup.lock().unwrap().take();
                self.started.notify_one();
                self.resume.notified().await;
            }
            "media metric" => {
                assert!(matches!(&parts[..],[
                    ModalityPart::Image{bytes,..},ModalityPart::Audio{sample_rate:16000,channels:1,pcm},
                    ModalityPart::VideoFrames{width:8,height:8,frames,..}
                ] if bytes.len()==68 && pcm.len()==160 && frames[0].len()==192));
            }
            "busy" => return Err(ModelError::Busy),
            "panic" => panic!("injected runtime failure"),
            _ => {}
        }
        let mut ids: Vec<_> = batch.entries.iter().map(|(e, _)| e.entry_id).collect();
        if let Some(left) = self
            .invalid_sources_left
            .lock()
            .unwrap()
            .get_mut(&entry.entry_id.to_string())
            && *left > 0
        {
            *left -= 1;
            ids.clear();
        }
        Ok(DistilledMemory {
            title: "Decisions".into(),
            summary_markdown: if entry.content.len() > 1024 {
                "metric".into()
            } else {
                entry.content.clone()
            },
            tags: vec!["verified".into()],
            source_entry_ids: ids,
        })
    }
}

fn indexed() -> Result<Cluster> {
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    Ok(db)
}

async fn connect(database: &str) -> Result<tokio_postgres::Client> {
    let (client, connection) = tokio_postgres::connect(database, tokio_postgres::NoTls).await?;
    tokio::spawn(connection);
    Ok(client)
}

async fn start(database: &str, models: Arc<Models>, root: &tempfile::TempDir) -> Result<Daemon> {
    Daemon::with_runtime(
        database,
        models,
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await
}

fn direct(text: &str) -> Value {
    json!({"namespace":"shakespeare","source_id":"direct","agent_id":"a","title":"D","content":text})
}

fn snapshot() -> tachikoma_core::consolidation::Snapshot {
    use tachikoma_core::{
        Entry,
        consolidation::{Snapshot, Trigger},
    };
    Snapshot {
        namespace: "shakespeare".into(),
        session_id: "s".into(),
        trigger: Trigger::Flush,
        entries: vec![Entry {
            entry_id: "764716fa-9494-463b-8d2e-b88781c2ade2".parse().unwrap(),
            version: 1,
            session_cursor: 1,
            topic: "db".into(),
            key: "metric".into(),
            agent_id: "a".into(),
            content: "volatile body".into(),
            expires_at: "2030-01-01T00:00:00Z".parse().unwrap(),
            tags: vec![],
            attachments: vec![],
        }],
    }
}

pub(super) fn manual() -> Policy {
    Policy {
        count: None,
        tokens: None,
        idle: None,
        pre_expiry: None,
        max_batches: NonZeroUsize::MIN,
    }
}

fn put(content: &str) -> Value {
    json!({"namespace":"shakespeare","session_id":"s","topic":"db","key":"metric","agent_id":"a","content":content,"ttl_seconds":1800,"expected_version":0})
}

fn flush() -> Value {
    json!({"namespace":"shakespeare","session_id":"s","topics":["db"]})
}

fn query() -> Value {
    json!({"namespace":"shakespeare","session_id":"s","scope":"both","mode":"hybrid","query":"metric","top_k":10,"rerank":true})
}

async fn wait(client: &Client, receipt: &Value, expected: &str) -> Result<Value> {
    timeout(Duration::from_secs(5), async {
        loop {
            let job = client
                .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
                .await?;
            assert_eq!(job["job_kind"], "blackboard_consolidate");
            if job["status"] == expected {
                return Ok(job);
            }
            assert!(
                matches!(
                    job["status"].as_str(),
                    Some("queued" | "running" | "retry_pending")
                ),
                "{job}"
            );
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await?
}

async fn durable(client: &Client, count: usize) -> Result<Value> {
    let mut request = query();
    request["scope"] = json!("long_term");
    timeout(Duration::from_secs(5), async {
        loop {
            let result = client.call("memory_query", request.clone()).await?;
            if result["blocks"].as_array().unwrap().len() == count {
                return Ok(result["blocks"].clone());
            }
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?
}

#[tokio::test]
async fn manual_media_and_concurrent_edit() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let models = Arc::new(Models::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        media.clone(),
        Default::default(),
        manual(),
    )
    .await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    let first = writer.call("blackboard_put", put("pause metric")).await?;
    assert_eq!(first["consolidation_scheduled"], true);
    let mut invalid = flush();
    invalid["topics"] = json!([" "]);
    assert_eq!(
        reader.rejection("blackboard_flush", invalid).await?["code"],
        "INVALID_INPUT"
    );
    for topics in [json!([]), json!(["other"])] {
        let mut request = flush();
        request["topics"] = topics;
        assert_eq!(
            reader.call("blackboard_flush", request).await?,
            json!({"job_id":null,"entries_captured":0})
        );
    }
    let receipt = reader.call("blackboard_flush", flush()).await?;
    assert_eq!(receipt["entries_captured"], 1);
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    assert_eq!(
        reader.rejection("blackboard_flush", flush()).await?["code"],
        "JOB_QUEUE_SATURATED"
    );

    // A blocked model must not lock out a second client's edit or query.
    let mut note = put("media metric");
    note["expected_version"] = first["version"].clone();
    let mut wav=b"RIFF\x64\x01\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data\x40\x01\0\0".to_vec();
    wav.resize(364, 0);
    let mut video = b"YUV4MPEG2 W8 H8 F25:1 Ip C420jpeg\nFRAME\n".to_vec();
    video.resize(video.len() + 96, 128);
    let mut attachments = vec![
        json!({"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}),
    ];
    for (mime, bytes) in [("audio/wav", wav), ("video/x-yuv4mpeg", video)] {
        let item = media
            .import("shakespeare", mime, std::io::Cursor::new(bytes))
            .await
            .unwrap();
        attachments.push(json!({"mime_type":mime,"uri":item.uri()}));
    }
    note["attachments"] = json!(attachments);
    writer.call("blackboard_put", note).await?;
    let live = reader.sync("s", 0).await?;
    assert_eq!(
        reader.call("memory_query", query()).await?["blocks"][0]["content"],
        "media metric"
    );
    models.resume.notify_one();
    let old = wait(&reader, &receipt, "succeeded").await?;
    assert_eq!(old["sources"]["entries"][0]["version"], 1);
    let receipt = reader.call("blackboard_flush", flush()).await?;
    let job = wait(&reader, &receipt, "succeeded").await?;
    assert_ne!(job["document_id"], old["document_id"]);
    assert_eq!(
        job["sources"]["entries"][0]["attachments"],
        live["entries"][0]["attachments"]
    );
    assert_eq!(job["sources"]["entries"][0]["version"], 2);
    assert_eq!(job["sources"]["entries"][0]["entry_id"], first["entry_id"]);
    assert_eq!(
        reader.call("blackboard_flush", flush()).await?["entries_captured"],
        0
    );
    let result = reader.call("memory_query", query()).await?;
    assert_eq!(result["blocks"].as_array().unwrap().len(), 3);
    let hit = result["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|hit| hit["doc_id"] == job["document_id"])
        .unwrap();
    assert_eq!(hit["source_kind"], "blackboard_summary");
    assert_eq!(hit["metadata"]["sources"], job["sources"]);
    assert_eq!(models.background.load(Ordering::SeqCst), 2);
    let mut direct = json!({"namespace":"shakespeare","source_id":hit["source"],"agent_id":"agent","title":"Direct","content":"metric"});
    assert_eq!(
        writer.rejection("memory_save", direct.clone()).await?["code"],
        "INVALID_INPUT"
    );
    direct["namespace"] = json!("other");
    assert_eq!(
        writer.save_document(direct).await?["job_kind"],
        "direct_ingest"
    );
    reader.close().await?;
    writer.close().await?;
    daemon.stop().await?;
    let daemon = Daemon::start(&db.database()).await?;
    let client = Client::connect(&daemon.url).await?;
    assert_eq!(client.sync("s", 0).await?["entries"], json!([]));
    assert_eq!(wait(&client, &receipt, "succeeded").await?, job);
    assert_eq!(
        client
            .call("memory_query", super::lexical("metric", 10))
            .await?["blocks"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
    assert_eq!(
        client.rejection("blackboard_flush", flush()).await?["code"],
        "CONSOLIDATION_DISABLED"
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn observe_retry(reader: &Client, delete: bool) -> Result<(Value, Value)> {
    // Hold Tokio's retry clock through the SQL transition and deletion.
    // A blocking task prevents automatic clock advances during real HTTP I/O.
    tokio::time::pause();
    let (release, hold) = std::sync::mpsc::channel::<()>();
    let guard = tokio::task::spawn_blocking(move || hold.recv_timeout(Duration::from_secs(5)));
    let poll = async |receipt: &Value, expected: &str| -> Result<Value> {
        loop {
            assert!(!guard.is_finished(), "waiting for {expected} timed out");
            let job = reader
                .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
                .await?;
            if job["status"] == expected {
                return Ok(job);
            }
            assert!(
                matches!(job["status"].as_str(), Some("queued" | "running")),
                "{job}"
            );
        }
    };
    let receipt = reader.call("blackboard_flush", flush()).await?;
    let job = poll(&receipt, "retry_pending").await?;
    if delete {
        reader
            .call(
                "memory_delete",
                json!({"namespace":"shakespeare","document_id":job["document_id"]}),
            )
            .await?;
    } else {
        // Exercise another summary during backoff with the retry clock held.
        let mut note = put("bad sources");
        note["namespace"] = json!("other");
        reader.call("blackboard_put", note).await?;
        let mut scope = flush();
        scope["namespace"] = json!("other");
        let other = reader.call("blackboard_flush", scope).await?;
        poll(&other, "succeeded").await?;
    }
    tokio::time::resume();
    release.send(())?;
    guard.await??;
    Ok((receipt, job))
}

#[tokio::test]
async fn retry_budget_manual_recovery_and_new_version() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        Policy {
            idle: Some(Duration::from_millis(600)),
            max_batches: NonZeroUsize::new(2).unwrap(),
            ..manual()
        },
    )
    .await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    let target = writer.call("blackboard_put", put("bad sources")).await?;
    let id = target["entry_id"].as_str().unwrap();
    models
        .invalid_sources_left
        .lock()
        .unwrap()
        .insert(id.to_owned(), 3);
    let started = std::time::Instant::now();
    let (receipt, retry) = observe_retry(&reader, false).await?;
    assert_eq!(retry["attempt_count"], 1);
    assert!(retry["retry_at"].is_string());
    assert_eq!(retry["error"], "Summary source mismatch");
    let failed = wait(&reader, &receipt, "failed").await?;
    assert_eq!(failed["attempt_count"], 3);
    assert_eq!(failed["error"], "Summary source mismatch");
    assert_eq!(models.invalid_sources_left.lock().unwrap()[id], 0);
    assert!(started.elapsed() >= Duration::from_millis(750));
    assert_eq!(
        reader.sync("s", 0).await?["entries"][0]["content"],
        "bad sources"
    );
    // Wait through at least one eligible timer scan after the exhausted job.
    sleep(Duration::from_millis(1100)).await;
    assert_eq!(models.calls.load(Ordering::SeqCst), 4);
    let recovered = reader.call("blackboard_flush", flush()).await?;
    let success = wait(&reader, &recovered, "succeeded").await?;
    assert_eq!(success["attempt_count"], 1);
    assert_eq!(success["document_id"], failed["document_id"]);
    assert_ne!(success["job_id"], failed["job_id"]);
    assert_eq!(wait(&reader, &receipt, "failed").await?, failed);

    let mut edit = put("embedding failure");
    edit["expected_version"] = json!(1);
    writer.call("blackboard_put", edit).await?;
    let receipt = reader.call("blackboard_flush", flush()).await?;
    assert_eq!(wait(&reader, &receipt, "failed").await?["attempt_count"], 3);
    let mut broken = put("panic");
    broken["expected_version"] = json!(2);
    writer.call("blackboard_put", broken).await?;
    let receipt = reader.call("blackboard_flush", flush()).await?;
    let job = wait(&reader, &receipt, "failed").await?;
    assert_eq!(job["error"], "Consolidation attempt panicked");
    assert_eq!(job["attempt_count"], 3);

    let mut fresh = put("fresh metric");
    fresh["expected_version"] = json!(3);
    writer.call("blackboard_put", fresh).await?;
    let hits = durable(&reader, 2).await?;
    assert!(
        hits.as_array()
            .unwrap()
            .iter()
            .any(|block| block["metadata"]["sources"]["entries"][0]["version"] == 4)
    );
    writer.close().await?;
    reader.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn delete_during_retry_and_stop_during_inference() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    writer.call("blackboard_put", put("busy")).await?;
    let (receipt, _) = observe_retry(&reader, true).await?;
    let deleted = wait(&reader, &receipt, "failed").await?;
    assert_eq!(deleted["error"], "document deleted");
    let mut edit = put("pause metric");
    edit["expected_version"] = json!(1);
    writer.call("blackboard_put", edit).await?;
    let pending = flush_after_release(&reader).await?;
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    // The next paused call proves the previous claim has been released.
    assert_eq!(
        models.calls.load(Ordering::SeqCst),
        deleted["attempt_count"].as_u64().unwrap() as usize + 1
    );
    // An already running attempt must not recreate its deleted reservation.
    let running = wait(&reader, &pending, "running").await?;
    reader
        .call(
            "memory_delete",
            json!({"namespace":"shakespeare","document_id":running["document_id"]}),
        )
        .await?;
    models.resume.notify_one();
    let mut edit = put("pause metric");
    edit["expected_version"] = json!(2);
    writer.call("blackboard_put", edit).await?;
    let pending = flush_after_release(&reader).await?;
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    assert_eq!(
        reader
            .call("memory_query", super::lexical("metric", 10))
            .await?["blocks"],
        json!([])
    );
    writer.close().await?;
    reader.close().await?;
    timeout(Duration::from_secs(8), daemon.run_until(async {})).await??;
    // Simulate a lost backend during backoff, without a clean stop callback.
    db.sql("INSERT INTO shakespeare_demo.jobs(job_id, document_id, status, job_kind, attempt_count)
        VALUES ('00000000-0000-4000-8000-000000000001',gen_random_uuid(),'retry_pending','blackboard_consolidate',1)")?;
    let daemon = Daemon::start(&db.database()).await?;
    let client = Client::connect(&daemon.url).await?;
    assert_eq!(
        wait(&client, &pending, "failed").await?["error"],
        "daemon shutdown"
    );
    let orphan = json!({"job_id":"00000000-0000-4000-8000-000000000001"});
    assert_eq!(
        wait(&client, &orphan, "failed").await?["error"],
        "daemon restarted during ingestion"
    );
    assert_eq!(
        client
            .call("memory_query", super::lexical("metric", 10))
            .await?["blocks"],
        json!([])
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn indexed_automatic_count_and_session_isolation() -> Result<()> {
    let db = indexed()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = Daemon::production_with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        Policy {
            count: NonZeroUsize::new(2),
            ..manual()
        },
    )
    .await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    for key in ["one", "two"] {
        for session in ["s", "second"] {
            let mut note = put("indexed metric");
            note["session_id"] = json!(session);
            note["key"] = json!(key);
            writer.call("blackboard_put", note).await?;
        }
    }
    let hits = durable(&reader, 2).await?;
    assert_ne!(hits[0]["source"], hits[1]["source"]);
    assert_ne!(
        hits[0]["metadata"]["sources"]["session_id"],
        hits[1]["metadata"]["sources"]["session_id"]
    );
    for block in hits.as_array().unwrap() {
        assert_eq!(
            block["metadata"]["sources"]["entries"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
    }
    assert_eq!(models.calls.load(Ordering::SeqCst), 2);
    assert_eq!(
        reader.call("memory_query", query()).await?["blocks"]
            .as_array()
            .unwrap()
            .len(),
        4
    );
    writer.close().await?;
    reader.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn flush_after_release(reader: &Client) -> Result<Value> {
    Ok(timeout(Duration::from_secs(2), async {
        loop {
            match reader.call("blackboard_flush", flush()).await {
                Ok(value) => break value,
                Err(error) if error.to_string().contains("JOB_QUEUE_SATURATED") => {
                    sleep(Duration::from_millis(20)).await
                }
                Err(error) => panic!("{error}"),
            }
        }
    })
    .await?)
}

#[tokio::test]
async fn large_filtered_batch_keeps_one_receipt() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        tachikoma_mcp::Chunking::new(128, 8, 0)?,
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    for i in 0..34 {
        let mut note = put(&"metric ".repeat(20));
        note["key"] = json!(format!("metric{i}"));
        if i == 33 {
            note["topic"] = json!("skip");
        }
        client.call("blackboard_put", note).await?;
    }
    let receipt = client.call("blackboard_flush", flush()).await?;
    assert_eq!(receipt["entries_captured"], 33);
    let job = wait(&client, &receipt, "succeeded").await?;
    assert_eq!(job["sources"]["entries"].as_array().unwrap().len(), 33);
    assert!(job["embedding_count"].as_i64().unwrap() > 32);
    assert_eq!(models.calls.load(Ordering::SeqCst), 2);
    assert!(models.background.load(Ordering::SeqCst) > 1);
    let rest = client
        .call(
            "blackboard_flush",
            json!({"namespace":"shakespeare","session_id":"s"}),
        )
        .await?;
    assert_eq!(rest["entries_captured"], 1);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}
