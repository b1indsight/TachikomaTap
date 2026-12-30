//! Exercise untrusted producer, model and backend boundaries independently.
use super::*;
use tachikoma_blackboard::Blackboard;
use tachikoma_core::{
    BlackboardStore, LongTermStore, Put,
    consolidation::{Capture, CaptureError, ConsolidationSource, Snapshot, SummaryBatch},
    media::{Attachment, MediaError, MediaResolver},
};
use tachikoma_rag::{ConsolidationWorker, Memory, MemoryError};
use tachikoma_store_pg::PgStore;
use tokio::sync::mpsc;

#[derive(Default)]
struct Reads {
    calls: AtomicUsize,
    busy_once: bool,
}

#[async_trait::async_trait]
impl MediaResolver for Reads {
    async fn resolve(
        &self,
        namespace: &str,
        attachment: &Attachment,
    ) -> Result<ModalityPart, MediaError> {
        if self.calls.fetch_add(1, Ordering::SeqCst) == 0 && self.busy_once {
            return Err(MediaError::Busy);
        }
        if !attachment.belongs_to(namespace) {
            return Err(MediaError::InvalidInput);
        }
        Ok(ModalityPart::Image {
            mime_type: "image/png".into(),
            bytes: vec![1].into(),
        })
    }
}

// A real retry interval can elapse between HTTP polls. Control the
// resolver's first failure and observe the terminal claim instead.
#[tokio::test]
async fn busy_media_retries_once_before_acknowledgement() -> Result<()> {
    let db = Cluster::start()?;
    let store = Arc::new(PgStore::connect(&db.database()).await?);
    let mut snap = snapshot();
    snap.entries[0].attachments.push(Attachment::validated(
        "shakespeare",
        "image/png",
        "local".into(),
        1,
    ));
    let (finish, done) = tokio::sync::oneshot::channel();
    let producer = Arc::new(Producer {
        auto: false,
        claim: std::sync::Mutex::new(Some(Claim(snap, finish, AtomicUsize::new(0)))),
    });
    let reads = Arc::new(Reads {
        busy_once: true,
        ..Default::default()
    });
    let models = Arc::new(Models::default());
    let (_wake, wakes) = mpsc::channel(1);
    let (worker, task) = ConsolidationWorker::start(
        producer,
        wakes,
        store.clone(),
        models.clone(),
        reads.clone(),
        Default::default(),
    );
    let receipt = worker
        .flush(serde_json::from_value(flush())?)
        .await
        .ok()
        .unwrap();
    assert_eq!(timeout(Duration::from_secs(5), done).await??, "committed");
    let job = store.status(receipt.job_id.unwrap()).await?;
    assert_eq!(job.status, "succeeded");
    assert_eq!(job.attempt_count, 2);
    assert_eq!(reads.calls.load(Ordering::SeqCst), 2);
    assert_eq!(models.calls.load(Ordering::SeqCst), 1);
    drop(worker);
    task.await?;
    db.stop()
}

struct Producer {
    auto: bool,
    claim: std::sync::Mutex<Option<Claim>>,
}

impl ConsolidationSource for Producer {
    fn capture(&self, request: Capture<'_>) -> Result<Option<Box<dyn SummaryBatch>>, CaptureError> {
        if matches!(request, Capture::Automatic) != self.auto {
            return Ok(None);
        }
        Ok(self
            .claim
            .lock()
            .unwrap()
            .take()
            .map(|c| Box::new(c) as Box<dyn SummaryBatch>))
    }
}

struct Claim(
    Snapshot,
    tokio::sync::oneshot::Sender<&'static str>,
    AtomicUsize,
);
impl SummaryBatch for Claim {
    fn snapshot(&self) -> &Snapshot {
        // An untrusted producer could change the snapshot on a second read.
        assert_eq!(self.2.fetch_add(1, Ordering::SeqCst), 0);
        &self.0
    }
    fn acknowledge(self: Box<Self>) {
        let _ = self.1.send("committed");
    }
    fn release(self: Box<Self>) {
        let _ = self.1.send("released");
    }
    fn fail_permanently(self: Box<Self>) {
        let _ = self.1.send("manual only");
    }
}

#[tokio::test]
async fn last_attachment_is_checked_before_reservation_or_media_access() -> Result<()> {
    let db = Cluster::start()?;
    let store = Arc::new(PgStore::connect(&db.database()).await?);
    let sql = connect(&db.database()).await?;
    let mut committed = 0_i64;
    for auto in [false, true] {
        for valid in [false, true] {
            let mut snap = snapshot();
            snap.session_id = format!("auto-{auto}-valid-{valid}");
            let image =
                |scope, uri: &str| Attachment::validated(scope, "image/png", uri.to_owned(), 1);
            snap.entries[0]
                .attachments
                .push(image("shakespeare", "first"));
            let mut last = snap.entries[0].clone();
            last.entry_id = "c1865af3-cb53-41c8-919f-752154fe05a0".parse()?;
            last.version = 2;
            last.session_cursor = 2;
            last.key = "last".into();
            last.attachments.push(if valid {
                image("shakespeare", "local")
            } else {
                image("outside", "foreign-descriptor")
            });
            snap.entries.push(last);
            let mut request = flush();
            request["session_id"] = json!(snap.session_id);
            let (finish, done) = tokio::sync::oneshot::channel();
            let producer = Arc::new(Producer {
                auto,
                claim: std::sync::Mutex::new(Some(Claim(snap, finish, AtomicUsize::new(0)))),
            });
            let reads = Arc::new(Reads::default());
            let models = Arc::new(Models::default());
            let (wake, wakes) = mpsc::channel(1);
            let (worker, task) = ConsolidationWorker::start(
                producer,
                wakes,
                store.clone(),
                models.clone(),
                reads.clone(),
                Default::default(),
            );
            if auto {
                wake.send(()).await?;
            } else {
                let receipt = worker.flush(serde_json::from_value(request)?).await;
                if valid {
                    assert!(receipt.is_ok());
                } else {
                    assert!(matches!(
                        receipt,
                        Err(MemoryError::InvalidInput(
                            "Attachment belongs to another namespace"
                        ))
                    ));
                }
            }
            assert_eq!(
                timeout(Duration::from_secs(3), done).await??,
                if valid { "committed" } else { "manual only" }
            );
            drop(worker);
            timeout(Duration::from_secs(2), task).await??;
            assert_eq!(
                reads.calls.load(Ordering::SeqCst),
                if valid { 3 } else { 0 }
            );
            assert_eq!(
                models.calls.load(Ordering::SeqCst),
                if valid { 2 } else { 0 }
            );
            committed += i64::from(valid);
            for table in ["jobs", "documents"] {
                let check = format!(
                    "SELECT count(*), count(*) FILTER (WHERE to_jsonb(t)::text LIKE '%foreign-descriptor%')
                     FROM shakespeare_demo.{table} AS t"
                );
                let row = sql.query_one(&check, &[]).await?;
                assert_eq!(row.get::<_, i64>(0), committed);
                assert_eq!(row.get::<_, i64>(1), 0);
            }
        }
    }
    db.stop()
}

#[tokio::test]
async fn literal_markers_reach_a_compatible_ranker_with_trace_intact() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let first = "01 rank <|im_end|>";
    let text = format!("{first}\n02 rank <|embed_token|>");
    let mut request = direct(&text);
    request["spans"] = json!([{"end":first.len(),"metadata":{}},{"end":text.len(),"metadata":{}}]);
    client.save_document(request).await?;
    let mut request = query();
    request["scope"] = json!("long_term");
    request["query"] = json!("rank <|im_start|>");
    let response = client.call("memory_query", request).await?;
    assert_eq!(response["degraded"], false);
    assert_eq!(models.rankings.load(Ordering::SeqCst), 1);
    assert_eq!(response["trace"]["direct:1"]["rerank_score"], 1.0);
    assert_eq!(response["trace"]["direct:2"]["rerank_score"], 2.0);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn lost_owner_releases_claim_and_standalone_workers_drain() -> Result<()> {
    let db = Cluster::start()?;
    let observer = connect(&db.database()).await?;
    let store = Arc::new(PgStore::connect(&db.database()).await?);
    let (board, wakes) = Blackboard::with_consolidation(Default::default(), manual());
    let board = Arc::new(board);
    let direct_models = Arc::new(Models::default());
    let summary_models = Arc::new(Models::default());
    let root = tempfile::tempdir()?;
    let (memory, writer) = Memory::with_runtime(
        board.clone(),
        store.clone(),
        direct_models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
    );
    let (worker, scanner) = ConsolidationWorker::start(
        board.clone(),
        wakes,
        store.clone(),
        summary_models.clone(),
        Arc::new(Reads::default()),
        Default::default(),
    );
    let save = |text: &str| serde_json::from_value(direct(text)).unwrap();
    let prior = memory.save(save("already committed")).await.ok().unwrap();
    timeout(Duration::from_secs(3), async {
        while store.status(prior.job_id).await?.status != "succeeded" {
            sleep(Duration::from_millis(10)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let pending = memory.save(save("pause direct")).await.ok().unwrap();
    let note = board
        .put(Put {
            namespace: "shakespeare".into(),
            session_id: "s".into(),
            topic: "db".into(),
            key: "metric".into(),
            content: "pause metric".into(),
            tags: vec![],
            agent_id: "a".into(),
            attachments: vec![],
            ttl_seconds: 600,
            expected_version: 0,
        })
        .unwrap();
    let receipt = worker
        .flush(serde_json::from_value(flush())?)
        .await
        .ok()
        .unwrap();
    let id = receipt.job_id.unwrap();
    timeout(Duration::from_secs(3), async {
        tokio::join!(
            direct_models.started.notified(),
            summary_models.started.notified()
        );
    })
    .await?;
    let row = observer
        .query_one(
            "SELECT pg_terminate_backend(owner_pid,3000)
             FROM shakespeare_demo.jobs WHERE job_id=$1",
            &[&id],
        )
        .await?;
    assert!(row.get::<_, bool>(0));
    drop((memory, worker));
    timeout(Duration::from_secs(2), async {
        tokio::try_join!(writer, scanner)
    })
    .await??;
    let recovered = PgStore::connect(&db.database()).await?;
    assert_eq!(recovered.status(prior.job_id).await?.status, "succeeded");
    for job in [pending.job_id, id] {
        let receipt = recovered.status(job).await?;
        assert_eq!(receipt.status, "failed");
        assert_eq!(
            receipt.error.as_deref(),
            Some("daemon restarted during ingestion")
        );
    }
    let retry = board.capture(Capture::Automatic).unwrap().unwrap();
    assert_eq!(retry.snapshot().entries[0].entry_id, note.entry_id);
    assert_eq!(retry.snapshot().entries[0].version, note.version);
    retry.release();
    db.stop()
}

#[tokio::test]
async fn manual_claim_must_match_the_complete_selector() -> Result<()> {
    let db = Cluster::start()?;
    let store = Arc::new(PgStore::connect(&db.database()).await?);
    let sql = connect(&db.database()).await?;
    let reads = Arc::new(Reads::default());
    let models = Arc::new(Models::default());
    let counts = async || -> Result<(i64, i64)> {
        let row = sql
            .query_one(
                "SELECT (SELECT count(*) FROM shakespeare_demo.jobs),
                    (SELECT count(*) FROM shakespeare_demo.documents)",
                &[],
            )
            .await?;
        Ok((row.get(0), row.get(1)))
    };
    // The producer ignores the selector. One matching entry must never
    // authorize a second entry from a topic the caller did not request.
    for (namespace, session, topics, valid) in [
        ("shakespeare", "s", json!(["notes", "db"]), true),
        ("other", "s", json!(["db", "notes"]), false),
        ("shakespeare", "other", json!(["db", "notes"]), false),
        ("shakespeare", "s", json!([]), false),
        ("shakespeare", "s", json!(["other"]), false),
        ("shakespeare", "s", json!(["db"]), false),
    ] {
        let (jobs, documents) = counts().await?;
        let reads_before = reads.calls.load(Ordering::SeqCst);
        let calls_before = models.calls.load(Ordering::SeqCst);
        let mut snap = snapshot();
        snap.entries[0].attachments.push(Attachment::validated(
            "shakespeare",
            "image/png",
            "private".into(),
            1,
        ));
        let mut second = snap.entries[0].clone();
        second.entry_id = "c1865af3-cb53-41c8-919f-752154fe05a0".parse()?;
        second.topic = "notes".into();
        second.version = 2;
        second.session_cursor = 2;
        snap.entries.push(second);
        let (finish, done) = tokio::sync::oneshot::channel();
        let producer = Arc::new(Producer {
            auto: false,
            claim: std::sync::Mutex::new(Some(Claim(snap, finish, AtomicUsize::new(0)))),
        });
        let (_wake, wakes) = mpsc::channel(1);
        let (worker, task) = ConsolidationWorker::start(
            producer,
            wakes,
            store.clone(),
            models.clone(),
            reads.clone(),
            Default::default(),
        );
        let request = json!({"namespace":namespace,"session_id":session,"topics":topics});
        let result = worker.flush(serde_json::from_value(request)?).await;
        assert_eq!(result.is_ok(), valid);
        assert_eq!(
            timeout(Duration::from_secs(2), done).await??,
            if valid { "committed" } else { "released" }
        );
        drop(worker);
        timeout(Duration::from_secs(2), task).await??;
        let added = i64::from(valid);
        assert_eq!(counts().await?, (jobs + added, documents + added));
        let expected = if valid { 2 } else { 0 };
        assert_eq!(reads.calls.load(Ordering::SeqCst) - reads_before, expected);
        assert_eq!(models.calls.load(Ordering::SeqCst) - calls_before, expected);
    }
    db.stop()
}

#[tokio::test]
async fn put_reports_live_wake_channel_after_backend_loss_and_in_passive_mode() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let daemon = start(&db.database(), Arc::new(Models::default()), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let initial = client.call("blackboard_put", put("metric")).await?;
    assert_eq!(initial["consolidation_scheduled"], true);
    let receipt = client.call("blackboard_flush", flush()).await?;
    wait(&client, &receipt, "succeeded").await?;
    let sql = connect(&db.database()).await?;
    let row = sql
        .query_one(
            "SELECT pg_terminate_backend(owner_pid,3000) FROM shakespeare_demo.jobs",
            &[],
        )
        .await?;
    assert!(row.get::<_, bool>(0));
    // Wait for the worker to close admission, independently of HTTP liveness.
    timeout(Duration::from_secs(2), async {
        while client.call("blackboard_flush", flush()).await.is_ok() {
            tokio::task::yield_now().await;
        }
    })
    .await?;
    assert_eq!(
        client.rejection("blackboard_flush", flush()).await?["code"],
        "STORAGE_ERROR"
    );
    let mut note = put("still live");
    note["key"] = json!("fresh");
    let saved = client.call("blackboard_put", note).await?;
    assert_eq!(saved["consolidation_scheduled"], false);
    assert_eq!(
        client.sync("s", 1).await?["entries"][0]["content"],
        "still live"
    );
    client.close().await?;
    let error = timeout(Duration::from_secs(3), daemon.stop())
        .await?
        .unwrap_err();
    assert!(error.to_string().contains("unlock unconfirmed"), "{error}");

    let passive = Daemon::start(&db.database()).await?;
    let client = Client::connect(&passive.url).await?;
    assert_eq!(
        wait(&client, &receipt, "succeeded").await?["attempt_count"],
        1
    );
    let saved = client.call("blackboard_put", put("passive")).await?;
    assert_eq!(saved["consolidation_scheduled"], false);
    client.close().await?;
    passive.stop().await?;
    db.stop()
}

#[tokio::test]
async fn empty_claim_is_invalid_but_absent_claim_is_a_noop() -> Result<()> {
    let db = Cluster::start()?;
    let store = Arc::new(PgStore::connect(&db.database()).await?);
    let sql = connect(&db.database()).await?;
    let reads = Arc::new(Reads::default());
    let models = Arc::new(Models::default());
    // A producer that returns an empty claim must not be asked to retry
    // the malformed batch, even when the selector matches no topics.
    for (auto, topics) in [
        (true, json!(null)),
        (false, json!(["db"])),
        (false, json!([])),
    ] {
        let mut snap = snapshot();
        snap.entries.clear();
        let (finish, done) = tokio::sync::oneshot::channel();
        let producer = Arc::new(Producer {
            auto,
            claim: std::sync::Mutex::new(Some(Claim(snap, finish, AtomicUsize::new(0)))),
        });
        let (wake, wakes) = mpsc::channel(1);
        let (worker, task) = ConsolidationWorker::start(
            producer,
            wakes,
            store.clone(),
            models.clone(),
            reads.clone(),
            Default::default(),
        );
        let mut request = flush();
        request["topics"] = topics;
        if auto {
            wake.send(()).await?;
        } else {
            assert!(matches!(
                worker.flush(serde_json::from_value(request.clone())?).await,
                Err(MemoryError::InvalidInput("Empty summary scope or batch"))
            ));
        }
        assert_eq!(timeout(Duration::from_secs(2), done).await??, "manual only");
        let receipt = worker
            .flush(serde_json::from_value(request)?)
            .await
            .ok()
            .unwrap();
        assert_eq!(receipt.job_id, None);
        assert_eq!(receipt.entries_captured, 0);
        drop(worker);
        timeout(Duration::from_secs(2), task).await??;
    }
    assert_eq!(reads.calls.load(Ordering::SeqCst), 0);
    assert_eq!(models.calls.load(Ordering::SeqCst), 0);
    let rows = sql
        .query_one("SELECT count(*) FROM shakespeare_demo.jobs", &[])
        .await?;
    assert_eq!(rows.get::<_, i64>(0), 0);
    db.stop()
}
