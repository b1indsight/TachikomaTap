//! Exercise worker failure boundaries through independent HTTP and SQL connections.
use super::*;

#[tokio::test]
async fn locked_receipt_converges_after_begin_and_failure_time_out() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(
        &format!("{} options='-c lock_timeout=300ms'", db.database()),
        models.clone(),
        &root,
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let mut observer = connect(&db.database()).await?;
    let (lock, receipt) = hold_receipt(&db, &client, &mut observer).await?;
    let mut edit = put("new metric");
    edit["expected_version"] = json!(1);
    client.call("blackboard_put", edit).await?;
    assert_eq!(
        client.rejection("blackboard_flush", flush()).await?["code"],
        "JOB_QUEUE_SATURATED"
    );
    lock.commit().await?;
    let failed = wait(&client, &receipt, "failed").await?;
    assert_eq!(failed["attempt_count"], 0);
    assert_eq!(failed["sources"]["entries"][0]["version"], 1);
    let fresh = flush_after_release(&client).await?;
    let job = wait(&client, &fresh, "succeeded").await?;
    assert_eq!(job["sources"]["entries"][0]["version"], 2);
    assert_eq!(models.calls.load(Ordering::SeqCst), 1);
    assert_eq!(durable(&client, 1).await?[0]["content"], "new metric");
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn shutdown_cancels_blocked_query_and_releases_backend() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let observer = connect(&db.database()).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut request = query();
    request["query"] = json!("pause query");
    let query = tokio::spawn(async move { client.call("memory_query", request).await });
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    timeout(Duration::from_secs(8), daemon.stop()).await??;
    // Keep the caller alive through shutdown. Its disconnect must not be
    // what finally releases the private database session.
    timeout(Duration::from_secs(1), models.cancelled.notified()).await?;
    observer
        .batch_execute("SET lock_timeout='1s'; SELECT pg_advisory_xact_lock(78643402)")
        .await?;
    let restarted = Daemon::start(&db.database()).await?;
    restarted.stop().await?;
    let _ = timeout(Duration::from_secs(2), query).await??;
    db.stop()
}

async fn direct_failure(client: &Client, request: Value) -> Result<Value> {
    let receipt = client.call("memory_save", request).await?;
    timeout(Duration::from_secs(3), async {
        loop {
            let job = client
                .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
                .await?;
            if job["status"] == "failed" {
                return Ok(job);
            }
            assert_ne!(job["status"], "succeeded");
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?
}

#[tokio::test]
async fn direct_panic_does_not_stop_the_writer() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let daemon = start(&db.database(), Arc::new(Models::default()), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let failure = direct_failure(&client, direct("panic direct")).await?;
    assert!(failure["error"].as_str().unwrap().contains("panicked"));
    assert_eq!(
        client.save_document(direct("later save")).await?["status"],
        "succeeded"
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn nul_provenance_is_rejected_before_mutating_the_board() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let daemon = start(&db.database(), Arc::new(Models::default()), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    for field in ["key", "namespace", "session_id", "agent_id", "topic"] {
        let mut note = put("metric");
        note[field] = json!("bad\0field");
        assert_eq!(
            client.rejection("blackboard_put", note).await?["code"],
            "INVALID_INPUT"
        );
    }
    assert_eq!(
        client.call("blackboard_put", put("metric")).await?["version"],
        1
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn summary_byte_limit_counts_scope_tags_and_each_revision() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    // 12 scope bytes, plus 2+1+1+3 per entry for topic, key, agent and tag.
    for (key, bytes) in [("a", 17000), ("b", 15742), ("c", 17000), ("d", 15743)] {
        let mut note = put(&"x".repeat(bytes));
        note["key"] = json!(key);
        note["tags"] = json!(["中"]);
        client.call("blackboard_put", note).await?;
    }
    let receipt = client.call("blackboard_flush", flush()).await?;
    let job = wait(&client, &receipt, "succeeded").await?;
    assert_eq!(job["sources"]["entries"].as_array().unwrap().len(), 4);
    assert_eq!(models.calls.load(Ordering::SeqCst), 3);
    let mut note = put(&"x".repeat(32768 - 12 - 2 - 6 - 1 + 1));
    note["expected_version"] = json!(0);
    client.call("blackboard_put", note).await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    let failed = wait(&client, &receipt, "failed").await?;
    assert_eq!(failed["attempt_count"], 1);
    assert!(failed["error"].as_str().unwrap().contains("32768"));
    assert_eq!(models.calls.load(Ordering::SeqCst), 3);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn document_byte_limit_counts_each_heading_and_utf8_body() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut request = direct("");
    let mut body = String::new();
    let mut spans = vec![];
    for len in [16383, 16383, 16384, 16383] {
        if !body.is_empty() {
            body.push('\n');
        }
        body.push_str(&"文".repeat(len / 3));
        body.push_str(&"a".repeat(len % 3));
        spans.push(json!({"end":body.len(),"heading_path":"D","metadata":{}}));
    }
    request["content"] = json!(body);
    request["spans"] = json!(spans);
    client.save_document(request).await?;
    assert_eq!(models.documents.load(Ordering::SeqCst), 3);
    let mut huge = direct(&"x".repeat(32768));
    huge["spans"] = json!([{"end":32768,"metadata":{}}]);
    let failed = direct_failure(&client, huge).await?;
    assert!(failed["error"].as_str().unwrap().contains("32768"));
    assert_eq!(models.documents.load(Ordering::SeqCst), 3);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn hold_receipt<'a>(
    db: &Cluster,
    client: &Client,
    observer: &'a mut tokio_postgres::Client,
) -> Result<(tokio_postgres::Transaction<'a>, Value)> {
    // Pause the first transition after reserving the row. The observer takes
    // that row as soon as begin times out, blocking the failure update too.
    observer
        .batch_execute(
            "SET search_path TO shakespeare_demo;
      CREATE FUNCTION hold_begin() RETURNS trigger LANGUAGE plpgsql AS $$
      BEGIN PERFORM pg_advisory_xact_lock(81099); RETURN NEW; END $$;
      CREATE TRIGGER hold_begin BEFORE UPDATE ON jobs FOR EACH ROW
      WHEN (NEW.status='running') EXECUTE FUNCTION hold_begin();",
        )
        .await?;
    let lock = observer.transaction().await?;
    lock.batch_execute("SELECT pg_advisory_xact_lock(81099)")
        .await?;
    client
        .call("blackboard_put", put("original metric"))
        .await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    let row = lock
        .query_one("SELECT status FROM jobs FOR UPDATE", &[])
        .await?;
    assert_eq!(row.get::<_, String>(0), "queued");
    timeout(Duration::from_secs(4), async {
        while db
            .log()
            .unwrap()
            .matches("canceling statement due to lock timeout")
            .count()
            < 2
        {
            sleep(Duration::from_millis(20)).await;
        }
    })
    .await?;
    Ok((lock, receipt))
}

#[tokio::test]
async fn interrupted_reconciliation_exposes_shutdown_error_and_restart_recovers() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let daemon = start(
        &format!("{} options='-c lock_timeout=300ms'", db.database()),
        Arc::new(Models::default()),
        &root,
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let mut observer = connect(&db.database()).await?;
    let (lock, receipt) = hold_receipt(&db, &client, &mut observer).await?;
    client.close().await?;
    // The owner cannot persist cancellation while the row is still locked.
    assert!(
        timeout(Duration::from_secs(8), daemon.stop())
            .await?
            .is_err()
    );
    lock.commit().await?;
    let restarted = Daemon::start(&db.database()).await?;
    let client = Client::connect(&restarted.url).await?;
    let job = wait(&client, &receipt, "failed").await?;
    assert_eq!(job["error"], "daemon restarted during ingestion");
    assert_eq!(job["attempt_count"], 0);
    client.close().await?;
    restarted.stop().await?;
    db.stop()
}

// An older producer can bypass MCP validation. A permanently rejected JSONB
// source must not enter the board's automatic release/retry cycle.
#[tokio::test]
async fn preexisting_unrepresentable_note_stays_manual() -> Result<()> {
    use tachikoma_blackboard::Blackboard;
    use tachikoma_core::{
        BlackboardStore, Put,
        consolidation::{Capture, ConsolidationSource},
    };
    use tachikoma_rag::{ConsolidationWorker, MemoryError};
    use tachikoma_store_pg::PgStore;
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let (board, wakes) = Blackboard::with_consolidation(Default::default(), manual());
    board
        .put(Put {
            namespace: "shakespeare".into(),
            session_id: "s".into(),
            topic: "db".into(),
            key: "bad\0key".into(),
            content: "old".into(),
            agent_id: "a".into(),
            ttl_seconds: 3600,
            tags: vec![],
            attachments: vec![],
            expected_version: 0,
        })
        .unwrap();
    let board = Arc::new(board);
    let (worker, task) = ConsolidationWorker::start(
        board.clone(),
        wakes,
        Arc::new(PgStore::connect(&db.database()).await?),
        Arc::new(Models::default()),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
    );
    let result = worker.flush(serde_json::from_value(flush())?).await;
    assert!(matches!(result, Err(MemoryError::InvalidInput(_))));
    drop(worker);
    task.await?;
    assert!(board.capture(Capture::Automatic).unwrap().is_none());
    assert!(
        board
            .capture(Capture::Flush {
                namespace: "shakespeare",
                session_id: "s",
                topics: None
            })
            .unwrap()
            .is_some()
    );
    db.stop()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn foreign_publication_cannot_advance_the_owner() -> Result<()> {
    use tachikoma_core::{JobRequest, LongTermStore, Passage, Save};
    use tachikoma_store_pg::PgStore;
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = Daemon::production_with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let revision = client.call("blackboard_put", put("pause metric")).await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    timeout(Duration::from_secs(3), models.started.notified()).await?;
    let job = wait(&client, &receipt, "running").await?;
    // A different backend may inspect the job but cannot publish it.
    let writer = PgStore::production(&db.database(), "fixture").await?;
    let source: String = connect(&db.database())
        .await?
        .query_one("SELECT source_id FROM shakespeare_demo.documents", &[])
        .await?
        .get(0);
    let request: Save = serde_json::from_value(
        json!({"namespace":"shakespeare","source_id":source,"agent_id":"consolidation",
        "title":"Stored","content":"metric","metadata":{"sources":"wrong document"}}),
    )?;
    let passage = Passage {
        original: None,
        parent_order: 0,
        parent_title: "Stored".into(),
        heading_path: "Stored".into(),
        joiner: String::new(),
        suffix: String::new(),
        start_byte: 0,
        end_byte: 6,
        content: "metric".into(),
        overlap_prefix_len: 0,
        metadata: serde_json::from_value(json!({"sources":"wrong passage","other":"allowed"}))?,
        tokens: vec!["metric".into()],
        vector: Some(vector()),
    };
    let JobRequest { job_id } = serde_json::from_value(json!({"job_id":receipt["job_id"]}))?;
    assert!(
        writer
            .commit(
                tachikoma_core::Attempt::first(job_id),
                request,
                vec![passage],
                Some("fixture")
            )
            .await
            .is_err()
    );
    assert_eq!(wait(&client, &receipt, "running").await?, job);
    models.resume.notify_one();
    assert_eq!(flush_after_release(&client).await?["entries_captured"], 0);
    assert_eq!(
        wait(&client, &receipt, "succeeded").await?["attempt_count"],
        1
    );
    let hit = durable(&client, 1).await?[0].clone();
    assert_eq!(hit["content"], "pause metric");
    assert_eq!(hit["metadata"]["sources"], job["sources"]);
    assert!(hit["metadata"].get("other").is_none());
    assert_eq!(
        job["sources"]["entries"][0]["entry_id"],
        revision["entry_id"]
    );
    assert_eq!(job["sources"]["entries"][0]["version"], revision["version"]);
    assert!(connect(&db.database()).await?.query_one("SELECT d.metadata->'sources'=j.sources AND NOT(p.metadata ? 'sources') FROM shakespeare_demo.documents d JOIN shakespeare_demo.jobs j ON j.job_id=d.revision JOIN shakespeare_demo.passages p ON p.document_id=d.document_id",&[]).await?.get::<_,bool>(0));
    assert_eq!(models.calls.load(Ordering::SeqCst), 1);
    drop(writer);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn summary_media_retry_classification() -> Result<()> {
    use tachikoma_core::media::MediaStore;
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
    let client = Client::connect(&daemon.url).await?;
    let fixtures: Value =
        serde_json::from_str(include_str!("../../../../../fixtures/png-metadata.json"))?;
    let mut note = put("metric");
    note["attachments"] = json!([{"mime_type":"image/png","base64":fixtures["large"]["one_over"]}]);
    client.call("blackboard_put", note.clone()).await?;
    for _ in 0..2 {
        let receipt = client.call("blackboard_flush", flush()).await?;
        let job = wait(&client, &receipt, "failed").await?;
        assert_eq!(job["attempt_count"], 1);
        assert!(
            job["error"].as_str().unwrap().contains("png_metadata"),
            "{job}"
        );
        assert_eq!(
            client.sync("s", 0).await?["entries"][0]["content"],
            "metric"
        );
    }
    assert_eq!(models.calls.load(Ordering::SeqCst), 0);
    note["expected_version"] = json!(1);
    note["attachments"][0]["base64"] = fixtures["valid"]
        .as_object()
        .unwrap()
        .values()
        .next()
        .unwrap()
        .clone();
    client.call("blackboard_put", note.clone()).await?;
    let hold = || {
        media.validate(
            "shakespeare",
            serde_json::from_value(note["attachments"].clone()).unwrap(),
        )
    };
    let permits = [hold().await.unwrap(), hold().await.unwrap()];
    let receipt = client.call("blackboard_flush", flush()).await?;
    let retry = wait(&client, &receipt, "retry_pending").await?;
    assert!(retry["error"].as_str().unwrap().contains("Busy"), "{retry}");
    drop(permits);
    let job = wait(&client, &receipt, "succeeded").await?;
    assert_eq!(job["attempt_count"], 2);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}
