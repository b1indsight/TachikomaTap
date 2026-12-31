//! Hybrid scheduling and live notes with mixed query media.
use super::*;

// Observe the SQL running while the encoder is paused. A serial implementation
// cannot reach the database until the model has been resumed.
#[tokio::test]
async fn hybrid_overlaps_native_encoding_and_bm25() -> Result<()> {
    use tokio::time::{Duration, timeout};
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Runtime::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    client.save_document(save(vec![image()])).await?;
    let (observer, connection) =
        tokio_postgres::connect(&db.database(), tokio_postgres::NoTls).await?;
    tokio::spawn(connection);
    models.pause.store(true, SeqCst);
    let mut query = native("image", &image());
    query["query"] = json!("diagram");
    let observe = async {
        models.started.notified().await;
        let sql = "SELECT EXISTS(SELECT FROM pg_stat_activity WHERE pid <> pg_backend_pid()
            AND state='idle' AND query LIKE '%WITH corpus AS%')";
        while !observer.query_one(sql, &[]).await?.get::<_, bool>(0) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        models.resume.notify_one();
        Ok::<_, anyhow::Error>(())
    };
    let (hits, ()) = timeout(Duration::from_secs(4), async {
        tokio::try_join!(client.call("memory_query", query), observe)
    })
    .await??;
    assert!(hits["trace"]["design:2"]["lexical_score"].is_number());
    assert!(hits["trace"]["design:2"]["vector_score"].is_number());
    client.close().await?;
    daemon.stop().await?;
    drop(observer);
    db.stop()
}

pub(super) async fn mixed_both(
    writer: &Client,
    reader: &Client,
    models: &Runtime,
    items: &[Value],
    root: &std::path::Path,
    saved: &Value,
) -> Result<()> {
    for (namespace, session, content) in [
        ("team", "s", "diagram note"),
        ("other", "s", "diagram foreign"),
        ("team", "elsewhere", "diagram private"),
    ] {
        writer
            .call(
                "blackboard_put",
                json!({"namespace":namespace,"session_id":session,
            "topic":"design","key":"diagram","content":content,"agent_id":"writer",
            "expected_version":0,"ttl_seconds":1800}),
            )
            .await?;
    }
    let files = || std::fs::read_dir(root).unwrap().count();
    let before = files();
    // A distinct inline PNG detects accidental publication even with dedup.
    let fixtures = png_fixtures();
    let mut q = search();
    q["scope"] = json!("both");
    q["session_id"] = json!("s");
    q["query_modality"] = json!("mixed");
    q["query_attachments"] =
        json!([{"mime_type":"image/png","base64":fixtures["valid"]["text"]},items[1],items[2]]);
    let pure = reader.call("memory_query", q.clone()).await?;
    assert_eq!(pure["degraded"], false);
    assert_eq!(
        pure["rerank_skipped_reason"],
        "non_text_query_without_text_surrogate"
    );
    assert!(
        pure["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .all(|b| b["tier"] == "long_term")
    );
    assert_eq!(pure["media_attachments"], saved["media_attachments"]);
    for key in ["query", "enable_query_captioning"] {
        let mut request = q.clone();
        request[key] = if key == "query" {
            json!("diagram")
        } else {
            json!(true)
        };
        let hits = reader.call("memory_query", request).await?;
        assert_eq!(hits["degraded"], false);
        assert!(hits["rerank_skipped_reason"].is_null());
        assert_eq!(hits["media_attachments"], saved["media_attachments"]);
        let blocks = hits["blocks"].as_array().unwrap();
        assert_eq!(blocks.len(), 5);
        assert_eq!(blocks[3]["tier"], "short_term");
        assert_eq!(blocks[3]["content"], "diagram note");
        assert!(
            blocks[..3]
                .iter()
                .chain(&blocks[4..])
                .all(|b| b["tier"] == "long_term" && b["source"] == "design")
        );
        assert_eq!(hits["trace"]["design:2"]["rerank_score"], 0.9);
    }
    assert_eq!(models.mixed_queries.load(SeqCst), 3);
    assert_eq!(files(), before);
    Ok(())
}

// Invalid SQL-bound strings must not trigger either stage of media inference.
#[tokio::test]
async fn invalid_query_fields_before_inference() -> Result<()> {
    use tachikoma_rag::{Memory, MemoryError};
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Runtime::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let mut captioned = native("image", &image());
    captioned["enable_query_captioning"] = json!(true);
    let mut text = search();
    text["query"] = json!("diagram");
    let mut metadata = search();
    metadata["mode"] = json!("metadata_exact");
    metadata["rerank"] = json!(false);
    let mut cases = vec![];
    for base in [captioned.clone(), text, metadata.clone()] {
        for (key, value) in [
            ("namespace", json!("bad\0team")),
            ("namespace", json!("  ")),
            ("session_id", json!("s\0")),
            ("query", json!("diagram\0")),
            ("filters", json!({"tags":["bad\0tag"]})),
            ("filters", json!({"source_id":"bad\0id"})),
            (
                "filters",
                json!({"metadata":{"nested":[{"bad\0key":true}]}}),
            ),
            (
                "filters",
                json!({"metadata":{"nested":[{"key":"bad\0value"}]}}),
            ),
        ] {
            let mut request = base.clone();
            request[key] = value;
            cases.push(request);
        }
    }
    let mut both = captioned.clone();
    both["scope"] = json!("both");
    both["session_id"] = json!("s\0other");
    cases.push(both);
    let local = json!({"namespace":"team","session_id":"s","scope":"short_term","mode":"lexical_bm25","query":"metric","top_k":8});
    // Lexical requests still reach PostgreSQL when the scope expands.
    for scope in ["both", "long_term"] {
        for field in ["namespace", "session_id"] {
            let mut request = local.clone();
            request["scope"] = json!(scope);
            request[field] = json!("team\0a");
            cases.push(request);
        }
    }
    for (field, value) in [
        ("query", json!("metric\0")),
        ("filters", json!({"metadata":{"bad\0key":true}})),
        ("filters", json!({"metadata":{"key":"bad\0value"}})),
    ] {
        let mut request = local.clone();
        request[field] = value;
        cases.push(request);
    }
    // Prefer input validation even over a malformed attachment.
    captioned["query_attachments"][0]["base64"] = json!("broken");
    captioned["namespace"] = json!("bad\0team");
    cases.push(captioned);
    for request in &cases {
        assert_eq!(
            client.rejection("memory_query", request.clone()).await?["code"],
            "INVALID_INPUT"
        );
    }
    assert_eq!(models.calls.load(SeqCst), 0);
    // A valid request still exposes a real database failure.
    db.sql("ALTER TABLE shakespeare_demo.passages RENAME TO temporarily_missing")?;
    assert_eq!(
        client.rejection("memory_query", metadata).await?["code"],
        "STORAGE_ERROR"
    );
    db.sql("ALTER TABLE shakespeare_demo.temporarily_missing RENAME TO passages")?;
    client.close().await?;
    daemon.stop().await?;
    let (board, _) =
        tachikoma_blackboard::Blackboard::with_consolidation(Default::default(), manual());
    let store = tachikoma_store_pg::PgStore::connect(&db.database()).await?;
    let (memory, worker) = Memory::start(Arc::new(board), Arc::new(store), None);
    let mut live = local;
    live["namespace"] = json!("team\0a");
    live["session_id"] = json!("s\0b");
    assert!(memory.query(serde_json::from_value(live)?).await.is_ok());
    for request in cases {
        assert!(matches!(
            memory.query(serde_json::from_value(request)?).await,
            Err(MemoryError::InvalidInput(_))
        ));
    }
    drop(memory);
    worker.await?;
    db.stop()
}

#[tokio::test]
async fn cancelled_native_dispatch_tracks_only_its_memory() -> Result<()> {
    use tachikoma_rag::Memory;
    use tokio::time::{Duration, timeout};
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let store = Arc::new(tachikoma_store_pg::PgStore::connect(&db.database()).await?);
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let pause = Arc::new(NativePause::default());
    let models = Arc::new(Runtime {
        native_pause: Some(pause.clone()),
        ..Default::default()
    });
    let start = || {
        Memory::with_runtime(
            Arc::new(tachikoma_blackboard::Blackboard::default()),
            store.clone(),
            models.clone(),
            media.clone(),
            Default::default(),
        )
    };
    let (memory, worker) = start();
    let (other, second) = start();
    let calls = memory.blocking_calls().unwrap();
    let q = serde_json::from_value(native("image", &image()))?;
    tokio::select! {
        _=memory.query(q)=> panic!("native worker did not pause"),
        started=timeout(Duration::from_secs(3),pause.started.notified())=>started?,
    }
    timeout(
        Duration::from_secs(1),
        other.blocking_calls().unwrap().drained(),
    )
    .await?;
    assert!(
        timeout(Duration::from_millis(20), calls.drained())
            .await
            .is_err()
    );
    pause.release.notify_one();
    timeout(Duration::from_secs(2), calls.drained()).await?;
    drop((memory, other));
    worker.await?;
    second.await?;
    drop(store);
    db.stop()
}

// The daemon may cancel its handler, but cannot report a clean shutdown
// while the dispatched native operation is still running.
#[tokio::test]
async fn native_shutdown_reports_timeout_and_releases_backend() -> Result<()> {
    use tokio::time::{Duration, timeout};
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let pause = Arc::new(NativePause::default());
    let models = Arc::new(Runtime {
        native_pause: Some(pause.clone()),
        ..Default::default()
    });
    let daemon = Daemon::with_runtime(
        &db.database(),
        models,
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let query =
        tokio::spawn(async move { client.call("memory_query", native("image", &image())).await });
    timeout(Duration::from_secs(3), pause.started.notified()).await?;
    let stopped = timeout(Duration::from_secs(10), daemon.stop()).await?;
    pause.release.notify_one();
    timeout(Duration::from_secs(2), pause.exited.notified()).await?;
    let message = stopped.unwrap_err().to_string();
    assert!(message.contains("blocking inference"), "{message}");
    let _ = timeout(Duration::from_secs(2), query).await??;
    Daemon::start(&db.database()).await?.stop().await?;
    db.stop()
}
