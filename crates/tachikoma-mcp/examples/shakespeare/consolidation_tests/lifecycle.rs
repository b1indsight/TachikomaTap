//! Coordinate real database clients independently of the HTTP requests.
use super::*;
use tachikoma_core::LongTermStore;
use tachikoma_store_pg::PgStore;

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn upgrade_waits_for_v3_session_and_preserves_old_jobs() -> Result<()> {
    let db = indexed()?;
    drop(PgStore::production(&db.database(), "fixture").await?);
    let old = connect(&db.database()).await?;
    old.batch_execute(
        "SET search_path TO shakespeare_demo,public;
        ALTER TABLE passages DROP COLUMN media_caption, DROP COLUMN modality, DROP COLUMN asset_id, DROP COLUMN asset_namespace;
        DROP TABLE media_assets;
        ALTER TABLE documents DROP CONSTRAINT documents_document_id_namespace_key;
        ALTER TABLE documents DROP COLUMN source_kind;
        ALTER TABLE jobs DROP COLUMN job_kind, DROP COLUMN sources, DROP COLUMN retry_at;
        UPDATE memory_schema SET version=3;
        CREATE TABLE upgrades(version integer);
        CREATE FUNCTION count_upgrade() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN INSERT INTO shakespeare_demo.upgrades VALUES(NEW.version); RETURN NEW; END $$;
        CREATE TRIGGER count_upgrade AFTER UPDATE OF version ON memory_schema
        FOR EACH ROW EXECUTE FUNCTION count_upgrade();
        SELECT pg_advisory_lock_shared(78643402)",
    )
    .await?;
    let legacy="WITH reserved AS (
        INSERT INTO documents(namespace,source_id) VALUES('legacy','one')
        ON CONFLICT(namespace,source_id) DO UPDATE SET source_id=excluded.source_id RETURNING document_id
    ) INSERT INTO jobs(document_id,owner_pid,owner_start)
      SELECT document_id,pid,backend_start FROM reserved,pg_stat_activity WHERE pid=pg_backend_pid()";
    old.execute(legacy, &[]).await?;
    let attempt = timeout(
        Duration::from_secs(4),
        PgStore::production(&db.database(), "fixture"),
    )
    .await?;
    assert!(attempt.is_err());
    assert_eq!(
        old.query_one("SELECT version FROM memory_schema", &[])
            .await?
            .get::<_, i32>(0),
        3
    );
    old.execute(legacy, &[]).await?;
    let history = old.query("SELECT job_id FROM jobs", &[]).await?;
    assert_eq!(history.len(), 2);
    drop(old);
    let start = tokio::sync::Barrier::new(2);
    let open = || async {
        start.wait().await;
        PgStore::production(&db.database(), "fixture").await
    };
    let (first, second) = timeout(Duration::from_secs(6), async {
        tokio::try_join!(open(), open())
    })
    .await??;
    for row in history {
        let id = row.get(0);
        let a = first.status(id).await?;
        let b = second.status(id).await?;
        assert_eq!(a.status, "failed");
        assert_eq!(a.job_kind, "direct_ingest");
        assert_eq!(serde_json::to_value(a)?, serde_json::to_value(b)?);
    }
    let check = connect(&db.database()).await?;
    let version = check
        .query_one(
            "SELECT array_agg(version ORDER BY version) FROM shakespeare_demo.upgrades",
            &[],
        )
        .await?;
    // The v7 rebuild includes the media tokens formerly updated in v6.
    assert_eq!(version.get::<_, Vec<i32>>(0), [4, 5, 7]);
    let rows = check
        .query_one(
            "SELECT count(*),count(DISTINCT document_id)
         FROM shakespeare_demo.jobs JOIN shakespeare_demo.documents USING(document_id)
         WHERE job_kind='direct_ingest' AND source_kind='direct_save'
         AND source_id='one' AND status='failed'",
            &[],
        )
        .await?;
    assert_eq!((rows.get::<_, i64>(0), rows.get::<_, i64>(1)), (2, 1));
    drop((first, second));
    db.stop()
}

#[tokio::test]
async fn unrelated_direct_save_completes_while_one_receipt_is_locked() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::start(&format!(
        "{} options='-c lock_timeout=250ms'",
        db.database()
    ))
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let mut observer = connect(&db.database()).await?;
    observer
        .batch_execute(
            "SET search_path TO shakespeare_demo;
      CREATE FUNCTION hold_first() RETURNS trigger LANGUAGE plpgsql AS $$
      BEGIN PERFORM pg_advisory_xact_lock(81099); RETURN NEW; END $$;
      CREATE TRIGGER hold_first BEFORE UPDATE ON jobs FOR EACH ROW
      WHEN (NEW.status='running' AND NEW.generation=1) EXECUTE FUNCTION hold_first();",
        )
        .await?;
    let lock = observer.transaction().await?;
    lock.batch_execute("SELECT pg_advisory_xact_lock(81099)")
        .await?;
    let first = client.call("memory_save", direct("blocked")).await?;
    lock.query_one("SELECT * FROM jobs FOR UPDATE", &[]).await?;
    timeout(Duration::from_secs(3), async {
        while db
            .log()
            .unwrap()
            .matches("canceling statement due to lock timeout")
            .count()
            < 2
        {
            sleep(Duration::from_millis(10)).await;
        }
    })
    .await?;
    let mut other = direct("other");
    other["source_id"] = json!("second");
    other["metadata"] = json!({"sources":"document"});
    other["spans"] = json!([{"end":5,"metadata":{"sources":"passage"}}]);
    let job = timeout(Duration::from_secs(3), client.save_document(other)).await??;
    assert_eq!(job["status"], "succeeded");
    assert_eq!(
        client
            .call("memory_query", super::super::lexical("other", 1))
            .await?["blocks"][0]["metadata"]["sources"],
        "passage"
    );
    lock.commit().await?;
    timeout(Duration::from_secs(4), async {
        loop {
            let job = client
                .call("memory_job_status", json!({"job_id":first["job_id"]}))
                .await?;
            if job["status"] == "failed" {
                assert_eq!(job["attempt_count"], 0);
                break;
            }
            sleep(Duration::from_millis(20)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    client.close().await?;
    daemon.stop().await?;
    assert_eq!(
        observer
            .query_one("SELECT count(*) FROM jobs", &[])
            .await?
            .get::<_, i64>(0),
        2
    );
    db.stop()
}

#[tokio::test]
async fn shutdown_releases_a_blocked_direct_reservation() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::start(&db.database()).await?;
    let client = Client::connect(&daemon.url).await?;
    client.save_document(direct("existing")).await?;
    let mut observer = connect(&db.database()).await?;
    observer
        .batch_execute(
            "SET search_path TO shakespeare_demo;
            CREATE FUNCTION block_reservation() RETURNS trigger LANGUAGE plpgsql AS $$
            BEGIN PERFORM set_config('lock_timeout','0',true); RETURN NEW; END $$;
            CREATE TRIGGER block_reservation BEFORE INSERT ON documents FOR EACH ROW
            EXECUTE FUNCTION block_reservation()",
        )
        .await?;
    let lock = observer.transaction().await?;
    lock.query_one("SELECT * FROM documents FOR UPDATE", &[])
        .await?;
    disconnect_while_locked(client, &lock).await?;
    timeout(Duration::from_secs(8), daemon.stop()).await??;
    let probe = connect(&db.database()).await?;
    probe
        .batch_execute("SET lock_timeout='1s'; SELECT pg_advisory_xact_lock(78643402)")
        .await?;
    lock.commit().await?;
    let restarted = Daemon::start(&db.database()).await?;
    let client = Client::connect(&restarted.url).await?;
    assert_eq!(
        observer
            .query_one("SELECT count(*) FROM jobs", &[])
            .await?
            .get::<_, i64>(0),
        1
    );
    client.save_document(direct("new")).await?;
    client.close().await?;
    restarted.stop().await?;
    db.stop()
}

#[tokio::test]
async fn one_listwise_call_covers_fifty_long_utf8_passages() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut input = direct("");
    let mut spans = Vec::new();
    let mut content = String::new();
    for i in 1..=50 {
        if i > 1 {
            content.push('\n');
        }
        content.push_str(&format!("{i:02} rank {}", "文🧭".repeat(110)));
        spans.push(json!({"end":content.len(),"metadata":{}}));
    }
    input["content"] = json!(content);
    input["spans"] = json!(spans);
    client.save_document(input).await?;
    let mut request = query();
    request["scope"] = json!("long_term");
    request["query"] = json!("rank");
    request["top_k"] = json!(1);
    let result = client.call("memory_query", request.clone()).await?;
    assert_eq!(result["degraded"], false);
    assert_eq!(models.rankings.load(Ordering::SeqCst), 1);
    assert_eq!(result["blocks"][0]["passage_id"], "direct:50");
    assert!(result["blocks"][0]["content"].as_str().unwrap().len() > 750);
    for i in 1..=50 {
        assert_eq!(
            result["trace"][format!("direct:{i}")]["rerank_score"].as_f64(),
            Some(i as f64)
        );
    }
    request["query"] = json!("offline");
    assert_eq!(
        client.call("memory_query", request).await?["degradation_reason"],
        "reranker_unavailable"
    );
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn disconnect_while_locked(
    client: Client,
    lock: &tokio_postgres::Transaction<'_>,
) -> Result<()> {
    let saving =
        tokio::spawn(async move { client.call("memory_save", direct("replacement")).await });
    let wait_sql = "SELECT EXISTS (SELECT FROM pg_stat_activity
        WHERE pg_backend_pid()=ANY(pg_blocking_pids(pid)))";
    timeout(Duration::from_secs(3), async {
        while !lock.query_one(wait_sql, &[]).await?.get::<_, bool>(0) {
            sleep(Duration::from_millis(10)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    saving.abort();
    let _ = saving.await;
    Ok(())
}

#[tokio::test]
async fn disconnected_direct_save_still_has_one_owner() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::start(&db.database()).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut observer = connect(&db.database()).await?;
    observer
        .batch_execute("SET search_path TO shakespeare_demo")
        .await?;
    let mut invalid = direct("bad");
    invalid["source_id"] = json!("bad\0source");
    assert_eq!(
        client.rejection("memory_save", invalid).await?["code"],
        "INVALID_INPUT"
    );
    client.save_document(direct("existing")).await?;
    let lock = observer.transaction().await?;
    lock.query_one("SELECT * FROM documents FOR UPDATE", &[])
        .await?;
    disconnect_while_locked(client, &lock).await?;
    lock.commit().await?;
    daemon.stop().await?;
    let rows = observer
        .query_one(
            "SELECT count(*),count(*) FILTER (WHERE status='succeeded' AND attempt_count=1)
         FROM jobs",
            &[],
        )
        .await?;
    assert_eq!((rows.get::<_, i64>(0), rows.get::<_, i64>(1)), (2, 2));
    assert_eq!(
        observer
            .query_one("SELECT content FROM passages", &[])
            .await?
            .get::<_, String>(0),
        "replacement"
    );
    db.stop()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forced_stop_waits_for_summary_cleanup_and_unlocks_before_return() -> Result<()> {
    forced_summary_stop(false).await
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forced_stop_reports_summary_cleanup_timeout() -> Result<()> {
    forced_summary_stop(true).await
}

async fn forced_summary_stop(exceed_deadline: bool) -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let started = Arc::new(Notify::new());
    let finished = Arc::new(Notify::new());
    let (release, hold) = std::sync::mpsc::channel();
    *models.cleanup.lock().unwrap() = Some(Cleanup {
        started: started.clone(),
        release: hold,
        finished: finished.clone(),
    });
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let observer = connect(&db.database()).await?;
    client.call("blackboard_put", put("pause metric")).await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    client.close().await?;
    let mut stopping = tokio::spawn(daemon.stop());
    timeout(Duration::from_secs(6), started.notified()).await?;
    if exceed_deadline {
        let error = timeout(Duration::from_secs(3), stopping)
            .await??
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "Shutdown incomplete: worker cleanup timed out"
        );
        release.send(())?;
    } else {
        assert!(
            timeout(Duration::from_millis(250), &mut stopping)
                .await
                .is_err()
        );
        release.send(())?;
        timeout(Duration::from_secs(2), stopping).await???;
        let lock = observer
            .query_one("SELECT pg_try_advisory_xact_lock(78643402)", &[])
            .await?;
        assert!(lock.get::<_, bool>(0));
    }
    timeout(Duration::from_secs(1), finished.notified()).await?;
    let restarted = Daemon::start(&db.database()).await?;
    let client = Client::connect(&restarted.url).await?;
    let job = wait(&client, &receipt, "failed").await?;
    assert_eq!(job["attempt_count"], 1);
    assert_eq!(
        job["error"],
        if exceed_deadline {
            "daemon restarted during ingestion"
        } else {
            "daemon shutdown"
        }
    );
    client.close().await?;
    restarted.stop().await?;
    db.stop()
}

#[tokio::test]
async fn dropping_daemon_drains_accepted_summary_and_query() -> Result<()> {
    let db = Cluster::start()?;
    let observer = connect(&db.database()).await?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = start(&db.database(), models.clone(), &root).await?;
    let writer = Client::connect(&daemon.url).await?;
    writer.call("blackboard_put", put("pause metric")).await?;
    let receipt = writer.call("blackboard_flush", flush()).await?;
    let id = receipt["job_id"].as_str().unwrap();
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    writer.close().await?;
    let reader = Client::connect(&daemon.url).await?;
    let in_flight = tokio::spawn(async move {
        let mut request = query();
        request["query"] = json!("pause query");
        reader.call("memory_query", request).await
    });
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    let address = daemon
        .url
        .strip_prefix("http://")
        .unwrap()
        .strip_suffix("/mcp")
        .unwrap()
        .to_owned();
    drop(daemon);
    // Synchronize on actual listener shutdown before completing either
    // paused model call. An owner drop must not force-cancel these tasks.
    timeout(Duration::from_secs(2), async {
        loop {
            match tokio::net::TcpStream::connect(&address).await {
                Ok(_) => tokio::task::yield_now().await,
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionRefused => return Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::ConnectionReset => continue,
                Err(e) => return Err(e),
            }
        }
    })
    .await??;
    models.resume.notify_waiters();
    let query_result = timeout(Duration::from_secs(3), in_flight).await??;
    observer
        .batch_execute("SET lock_timeout='3s'; SELECT pg_advisory_xact_lock(78643402)")
        .await?;
    let row = observer
        .query_one(
            "SELECT status, attempt_count FROM shakespeare_demo.jobs WHERE job_id::text=$1",
            &[&id],
        )
        .await?;
    assert_eq!(row.get::<_, String>(0), "succeeded");
    assert_eq!(row.get::<_, i32>(1), 1);
    assert_eq!(query_result?["degraded"], false);
    db.stop()
}

// A replacement can see the previous backend in pg_stat_activity after
// unlock. Observe the receipts before startup recovery gets a chance to run.
#[tokio::test]
async fn standalone_close_settles_pending_jobs_before_restart() -> Result<()> {
    use tachikoma_core::{Attempt, Start};
    let db = Cluster::start()?;
    let store = PgStore::connect(&db.database()).await?;
    let observer = connect(&db.database()).await?;
    let request = serde_json::from_value(direct("accepted"))?;
    let queued = store.enqueue(&request).await?.job_id;
    let running = store.enqueue(&request).await?.job_id;
    assert_eq!(store.begin(Attempt::first(running)).await?, Start::Started);
    let retry = store.enqueue_summary(&snapshot().source()?).await?;
    let attempt = Attempt::first(retry);
    assert_eq!(store.begin(attempt).await?, Start::Started);
    store
        .retry(attempt, "later", Duration::from_secs(60))
        .await?;
    let terminal = store.enqueue(&request).await?.job_id;
    store.fail(Attempt::first(terminal), "original").await?;

    timeout(Duration::from_secs(3), store.close()).await??;
    let receipts = async || -> Result<Vec<String>> {
        let rows = observer
            .query(
                "SELECT job_id, status, error, retry_at IS NULL, xmin::text
             FROM shakespeare_demo.jobs ORDER BY job_id",
                &[],
            )
            .await?;
        assert_eq!(rows.len(), 4);
        for row in &rows {
            let id = row.get(0);
            let reason = if terminal == id {
                "original"
            } else {
                assert!([queued, running, retry].contains(&id));
                "daemon shutdown"
            };
            assert_eq!(row.get::<_, &str>(1), "failed");
            assert_eq!(row.get::<_, &str>(2), reason);
            assert!(row.get::<_, bool>(3));
        }
        Ok(rows.iter().map(|row| row.get(4)).collect())
    };
    let versions = receipts().await?;
    let next = PgStore::connect(&db.database()).await?;
    assert_eq!(receipts().await?, versions);
    next.close().await?;
    db.stop()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn closing_one_store_releases_only_its_own_advisory_lock() -> Result<()> {
    let db = indexed()?;
    let probe = connect(&db.database()).await?;
    let exclusive_available = async || -> Result<bool> {
        Ok(probe
            .query_one("SELECT pg_try_advisory_xact_lock(78643402)", &[])
            .await?
            .get(0))
    };
    let private = PgStore::connect(&db.database()).await?;
    assert!(!exclusive_available().await?);
    private.close().await?;
    assert!(exclusive_available().await?);
    let first = PgStore::production(&db.database(), "fixture").await?;
    let second = PgStore::production(&db.database(), "fixture").await?;
    let request = serde_json::from_value(direct("live"))?;
    let live = second.enqueue(&request).await?;
    let old = first.enqueue(&request).await?;
    first.close().await?;
    assert!(!exclusive_available().await?);
    assert_eq!(second.status(old.job_id).await?.status, "failed");
    assert_eq!(second.status(live.job_id).await?.status, "queued");
    second.close().await?;
    assert!(exclusive_available().await?);
    db.stop()
}

/// Exercise the transport policy with the same MCP request on both embedded
/// ephemeral URLs and the resident service's custom route.
async fn check_origins(url: &str) -> Result<()> {
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(5))
        .build()?;
    let mut parsed = reqwest::Url::parse(url)?;
    let origin = parsed.origin().ascii_serialization();
    parsed.set_port(Some(1)).unwrap();
    let other_port = parsed.origin().ascii_serialization();
    for (header, status) in [
        (None, 200),
        (Some(origin.as_str()), 200),
        (Some(other_port.as_str()), 403),
        (Some("https://example.invalid"), 403),
        (Some("invalid origin"), 403),
    ] {
        let mut request = client
            .post(url)
            .header("Accept", "application/json, text/event-stream")
            .json(
                &json!({"jsonrpc":"2.0","id":1,"method":"initialize","params":{
                    "protocolVersion":"2025-11-25","capabilities":{},
                    "clientInfo":{"name":"local","version":"1"}
                }}),
            );
        if let Some(value) = header {
            request = request.header("Origin", value);
        }
        let response = request.send().await?;
        assert_eq!(response.status(), status, "{header:?} at {url}");
        if status == 200 {
            let body = response.json::<Value>().await?;
            assert!(body["result"]["serverInfo"].is_object(), "{body}");
        }
    }
    Ok(())
}

#[tokio::test]
async fn origin_policy_uses_the_assigned_loopback_port() -> Result<()> {
    let db = Cluster::start()?;
    let daemon = Daemon::start(&db.database()).await?;
    check_origins(&daemon.url).await?;
    daemon.stop().await?;
    db.stop()
}

/// A supervisor must be able to reuse the same endpoint after the database
/// drops its owner while the model is still processing a live revision.
#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn resident_owner_loss_releases_endpoint_and_recovers_job() -> Result<()> {
    let db = indexed()?;
    let database = db.database();
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let start = async |endpoint| {
        Daemon::production_on(
            endpoint,
            &database,
            models.clone(),
            Arc::new(LocalMedia::open(root.path(), Default::default())?),
            Default::default(),
            manual(),
        )
        .await
    };
    let reserve = |addr| {
        tachikoma_mcp::Endpoint::new(addr, "/agent/mcp".into())
            .unwrap()
            .bind()
    };
    let mut retries = 3;
    let (addr, endpoint) = loop {
        let candidate = std::net::TcpListener::bind("[::1]:0")
            .or_else(|_| std::net::TcpListener::bind("127.0.0.1:0"))?
            .local_addr()?;
        match reserve(candidate) {
            Ok(endpoint) => break (candidate, endpoint),
            Err(e) if retries > 0 && e.0.kind() == std::io::ErrorKind::AddrInUse => retries -= 1,
            Err(e) => return Err(e.into()),
        }
    };
    let daemon = start(endpoint).await?;
    let url = format!("http://{addr}/agent/mcp");
    assert_eq!(daemon.url, url);
    check_origins(&url).await?;
    let client = Client::connect(&url).await?;
    client.call("blackboard_put", put("pause metric")).await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    timeout(Duration::from_secs(2), models.started.notified()).await?;
    wait(&client, &receipt, "running").await?;
    db.sql("SELECT pg_terminate_backend(owner_pid, 3000) FROM shakespeare_demo.jobs")?;
    let error = timeout(
        Duration::from_secs(8),
        daemon.run_until(std::future::pending()),
    )
    .await?
    .unwrap_err();
    assert!(error.to_string().contains("PostgreSQL session lost"));
    assert!(std::net::TcpStream::connect(addr).is_err());
    let daemon = start(reserve(addr)?).await?;
    let reader = Client::connect(&url).await?;
    assert_eq!(reader.sync("s", 0).await?["entries"], json!([]));
    assert_eq!(
        wait(&reader, &receipt, "failed").await?["error"],
        "daemon restarted during ingestion"
    );
    reader.close().await?;
    daemon.stop().await?;
    db.stop()
}
