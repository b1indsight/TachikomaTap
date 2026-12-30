//! Validate limits and admission before and during ingestion and inference.
use super::*;

#[tokio::test]
async fn reject_before_admission_and_discard_query_bytes() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let models = Arc::new(Runtime::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        media.clone(),
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let long = import(&media, "audio/wav", wav(480001)).await;
    let full = import(&media, "audio/wav", wav(480000)).await;
    let mut clip = b"YUV4MPEG2 W8 H8 F1:1 Ip C420jpeg\n".to_vec();
    for _ in 0..33 {
        clip.extend(b"FRAME\n");
        clip.resize(clip.len() + 96, 128);
    }
    let slow = import(&media, "video/x-yuv4mpeg", clip).await;
    let mut large = b"YUV4MPEG2 W2400 H2400 F25:1 Ip C420jpeg\nFRAME\n".to_vec();
    large.resize(large.len() + 2400 * 2400 * 3 / 2, 128);
    let large = import(&media, "video/x-yuv4mpeg", large).await;
    let files = || std::fs::read_dir(root.path()).unwrap().count();
    let before = files();
    for (bad, code, limit) in [
        (vec![image(); 5], "MEDIA_PAYLOAD_TOO_LARGE", "attachments"),
        (
            vec![image(), long],
            "MEDIA_PAYLOAD_TOO_LARGE",
            "model_audio_seconds",
        ),
        (vec![large], "MEDIA_PAYLOAD_TOO_LARGE", "model_bytes"),
        (
            vec![slow],
            "MEDIA_PAYLOAD_TOO_LARGE",
            "sampled_video_frames",
        ),
        (
            vec![image(), json!({"mime_type":"image/gif","base64":"AAAA"})],
            "UNSUPPORTED_MEDIA_FORMAT",
            "",
        ),
        (
            vec![json!({"mime_type":"image/png","base64":"AAAA"})],
            "UNSUPPORTED_MEDIA_FORMAT",
            "",
        ),
    ] {
        let mut q = search();
        q["query_modality"] = json!("mixed");
        q["query_attachments"] = json!(bad);
        q["enable_query_captioning"] = json!(true);
        for (tool, args) in [("memory_save", save(bad)), ("memory_query", q)] {
            let err = client.rejection(tool, args).await?;
            assert_eq!(err["code"], code);
            if !limit.is_empty() {
                assert_eq!(err["limit"], limit);
            }
        }
    }
    let mut q = native("audio", &full);
    q["query_attachments"] = json!([full, full, full]);
    assert_eq!(
        client.rejection("memory_query", q).await?["limit"],
        "batch_audio_seconds"
    );
    assert_eq!(
        client
            .rejection("memory_query", native("video", &image()))
            .await?["code"],
        "INVALID_QUERY_ROUTING"
    );
    assert_eq!(models.calls.load(SeqCst), 0);
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.jobs) THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;
    client
        .call("memory_query", native("image", &image()))
        .await?;
    assert_eq!(files(), before);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn png_and_invalid_save_fields_never_reach_the_worker() -> Result<()> {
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
    let old = client.save_document(save(vec![])).await?;
    let before = models.calls.load(SeqCst);
    let fixtures = png_fixtures();
    for (key, code) in [
        ("unsupported", "UNSUPPORTED_MEDIA_FORMAT"),
        ("large", "MEDIA_PAYLOAD_TOO_LARGE"),
    ] {
        for (name, encoded) in fixtures[key].as_object().unwrap() {
            let item = json!({"mime_type":"image/png","base64":encoded});
            for (tool, request) in [
                ("memory_save", save(vec![image(), item.clone()])),
                ("memory_query", native("image", &item)),
            ] {
                assert_eq!(
                    client.rejection(tool, request).await?["code"],
                    code,
                    "{name}"
                );
            }
        }
    }
    for key in [
        "namespace",
        "source_id",
        "agent_id",
        "title",
        "content",
        "tags",
        "spans",
        "metadata",
    ] {
        let mut req = save(vec![image()]);
        req[key] = match key {
            "tags" => json!(["a\0b"]),
            "spans" => {
                json!([{"end":req["content"].as_str().unwrap().len(),"heading_path":"a\0b","metadata":{}}])
            }
            "metadata" => json!({"nested":[{"x\0y":0}]}),
            _ => json!("a\0b"),
        };
        assert_eq!(
            client.rejection("memory_save", req).await?["code"],
            "INVALID_INPUT",
            "{key}"
        );
    }
    // These errors are knowable without captions. Publishing first would
    // leak an unlinked file even if the old revision survives.
    let mut expired = save(vec![image()]);
    expired["valid_until"] = json!("2000-01-01T00:00:00Z");
    let mut title = save(vec![image()]);
    title["title"] = json!("x".repeat(1025));
    let mut heading = save(vec![image()]);
    heading["content"] = json!(format!("# {}", "x".repeat(1025)));
    let mut invalid = vec![
        (expired.clone(), "Invalid validity interval"),
        (title, "Title exceeds 1024-byte budget"),
        (heading, "Markdown heading exceeds 1024-byte budget"),
    ];
    for (spans, reason) in [
        (
            json!([{"end":999,"metadata":{}}]),
            "Invalid speech boundary",
        ),
        (json!([{"end":1,"metadata":{}}]), "Invalid speech boundary"),
        (json!([{"end":3,"metadata":{}}]), "Unindexed trailing text"),
        (
            json!([{"end":7,"metadata":{}}]),
            "Expected newline between passages",
        ),
        (
            json!([{"end":3,"metadata":{}},{"end":4,"metadata":{}}]),
            "Empty passage",
        ),
        (
            json!([{"end":4,"metadata":{}},{"end":8,"metadata":{}}]),
            "Expected newline between passages",
        ),
        (
            json!([{"end":8,"metadata":{},"heading_path":" "}]),
            "Empty heading path",
        ),
        (
            json!([{"end":8,"metadata":{},"heading_path":"x".repeat(4097)}]),
            "Heading path exceeds 4096-byte budget",
        ),
        (
            json!([{"end":8,"metadata":{},"overlap_prefix_len":1}]),
            "Overlap must match the previous passage",
        ),
        (
            json!([{"end":3,"metadata":{}},{"end":8,"metadata":{},"overlap_prefix_len":1}]),
            "Overlap must match the previous passage",
        ),
        (
            json!([{"end":3,"metadata":{}},{"end":8,"metadata":{},"overlap_prefix_len":2}]),
            "Overlap must leave new text",
        ),
    ] {
        let mut req = save(vec![image()]);
        req["content"] = json!("月\n星a");
        req["spans"] = spans;
        invalid.push((req, reason));
    }
    for (request, reason) in invalid {
        let error = client.rejection("memory_save", request).await?;
        assert_eq!(error["code"], "INVALID_INPUT");
        assert_eq!(error["message"], reason);
    }
    assert_eq!(models.calls.load(SeqCst), before);
    assert_eq!(std::fs::read_dir(root.path())?.count(), 0);
    db.sql("DO $$ BEGIN IF (SELECT count(*) FROM shakespeare_demo.jobs)<>1 THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;
    assert_eq!(
        client
            .call("memory_job_status", json!({"job_id":old["job_id"]}))
            .await?,
        old
    );
    db.sql(&format!("DO $$ BEGIN IF (SELECT revision FROM shakespeare_demo.documents)<>'{}'::uuid THEN RAISE EXCEPTION 'replaced old revision'; END IF; END $$",old["job_id"].as_str().unwrap()))?;
    expired["valid_from"] = json!("1999-01-01T00:00:00Z");
    client.save_document(expired).await?;
    for encoded in fixtures["valid"].as_object().unwrap().values() {
        client
            .save_document(save(vec![
                json!({"mime_type":"image/png","base64":encoded}),
            ]))
            .await?;
    }
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn combined_document_budget() -> Result<()> {
    use tachikoma_mcp::Chunking;
    for (explicit, n, len) in [(false, 71, 2_024_074usize), (true, 90, 2_021_599)] {
        let db = Cluster::start()?;
        let root = tempfile::tempdir()?;
        let models = Arc::new(Runtime::default());
        let child = len.div_ceil(n);
        let daemon = Daemon::with_runtime(
            &db.database(),
            models.clone(),
            Arc::new(LocalMedia::open(root.path(), Default::default())?),
            Chunking::new(len, child, 0)?,
            manual(),
        )
        .await?;
        let client = Client::connect(&daemon.url).await?;
        // Each child has a six-byte title and parent title. Two 15-byte captions
        // bring the total exactly to 64 MiB. Neither alone exhausts the budget.
        let separators = if explicit { n - 1 } else { 0 };
        assert_eq!(
            len + separators + (n + 2) * (4096 + 6 + 32 * 6) + 32 * (len + 30),
            64 << 20
        );
        let document = |extra: bool| {
            let mut req = save(vec![image(), image()]);
            let mut body = String::new();
            let mut spans = vec![];
            for i in 0..n {
                if explicit && i > 0 {
                    body.push('\n');
                }
                body.push_str(&"a".repeat(child.min(len - child * i)));
                spans.push(json!({"end":body.len(),"metadata":{}}));
            }
            if extra {
                if explicit {
                    // One more body byte and one fewer heading byte cancel
                    // in token accounting, leaving one extra source byte.
                    body.push('x');
                    spans[n - 1]["end"] = json!(body.len());
                    spans[0]["heading_path"] = json!("Desig");
                } else {
                    // A blank parent counts only toward source bytes.
                    body.push(' ');
                }
            }
            if explicit {
                req["spans"] = json!(spans);
            }
            req["content"] = json!(body);
            req
        };
        // The fixed charge for a third attachment cannot fit even with
        // the shortest possible captions, so no job should be created.
        let mut impossible = document(false);
        impossible["attachments"] = json!([image(), image(), image()]);
        let rejected = client.rejection("memory_save", impossible).await?;
        assert_eq!(rejected["code"], "INVALID_INPUT");
        assert_eq!(rejected["message"], "Passage allocation budget exceeded");
        assert_eq!(models.calls.load(SeqCst), 0);
        assert_eq!(root.path().read_dir()?.count(), 0);
        let job = client.save_document(document(false)).await?;
        assert_eq!(job["embedding_count"], n + 2);
        assert_eq!(models.native_documents.load(SeqCst), 2);
        let error = client.save_document(document(true)).await.unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Passage allocation budget exceeded"),
            "{error}"
        );
        // The last caption is charged before its embedding is requested.
        assert_eq!(models.native_documents.load(SeqCst), 3);
        db.sql(&format!("DO $$ BEGIN IF (SELECT revision FROM shakespeare_demo.documents)<>'{}'::uuid THEN RAISE EXCEPTION 'replaced old revision'; END IF; END $$",job["job_id"].as_str().unwrap()))?;
        client.close().await?;
        daemon.stop().await?;
        db.stop()?;
    }
    Ok(())
}

// Keep the second media worker busy while an MCP query waits for its
// caption. A second client must not acquire the first query's permit.
#[tokio::test]
async fn caption_holds_query_admission() -> Result<()> {
    use tachikoma_core::media::MediaStore;
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let models = Arc::new(Runtime::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        media.clone(),
        Default::default(),
        manual(),
    )
    .await?;
    let first = Client::connect(&daemon.url).await?;
    let second = Client::connect(&daemon.url).await?;
    let held = media
        .validate("team", vec![serde_json::from_value(image())?])
        .await
        .unwrap();
    let mut query = native("image", &image());
    query["enable_query_captioning"] = json!(true);
    models.pause.store(true, SeqCst);
    models.caption_failure.store(true, SeqCst);
    let check = async {
        models.started.notified().await;
        let result = second
            .rejection("memory_query", native("image", &image()))
            .await?;
        assert_eq!(result["code"], "MEDIA_BUSY");
        assert_eq!(models.calls.load(SeqCst), 1);
        models.resume.notify_one();
        Ok::<_, anyhow::Error>(())
    };
    let (hits, ()) = tokio::time::timeout(std::time::Duration::from_secs(4), async {
        tokio::try_join!(first.call("memory_query", query), check)
    })
    .await??;
    assert_eq!(hits["degradation_reason"], "query_caption_unavailable");
    second
        .call("memory_query", native("image", &image()))
        .await?;
    drop(held);
    first.close().await?;
    second.close().await?;
    daemon.stop().await?;
    db.stop()
}

// Live notes can retain a large comment without allowing it into inference.
#[tokio::test]
async fn passive_png_round_trip_and_model_rejection() -> Result<()> {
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
    let fixtures = png_fixtures();
    let png = |encoded: &Value| json!({"mime_type":"image/png","base64":encoded});
    let put = |version, item: &Value| {
        json!({"namespace":"team","session_id":"s","topic":"db","key":"diagram",
        "agent_id":"a","content":"Layout","ttl_seconds":1800,"expected_version":version,"attachments":[item]})
    };
    for bad in fixtures["unsupported"].as_object().unwrap().values() {
        assert_eq!(
            client
                .rejection("blackboard_put", put(0, &png(bad)))
                .await?["code"],
            "UNSUPPORTED_MEDIA_FORMAT"
        );
    }
    let item = png(&fixtures["large"]["one_over"]);
    client.call("blackboard_put", put(0, &item)).await?;
    let poll = json!({"namespace":"team","session_id":"s","since_cursor":0});
    let first = client.call("blackboard_sync", poll.clone()).await?;
    let attachment = &first["entries"][0]["attachments"][0];
    let reference = json!({"mime_type":"image/png","uri":attachment["uri"]});
    client.call("blackboard_put", put(1, &reference)).await?;
    for input in [item, reference] {
        for (name, request) in [
            ("memory_save", save(vec![input.clone()])),
            ("memory_query", native("image", &input)),
        ] {
            let error = client.rejection(name, request).await?;
            assert_eq!(error["code"], "MEDIA_PAYLOAD_TOO_LARGE");
            assert_eq!(error["limit"], "png_metadata");
        }
    }
    let page = client.call("blackboard_sync", poll).await?;
    assert_eq!(page["entries"][0]["attachments"][0], *attachment);
    assert_eq!(models.calls.load(SeqCst), 0);
    assert_eq!(root.path().read_dir()?.count(), 1);
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.jobs) THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn typed_intervals_and_model_text_boundaries() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Runtime::default());
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        Arc::new(LocalMedia::open(root.path(), Default::default())?),
        tachikoma_mcp::Chunking::new(50000, 40000, 0)?,
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    let interval = |start: &str, end: &str| {
        let mut request = save(vec![image()]);
        request["valid_from"] = json!(start);
        request["valid_until"] = json!(end);
        request
    };
    // postgres-types truncates signed microseconds relative to 2000.
    let before = "1999-12-31T23:59:59.999999900Z";
    let after = "2000-01-01T00:00:00.000000100Z";
    for request in [
        interval(before, after),
        interval(after, "2000-01-01T00:00:00.000000999Z"),
    ] {
        assert_eq!(
            client.rejection("memory_save", request).await?["code"],
            "INVALID_INPUT"
        );
    }
    let text = |explicit: bool, extra: bool| {
        let mut request = save(vec![image()]);
        let body = format!("{}{}", "月".repeat(10922), if extra { "xy" } else { "x" });
        request["title"] = json!("A");
        if explicit {
            request["title"] = json!("Longer");
            request["spans"] = json!([{"end":body.len(),"heading_path":"B","metadata":{}}]);
        }
        request["content"] = json!(body);
        request
    };
    for explicit in [true, false] {
        let error = client
            .rejection("memory_save", text(explicit, true))
            .await?;
        assert_eq!(error["code"], "INVALID_INPUT");
        assert!(
            error["message"]
                .as_str()
                .unwrap()
                .contains("model text byte limit"),
            "{error}"
        );
    }
    assert_eq!(models.calls.load(SeqCst), 0);
    assert_eq!(root.path().read_dir()?.count(), 0);
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.jobs) THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;
    client
        .save_document(interval("1999-12-31T23:59:59.999999000Z", before))
        .await?;
    for explicit in [true, false] {
        client.save_document(text(explicit, false)).await?;
    }
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn recording_clock_before_publication_and_at_replacement() -> Result<()> {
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
    // Change name resolution only in this daemon's private test session.
    // A seed reservation installs the clock for subsequent statements.
    db.sql("CREATE FUNCTION shakespeare_demo.set_path() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN PERFORM set_config('search_path','shakespeare_demo,pg_catalog',false); RETURN NEW; END $$;
            CREATE TRIGGER install_clock AFTER INSERT ON shakespeare_demo.jobs
                FOR EACH ROW EXECUTE FUNCTION shakespeare_demo.set_path()")?;
    let old = client.save_document(save(vec![])).await?;
    let before = models.calls.load(SeqCst);
    let clock = |time: &str| {
        db.sql(&format!("CREATE OR REPLACE FUNCTION shakespeare_demo.now() RETURNS timestamptz LANGUAGE SQL AS $$ SELECT '{time}T00:00:00Z'::timestamptz $$"))
    };
    clock("2200-01-01")?;
    let mut request = save(vec![image()]);
    request["valid_until"] = json!("2100-01-01T00:00:00Z");
    assert_eq!(
        client.rejection("memory_save", request.clone()).await?["code"],
        "INVALID_INPUT"
    );
    db.sql("CREATE OR REPLACE FUNCTION shakespeare_demo.now() RETURNS timestamptz LANGUAGE plpgsql AS $$ BEGIN RAISE EXCEPTION 'clock unavailable'; END $$")?;
    assert_eq!(
        client.rejection("memory_save", request.clone()).await?["code"],
        "STORAGE_ERROR"
    );
    // Repeated title charges can exhaust the layout budget. Neither that
    // nor a broken database clock should mask the attachment count limit.
    for count in [1800, 5] {
        let mut oversized = request.clone();
        oversized["title"] = json!("x".repeat(1024));
        oversized["attachments"] = json!(vec![image(); count]);
        assert_eq!(
            client.rejection("memory_save", oversized).await?,
            json!({"code":"MEDIA_PAYLOAD_TOO_LARGE","limit":"attachments","max":4})
        );
    }
    assert_eq!(root.path().read_dir()?.count(), 0);
    assert_eq!(models.calls.load(SeqCst), before);
    db.sql("DO $$ BEGIN IF (SELECT count(*) FROM shakespeare_demo.jobs)<>1 THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;

    clock("1990-01-01")?;
    request["valid_until"] = json!("2000-01-01T00:00:00Z");
    models.pause.store(true, SeqCst);
    let receipt = client.call("memory_save", request).await?;
    tokio::time::timeout(std::time::Duration::from_secs(5), models.started.notified()).await?;
    clock("2000-01-01")?;
    models.resume.notify_one();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            let job = client
                .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
                .await?;
            if job["status"] == "failed" {
                break;
            }
            assert_eq!(job["status"], "running");
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    db.sql(&format!("DO $$ BEGIN IF (SELECT revision FROM shakespeare_demo.documents) IS DISTINCT FROM '{}'::uuid THEN RAISE EXCEPTION 'replaced old revision'; END IF; END $$",old["job_id"].as_str().unwrap()))?;
    assert_eq!(root.path().read_dir()?.count(), 1);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

// A blocked caption pins the writer while sixteen waiting saves fill its
// queue. A bad layout must never enter a blocking worker in this state.
#[tokio::test]
async fn writer_saturation_precedes_layout() -> Result<()> {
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
    models.pause.store(true, SeqCst);
    client.call("memory_save", save(vec![image()])).await?;
    tokio::time::timeout(std::time::Duration::from_secs(5), models.started.notified()).await?;
    let mut other = save(vec![image()]);
    other["namespace"] = json!("other");
    let mut invalid = other.clone();
    invalid["spans"] = json!([{"end":999,"metadata":{}}]);
    // A failed preflight must leave all sixteen slots available.
    assert_eq!(
        client.rejection("memory_save", invalid.clone()).await?["code"],
        "INVALID_INPUT"
    );
    for _ in 0..16 {
        client.call("memory_save", save(vec![])).await?;
    }
    for request in [invalid, other, save(vec![image(); 5])] {
        assert_eq!(
            client.rejection("memory_save", request).await?["code"],
            "JOB_QUEUE_SATURATED"
        );
    }
    assert_eq!(root.path().read_dir()?.count(), 1);
    models.resume.notify_one();
    client.close().await?;
    daemon.stop().await?;
    db.sql(
        "DO $$ BEGIN IF (SELECT count(*) FROM shakespeare_demo.jobs) <> 17 OR
        EXISTS (SELECT FROM shakespeare_demo.jobs WHERE attempt_count <> 1 OR status <> 'succeeded')
        THEN RAISE EXCEPTION 'expected one write per admission'; END IF; END $$",
    )?;
    assert_eq!(models.native_documents.load(SeqCst), 1);
    db.stop()
}
