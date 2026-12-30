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
    let mut invalid = vec![expired.clone(), title, heading];
    for spans in [
        json!([{"end":999,"metadata":{}}]),
        json!([{"end":1,"metadata":{}}]),
        json!([{"end":3,"metadata":{}}]),
        json!([{"end":7,"metadata":{}}]),
        json!([{"end":3,"metadata":{}},{"end":4,"metadata":{}}]),
        json!([{"end":4,"metadata":{}},{"end":8,"metadata":{}}]),
        json!([{"end":8,"metadata":{},"heading_path":" "}]),
        json!([{"end":8,"metadata":{},"heading_path":"x".repeat(4097)}]),
        json!([{"end":8,"metadata":{},"overlap_prefix_len":1}]),
        json!([{"end":3,"metadata":{}},{"end":8,"metadata":{},"overlap_prefix_len":1}]),
        json!([{"end":3,"metadata":{}},{"end":8,"metadata":{},"overlap_prefix_len":2}]),
    ] {
        let mut req = save(vec![image()]);
        req["content"] = json!("月\n星a");
        req["spans"] = spans;
        invalid.push(req);
    }
    for request in invalid {
        assert_eq!(
            client.rejection("memory_save", request).await?["code"],
            "INVALID_INPUT"
        );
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
        assert_eq!(
            client.rejection("memory_save", impossible).await?["code"],
            "INVALID_INPUT"
        );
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
