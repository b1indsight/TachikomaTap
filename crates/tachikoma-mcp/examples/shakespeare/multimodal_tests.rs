//! Direct ingestion and query acceptance through independent HTTP clients.
mod admission;
mod blocked_save;
mod query;

use super::{Client, Cluster, Daemon, consolidation_tests::manual};
use anyhow::Result;
use serde_json::{Value, json};
use std::sync::Arc;
use tachikoma_mcp::LocalMedia;

fn png_fixtures() -> Value {
    serde_json::from_str(include_str!("../../../../fixtures/png-metadata.json")).unwrap()
}

fn image() -> Value {
    // Solid red 8x8 PNG from the local runtime smoke test.
    json!({"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC"})
}

fn save(attachments: Vec<Value>) -> Value {
    json!({"namespace":"team","agent_id":"planner","title":"Design","source_id":"design",
        "content":"# Notes\nReview the figure.","attachments":attachments,"tags":["design"],
        "metadata":{"project":"alpha"}})
}

fn search() -> Value {
    json!({"namespace":"team","scope":"long_term","mode":"hybrid","top_k":8,"rerank":true,
        "filters":{"source_id":"design","tags":["design"],"metadata":{"project":"alpha"}}})
}

fn indexed() -> Result<Cluster> {
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    Ok(db)
}

#[cfg(feature = "models")]
#[tokio::test]
#[ignore = "requires local model packages and PostgreSQL extensions"]
async fn local_packages_multimodal() -> Result<()> {
    use tachikoma_models::{FullConfig, FullModels, Precision};
    let models = FullModels::load(FullConfig {
        embed: std::env::var_os("TACHIKOMA_EMBED").unwrap().into(),
        rerank: std::env::var_os("TACHIKOMA_RERANK").unwrap().into(),
        instruct: std::env::var_os("TACHIKOMA_INSTRUCT").unwrap().into(),
        model_id: "embeddinggemma2-f9972ac2-omni-768".into(),
        precision: Precision::Bf16,
        memory_bytes: 22 << 30,
        workspace_bytes: 4 << 30,
        queue_capacity: 4,
        image_tokens: 280,
        max_new_tokens: 256,
        rerank_tokens: 8192,
    })
    .await?;
    let db = indexed()?;
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let daemon = Daemon::production_with_runtime(
        &db.database(),
        Arc::new(models),
        media.clone(),
        Default::default(),
        manual(),
    )
    .await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    let job = writer.save_document(save(vec![image()])).await?;
    assert_eq!(job["embedding_count"], 2);
    let mut q = search();
    q["query"] = json!("red square");
    let hits = reader.call("memory_query", q).await?;
    eprintln!("{}", hits["formatted_context"]);
    assert_eq!(hits["degraded"], false);
    assert_eq!(hits["media_attachments"][0]["modality"], "image");
    assert!(hits["trace"]["design:2"]["rerank_score"].is_number());
    let mut q = search();
    q["query_modality"] = json!("image");
    q["query_attachments"] = json!([image()]);
    let result = reader.call("memory_query", q).await?;
    assert_eq!(result["degraded"], false);
    assert!(
        result["trace"]["design:2"]["vector_score"]
            .as_f64()
            .unwrap()
            > 0.99
    );
    assert!(result["trace"]["design:2"]["rerank_score"].is_null());
    // A red square moves across a white background. Write planar
    // limited-range BT.601 samples with one chroma pair per 2x2 pixels.
    let mut clip = b"YUV4MPEG2 W160 H96 F1:1 Ip C420jpeg\n".to_vec();
    for x in [8, 40, 72, 104] {
        clip.extend(b"FRAME\n");
        for (scale, red, white) in [(1, 81, 235), (2, 90, 128), (2, 240, 128)] {
            for row in 0..96 / scale {
                for col in 0..160 / scale {
                    let square =
                        (24..72).contains(&(row * scale)) && (x..x + 48).contains(&(col * scale));
                    clip.push(if square { red } else { white });
                }
            }
        }
    }
    // Silence can produce an empty description. Use four 1 kHz test
    // pulses separated by a quarter second of silence.
    let mut recording = wav(32_000);
    for (i, sample) in recording[44..].chunks_exact_mut(2).enumerate() {
        if i % 8000 < 4000 {
            let phase = std::f32::consts::TAU * (i % 16) as f32 / 16.;
            sample.copy_from_slice(&((phase.sin() * 12000.) as i16).to_le_bytes());
        }
    }
    for (kind, item) in [
        ("audio", import(&media, "audio/wav", recording).await),
        ("video", import(&media, "video/x-yuv4mpeg", clip).await),
    ] {
        let hits = reader.call("memory_query", native(kind, &item)).await?;
        assert_eq!(hits["degraded"], false);
        assert_eq!(
            hits["rerank_skipped_reason"],
            "non_text_query_without_text_surrogate"
        );
        assert!(hits["trace"]["design:2"]["vector_score"].is_number());

        let mut document = save(vec![item.clone()]);
        document["source_id"] = json!(kind);
        eprintln!("Saving {kind} through the installed runtime");
        let receipt = writer.save_document(document).await?;
        let id = format!("{kind}:2");
        assert_eq!(receipt["passage_ids"], json!([format!("{kind}:1"), id]));
        assert_eq!(receipt["embedding_count"], 2);
        let mut q = native(kind, &item);
        q["filters"]["source_id"] = json!(kind);
        let stored = reader.call("memory_query", q).await?;
        assert_eq!(stored["degraded"], false);
        assert!(stored["trace"][&id]["vector_score"].as_f64().unwrap() > 0.99);
        let block = stored["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|block| block["passage_id"] == id)
            .unwrap();
        assert_eq!(block["modality"], kind);
        let caption = block["media_caption"].as_str().unwrap();
        eprintln!("{kind} caption: {caption}");
        assert!(!caption.trim().is_empty());
        assert_eq!(block["content"], caption);
        let attachments = stored["media_attachments"].as_array().unwrap();
        assert_eq!(attachments.len(), 1);
        let reference = &attachments[0];
        assert_eq!(reference["passage_id"], id);
        assert_eq!(reference["doc_id"], receipt["document_id"]);
        assert_eq!(reference["asset_id"], block["asset_id"]);
        assert_eq!(reference["mime_type"], item["mime_type"]);
        assert_eq!(reference["uri"], item["uri"]);
    }
    reader.close().await?;
    writer.close().await?;
    daemon.stop().await?;
    db.stop()
}

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use tachikoma_core::models::*;

#[derive(Default)]
struct NativePause {
    started: tokio::sync::Notify,
    release: tokio::sync::Notify,
    exited: tokio::sync::Notify,
}

#[derive(Default)]
struct Runtime {
    native_pause: Option<Arc<NativePause>>,
    tracker: BlockingCalls,
    calls: AtomicUsize,
    native_documents: AtomicUsize,
    native_queries: AtomicUsize,
    mixed_queries: AtomicUsize,
    rankings: AtomicUsize,
    query_captions: AtomicUsize,
    caption_failure: AtomicBool,
    embedding_failure: AtomicBool,
    pause: AtomicBool,
    started: tokio::sync::Notify,
    resume: tokio::sync::Notify,
}

fn vector(native: bool) -> Vec<f32> {
    let mut v = vec![0.; 768];
    v[usize::from(native)] = 1.;
    v
}

#[async_trait::async_trait]
impl ModelRuntime for Runtime {
    fn tracked(&self, calls: BlockingCalls) -> Option<Arc<dyn ModelRuntime>> {
        Some(Arc::new(Self {
            native_pause: Some(self.native_pause.clone()?),
            tracker: calls,
            ..Default::default()
        }))
    }
    fn model_id(&self) -> &str {
        "media-fixture"
    }
    async fn embed_documents(
        &self,
        inputs: Vec<ModalityInput>,
        source: DocumentSource,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        self.calls.fetch_add(1, SeqCst);
        assert!(matches!(source, DocumentSource::DirectSave));
        Ok(inputs
            .into_iter()
            .map(|input| {
                let [part] = &input.parts[..] else {
                    panic!("expected a single unprefixed part")
                };
                let native = !matches!(part, ModalityPart::Text(_));
                assert_eq!(input.title.is_none(), native);
                if native {
                    self.native_documents.fetch_add(1, SeqCst);
                }
                vector(native)
            })
            .collect())
    }
    async fn embed_query(&self, input: ModalityInput) -> Result<Vec<f32>, ModelError> {
        self.calls.fetch_add(1, SeqCst);
        assert!(input.title.is_none());
        if !matches!(&input.parts[..], [ModalityPart::Text(_)]) {
            assert!(
                !input.parts.is_empty()
                    && input
                        .parts
                        .iter()
                        .all(|p| !matches!(p, ModalityPart::Text(_)))
            );
            self.native_queries.fetch_add(1, SeqCst);
            // Model dispatch can outlive the request awaiting its result.
            if let Some(pause) = self.native_pause.clone() {
                let guard = self.tracker.track();
                tokio::spawn(async move {
                    pause.started.notify_one();
                    pause.release.notified().await;
                    drop(guard);
                    pause.exited.notify_one();
                })
                .await
                .unwrap();
            }
            if matches!(
                input.parts.as_slice(),
                [
                    ModalityPart::Image { .. },
                    ModalityPart::Audio { .. },
                    ModalityPart::VideoFrames { .. }
                ]
            ) {
                self.mixed_queries.fetch_add(1, SeqCst);
            }
            if self.pause.swap(false, SeqCst) {
                self.started.notify_one();
                self.resume.notified().await;
            }
        }
        if self.embedding_failure.load(SeqCst) {
            return Err(ModelError::Busy);
        }
        Ok(vector(true))
    }
    async fn describe_media(
        &self,
        part: ModalityPart,
        _: Option<String>,
        purpose: CaptionPurpose,
    ) -> Result<MediaDescription, ModelError> {
        self.calls.fetch_add(1, SeqCst);
        if matches!(purpose, CaptionPurpose::Query) {
            self.query_captions.fetch_add(1, SeqCst);
        }
        if self.pause.swap(false, SeqCst) {
            self.started.notify_one();
            self.resume.notified().await;
        }
        if self.caption_failure.load(SeqCst) {
            return Err(ModelError::Busy);
        }
        let kind = match part {
            ModalityPart::Image { .. } => "image",
            ModalityPart::Audio { .. } => "audio",
            ModalityPart::VideoFrames { .. } => "video",
            _ => panic!("caption must use original"),
        };
        Ok(MediaDescription {
            caption_markdown: format!("diagram <{kind}>"),
            extracted_tags: vec![],
        })
    }
    async fn rerank(&self, query: String, candidates: Vec<String>) -> Result<Vec<f64>, ModelError> {
        self.calls.fetch_add(1, SeqCst);
        self.rankings.fetch_add(1, SeqCst);
        if query == "offline" {
            return Err(ModelError::Busy);
        }
        assert!(query.contains("diagram"));
        Ok(candidates
            .iter()
            .map(|s| if s.starts_with("diagram <") { 0.9 } else { 0.1 })
            .collect())
    }
    async fn summarize_blackboard(
        &self,
        _: SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError> {
        unreachable!()
    }
}

fn wav(samples: usize) -> Vec<u8> {
    let mut data =
        b"RIFF____WAVEfmt \x10\0\0\0\x01\0\x01\0\x80\x3e\0\0\0\x7d\0\0\x02\0\x10\0data____"
            .to_vec();
    data[4..8].copy_from_slice(&(36 + 2 * samples as u32).to_le_bytes());
    data[40..44].copy_from_slice(&(2 * samples as u32).to_le_bytes());
    data.resize(44 + 2 * samples, 0);
    data
}

async fn import(media: &LocalMedia, mime: &str, data: Vec<u8>) -> Value {
    let handle = media
        .import("team", mime, std::io::Cursor::new(data))
        .await
        .unwrap();
    json!({"mime_type":mime,"uri":handle.uri()})
}

fn native(kind: &str, item: &Value) -> Value {
    let mut q = search();
    q["query_modality"] = json!(kind);
    q["query_attachments"] = json!([item]);
    q
}

#[tokio::test]
async fn exact_cross_modal() -> Result<()> {
    cross_modal(Cluster::start()?, false).await
}

#[tokio::test]
#[ignore = "requires PostgreSQL with vector and pg_textsearch"]
async fn indexed_cross_modal() -> Result<()> {
    cross_modal(indexed()?, true).await
}

async fn cross_modal(db: Cluster, indexed: bool) -> Result<()> {
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let models = Arc::new(Runtime::default());
    let start = || async {
        if indexed {
            Daemon::production_with_runtime(
                &db.database(),
                models.clone(),
                media.clone(),
                Default::default(),
                manual(),
            )
            .await
        } else {
            Daemon::with_runtime(
                &db.database(),
                models.clone(),
                media.clone(),
                Default::default(),
                manual(),
            )
            .await
        }
    };
    let daemon = start().await?;
    let writer = Client::connect(&daemon.url).await?;
    let reader = Client::connect(&daemon.url).await?;
    let mut clip = b"YUV4MPEG2 W8 H8 F25:1 Ip C420jpeg\nFRAME\n".to_vec();
    clip.resize(clip.len() + 96, 128);
    let attachments = vec![
        image(),
        import(&media, "audio/wav", wav(160)).await,
        import(&media, "video/x-yuv4mpeg", clip).await,
    ];
    let mut request = save(attachments.clone());
    request["title"] = json!("設計 Atlas");
    let job = writer.save_document(request).await?;
    assert_eq!(job["embedding_count"], 4);
    title_hits(&reader).await?;
    let mut shared = save(vec![image()]);
    shared["source_id"] = json!("shared");
    writer.save_document(shared).await?;
    let mut other = save(vec![image()]);
    other["namespace"] = json!("other");
    writer.save_document(other).await?;
    let mut text = search();
    text["query"] = json!("diagram");
    let hits = reader.call("memory_query", text.clone()).await?;
    assert_eq!(hits["degraded"], false);
    assert_eq!(hits["media_attachments"].as_array().unwrap().len(), 3);
    assert_eq!(hits["blocks"][0]["content"], "# Notes\nReview the figure.");
    assert_eq!(hits["blocks"][0]["start_byte"], 0);
    for (index, kind) in ["image", "audio", "video"].into_iter().enumerate() {
        let id = format!("design:{}", index + 2);
        let trace = &hits["trace"][&id];
        assert_eq!(trace["vector_score"], 1.0);
        assert!(trace["lexical_score"].as_f64().unwrap() > 0.);
        assert!(trace["fusion_score"].is_number());
        assert_eq!(trace["rerank_score"], 0.9);
        let block = hits["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .find(|b| b["passage_id"] == id)
            .unwrap();
        assert_eq!(block["score"], 0.9);
        assert_eq!(block["media_caption"], format!("diagram <{kind}>"));
        assert_eq!(block["modality"], kind);
        assert!(block["start_byte"].is_null() && block["end_byte"].is_null());
        assert!(
            hits["formatted_context"]
                .as_str()
                .unwrap()
                .contains(&format!("diagram &lt;{kind}&gt;"))
        );
        let reference = hits["media_attachments"]
            .as_array()
            .unwrap()
            .iter()
            .find(|a| a["passage_id"] == id)
            .unwrap();
        assert_eq!(reference["asset_id"], block["asset_id"]);
        assert_eq!(reference["doc_id"], job["document_id"]);
        assert_eq!(reference["mime_type"], attachments[index]["mime_type"]);
        if index != 0 {
            assert_eq!(reference["uri"], attachments[index]["uri"]);
        }
        let q = native(kind, &attachments[index]);
        let pure = reader.call("memory_query", q.clone()).await?;
        assert_eq!(
            pure["rerank_skipped_reason"],
            "non_text_query_without_text_surrogate"
        );
        assert_eq!(pure["degraded"], false);
        assert_eq!(pure["blocks"].as_array().unwrap().len(), 4);
        assert_eq!(pure["trace"][&id]["vector_score"], 1.);
        for trace in pure["trace"].as_object().unwrap().values() {
            assert!(
                trace["lexical_score"].is_null()
                    && trace["rerank_score"].is_null()
                    && trace["fusion_score"].is_null()
            );
        }
    }
    assert_eq!(models.rankings.load(SeqCst), 1);
    assert_eq!(models.native_queries.load(SeqCst), 3);
    assert_eq!(models.query_captions.load(SeqCst), 0);
    let pure = native("image", &image());
    let mut companion = pure.clone();
    companion["query"] = json!("diagram");
    let mut auto = pure.clone();
    auto["enable_query_captioning"] = json!(true);
    for query in [companion.clone(), auto.clone()] {
        let result = reader.call("memory_query", query).await?;
        assert_eq!(result["degraded"], false);
        assert!(result["rerank_skipped_reason"].is_null());
        assert!(result["trace"]["design:2"]["lexical_score"].is_number());
        assert_eq!(result["trace"]["design:2"]["rerank_score"], 0.9);
    }
    assert_eq!(models.native_queries.load(SeqCst), 5);
    assert_eq!(models.query_captions.load(SeqCst), 1);
    query::mixed_both(&writer, &reader, &models, &attachments, root.path(), &hits).await?;
    models.embedding_failure.store(true, SeqCst);
    assert_eq!(
        reader.rejection("memory_query", pure).await?["code"],
        "INFERENCE_ERROR"
    );
    assert_eq!(
        reader.call("memory_query", companion.clone()).await?["degradation_reason"],
        "embedding_unavailable"
    );
    models.embedding_failure.store(false, SeqCst);
    companion["query"] = json!("offline");
    assert_eq!(
        reader.call("memory_query", companion).await?["degradation_reason"],
        "reranker_unavailable"
    );
    models.caption_failure.store(true, SeqCst);
    assert_eq!(
        reader.call("memory_query", auto).await?["degradation_reason"],
        "query_caption_unavailable"
    );
    assert!(
        writer
            .save_document(save(vec![image()]))
            .await
            .unwrap_err()
            .to_string()
            .contains("Media caption failed")
    );
    models.caption_failure.store(false, SeqCst);
    assert_eq!(reader.call("memory_query", text.clone()).await?, hits);
    reader.close().await?;
    writer.close().await?;
    daemon.stop().await?;
    db.restart()?;
    let daemon = start().await?;
    let reader = Client::connect(&daemon.url).await?;
    assert_eq!(reader.call("memory_query", text.clone()).await?, hits);
    reader.close().await?;
    daemon.stop().await?;
    // Upgrade a v5 database whose media children were caption-only.
    db.sql(
        "SET search_path TO shakespeare_demo,public;
        UPDATE passages SET tokens=ARRAY['diagram',modality] WHERE asset_id IS NOT NULL;
        UPDATE memory_schema SET version=5",
    )?;
    let daemon = start().await?;
    let reader = Client::connect(&daemon.url).await?;
    let upgraded = reader.call("memory_query", text.clone()).await?;
    assert_eq!(upgraded["blocks"], hits["blocks"]);
    assert_eq!(upgraded["media_attachments"], hits["media_attachments"]);
    title_hits(&reader).await?;
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.passages p
        JOIN shakespeare_demo.documents d USING(document_id)
        WHERE d.title='設計 Atlas' AND asset_id IS NOT NULL AND tokens<>ARRAY['設','計','atlas','diagram',modality])
        THEN RAISE EXCEPTION 'heading or caption indexed incorrectly'; END IF; END $$")?;
    let reference = hits["media_attachments"]
        .as_array()
        .unwrap()
        .iter()
        .find(|a| a["modality"] == "image")
        .unwrap();
    let handle = json!({"mime_type":"image/png","uri":reference["uri"]});
    let mut foreign = native("image", &handle);
    foreign["namespace"] = json!("other");
    assert_eq!(
        reader.rejection("memory_query", foreign).await?["code"],
        "INVALID_INPUT"
    );
    text["namespace"] = json!("other");
    let other = reader.call("memory_query", text.clone()).await?;
    assert_ne!(
        reference["asset_id"],
        other["media_attachments"][0]["asset_id"]
    );
    assert_ne!(reference["uri"], other["media_attachments"][0]["uri"]);
    text["namespace"] = json!("team");
    reader.save_document(save(vec![])).await?;
    assert_eq!(
        reader.call("memory_query", text.clone()).await?["media_attachments"],
        json!([])
    );
    text["filters"]["source_id"] = json!("shared");
    let shared = reader.call("memory_query", text.clone()).await?;
    assert_eq!(
        shared["media_attachments"][0]["asset_id"],
        reference["asset_id"]
    );
    let deleted = reader
        .call(
            "memory_delete",
            json!({"namespace":"team","source_id":"shared"}),
        )
        .await?;
    assert_eq!(deleted["deleted_chunks"], 2);
    assert_eq!(
        reader.call("memory_query", text).await?["blocks"],
        json!([])
    );
    reader.save_document(save(vec![handle])).await?;
    reader.close().await?;
    daemon.stop().await?;
    db.stop()
}

#[tokio::test]
async fn rollback_and_delete_during_media_ingest() -> Result<()> {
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
    let receipt = client.save_document(save(vec![image()])).await?;
    let sound = import(&media, "audio/wav", wav(160)).await;
    // Force failure after catalog insertion and removal of the old children.
    db.sql("ALTER TABLE shakespeare_demo.passages ADD CONSTRAINT inject_failure CHECK (modality <> 'audio')")?;
    assert!(
        client
            .save_document(save(vec![sound.clone()]))
            .await
            .unwrap_err()
            .to_string()
            .contains("inject_failure")
    );
    db.sql("ALTER TABLE shakespeare_demo.passages DROP CONSTRAINT inject_failure")?;
    let hits = client
        .call("memory_query", native("image", &image()))
        .await?;
    assert_eq!(hits["media_attachments"][0]["modality"], "image");
    models.pause.store(true, SeqCst);
    let stale = client.call("memory_save", save(vec![sound])).await?;
    tokio::time::timeout(std::time::Duration::from_secs(5), models.started.notified()).await?;
    client
        .call(
            "memory_delete",
            json!({"namespace":"team","source_id":"design"}),
        )
        .await?;
    models.resume.notify_one();
    // The ordered writer must finish the stale attempt before this barrier.
    let fresh = client.save_document(save(vec![])).await?;
    assert_ne!(fresh["document_id"], receipt["document_id"]);
    assert_eq!(
        client
            .call("memory_job_status", json!({"job_id":stale["job_id"]}))
            .await?["status"],
        "failed"
    );
    assert_eq!(
        client
            .call("memory_query", native("image", &image()))
            .await?["media_attachments"],
        json!([])
    );
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.media_assets WHERE modality='audio') THEN RAISE EXCEPTION 'uncommitted original'; END IF; END $$")?;
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}

async fn title_hits(client: &Client) -> Result<()> {
    for (word, mode) in [("設", "lexical_bm25"), ("atlas", "hybrid")] {
        let mut q = search();
        q["mode"] = json!(mode);
        q["rerank"] = json!(false);
        q["query"] = json!(word);
        let hits = client.call("memory_query", q).await?;
        assert_eq!(hits["media_attachments"].as_array().unwrap().len(), 3);
        for i in 2..=4 {
            assert!(
                hits["trace"][format!("design:{i}")]["lexical_score"]
                    .as_f64()
                    .unwrap()
                    > 0.
            );
        }
    }
    Ok(())
}
