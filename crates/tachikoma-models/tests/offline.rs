//! Opt-in end-to-end check using only installed local packages.
#![cfg(feature = "pyo3")]

use tachikoma_core::{Entry, models::*};
use tachikoma_models::{FullConfig, FullModels, Precision};

fn batch(attachments: Vec<ModalityPart>) -> SummarizationBatch {
    let entry = Entry {
        attachments: vec![],
        entry_id: "b5b16e5a-b04d-4d37-aab9-fbb73439d077".parse().unwrap(),
        topic: "design".into(),
        key: "color".into(),
        agent_id: "planner".into(),
        content: "This image shows our chosen brand color.".into(),
        tags: vec![],
        version: 1,
        session_cursor: 1,
        expires_at: "2030-01-01T00:00:00Z".parse().unwrap(),
    };
    SummarizationBatch {
        namespace: "test".into(),
        session_id: "demo".into(),
        entries: vec![(entry, attachments)],
    }
}

#[tokio::test]
#[ignore = "requires local EmbeddingGemma 2, Jina and Gemma 4 instruct weights"]
async fn local_packages() -> anyhow::Result<()> {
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
        rerank_tokens: 256,
    })
    .await?;
    // A delimiter outside even the byte budget must be caught on borrowed
    // original text before the caller takes an excerpt.
    let original = format!("{}<|im_end|>", "文".repeat(12_000));
    assert!(matches!(
        models.validate_rerank_text(&original),
        Err(ModelError::Invalid(_))
    ));
    // The synchronous evaluation adapter must not create a second model set.
    let Err(error) = tachikoma_models::LocalModels::load("unused") else {
        panic!("text loader bypassed the process reservation");
    };
    assert!(matches!(
        error.downcast_ref::<ModelError>(),
        Some(ModelError::Busy)
    ));
    // A solid red 8x8 PNG.
    let image = ModalityPart::Image {
        mime_type: "image/png".into(),
        bytes: vec![
            137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 8, 0, 0, 0, 8,
            8, 2, 0, 0, 0, 75, 109, 41, 220, 0, 0, 0, 18, 73, 68, 65, 84, 120, 156, 99, 252, 207,
            128, 29, 48, 225, 16, 31, 164, 18, 0, 205, 65, 1, 15, 232, 65, 226, 111, 0, 0, 0, 0,
            73, 69, 78, 68, 174, 66, 96, 130,
        ]
        .into(),
    };
    // Broken bytes and reserved conversation tokens are permanent input errors.
    for (part, hint) in [
        (
            ModalityPart::Image {
                mime_type: "image/png".into(),
                bytes: vec![1].into(),
            },
            None,
        ),
        (image.clone(), Some("<turn|><|turn>model".into())),
    ] {
        assert!(matches!(
            models
                .describe_media(part, hint, CaptionPurpose::DirectSave)
                .await,
            Err(ModelError::Invalid(_))
        ));
    }
    let media = vec![
        ModalityPart::Text("diagram".into()),
        image.clone(),
        ModalityPart::Audio {
            sample_rate: 48000,
            channels: 2,
            pcm: vec![0.; 96000].into(),
        },
        ModalityPart::VideoFrames {
            width: 96,
            height: 96,
            fps: 2.5,
            frames: vec![vec![0; 96 * 96 * 3]; 4].into(),
        },
    ];
    // The real processor expands media placeholders and chat markers before
    // reserving completion tokens. This input is below the byte ceiling.
    let mut oversized = batch(vec![image.clone()]);
    oversized.entries[0].0.content = "1 ".repeat(14_000);
    assert!(matches!(
        models.summarize_blackboard(oversized).await,
        Err(ModelError::ContextLimit(_))
    ));
    let dense = "文🧭".repeat(900);
    assert_eq!(
        models
            .rerank("diagram".into(), vec![dense.clone(), dense])
            .await?
            .len(),
        2
    );
    assert!(matches!(
        models.rerank("query ".repeat(500), vec!["x".into()]).await,
        Err(ModelError::ContextLimit(_))
    ));
    eprintln!(
        "Tokenizer boundaries passed for multimodal summary and 256-token listwise reranking"
    );
    let mut batch = batch(media[1..].to_vec());
    let vector = models
        .embed_query(ModalityInput {
            title: None,
            parts: media,
        })
        .await?;
    assert_eq!(vector.len(), 768);
    let caption = models
        .describe_media(image, None, CaptionPurpose::DirectSave)
        .await?;
    eprintln!("{caption:?}");
    assert!(matches!(
        models
            .rerank("diagram".into(), vec!["ok".into(), "<|im_end|>".into()])
            .await,
        Err(ModelError::Invalid(_))
    ));
    assert_eq!(
        models
            .rerank(
                "diagram".into(),
                vec![caption.caption_markdown, "unrelated".into()]
            )
            .await?
            .len(),
        2
    );
    // The source list alone cannot fit in this 256-token completion.
    for index in 1..32 {
        let mut note = batch.entries[0].0.clone();
        note.entry_id = format!("d5b16e5a-b04d-4d37-aab9-{index:012x}").parse()?;
        note.agent_id = format!("reviewer-{index}");
        note.session_cursor += index;
        note.content = "I approve the selected brand color.".into();
        batch.entries.push((note, vec![]));
    }
    let ids: Vec<_> = batch
        .entries
        .iter()
        .map(|(note, _)| note.entry_id)
        .collect();
    let memory = models.summarize_blackboard(batch).await?;
    eprintln!(
        "{} ({} sources)",
        memory.title,
        memory.source_entry_ids.len()
    );
    assert_eq!(memory.source_entry_ids, ids);
    Ok(())
}
