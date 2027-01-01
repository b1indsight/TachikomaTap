//! Bridge verified originals to native retrieval and caption-only text stages.
use super::{Inference, MemoryError};
use anyhow::{Context, Result, ensure};
use tachikoma_core::{
    Passage, Query,
    media::Original,
    models::{
        CaptionPurpose, DocumentSource, MAX_TEXT_BYTES, ModalityInput, ModalityPart, ModelRuntime,
    },
    passage_tokens,
};

async fn caption(
    runtime: &dyn ModelRuntime,
    part: &ModalityPart,
    purpose: CaptionPurpose,
) -> Result<String> {
    let description = runtime
        .describe_media(part.clone(), None, purpose)
        .await
        .context("Media caption failed")?;
    let text = description.caption_markdown;
    ensure!(
        text.len() <= MAX_TEXT_BYTES
            && !text.contains('\0')
            && text.chars().any(char::is_alphanumeric),
        "Invalid media caption"
    );
    Ok(text)
}

/// Caption text is the whole parent for this child. Only the original
/// enters the dense encoder, with no text title or embedding prefix.
pub(super) async fn encode(
    runtime: &dyn ModelRuntime,
    original: Original,
    part: ModalityPart,
    parent_order: usize,
    title: &str,
    budget: &mut super::chunk::Budget,
) -> Result<Passage> {
    let content = caption(runtime, &part, CaptionPurpose::DirectSave).await?;
    budget.media(title, content.len())?;
    let input = ModalityInput {
        title: None,
        parts: vec![part],
    };
    let mut vectors = runtime
        .embed_documents(vec![input], DocumentSource::DirectSave)
        .await
        .context("Native media embedding failed")?;
    ensure!(vectors.len() == 1, "Expected one media embedding");
    let vector = vectors.pop().unwrap();
    super::inference::validate(&vector)?;
    Ok(Passage {
        original: Some(original),
        parent_order,
        parent_title: title.into(),
        heading_path: title.into(),
        joiner: String::new(),
        suffix: String::new(),
        start_byte: 0,
        end_byte: 0,
        overlap_prefix_len: 0,
        tokens: passage_tokens(title, &content),
        content,
        metadata: Default::default(),
        vector: Some(vector),
    })
}

/// Validate the entire query before running even an optional caption call.
/// Companion text supplies lexical and ranking evidence only.
pub(super) async fn prepare(
    models: Option<&Inference>,
    query: &mut Query,
) -> Result<Vec<ModalityPart>, MemoryError> {
    use MemoryError::{InvalidRoute, Media};
    let Some(Inference::Runtime(runtime, Some(media))) = models else {
        return Err(InvalidRoute("Media queries require a full local runtime"));
    };
    if !matches!(
        query.query_modality.as_str(),
        "image" | "audio" | "video" | "mixed"
    ) || query.query_attachments.is_empty()
        || !matches!(query.mode.as_str(), "hybrid" | "vector")
        || matches!(query.scope, tachikoma_core::Scope::ShortTerm)
        || query.top_k > super::retrieve::POOL
        || query.query.as_ref().is_some_and(|s| {
            s.len() > MAX_TEXT_BYTES
                || (!s.trim().is_empty() && !s.chars().any(char::is_alphanumeric))
        })
    {
        return Err(InvalidRoute(
            "Provide matching media, vector or hybrid mode, durable scope and top_k <= 50",
        ));
    }
    let batch = media
        .validate_model(
            &query.namespace,
            std::mem::take(&mut query.query_attachments),
        )
        .await
        .map_err(Media)?;
    if query.query_modality != "mixed"
        && batch
            .originals()
            .iter()
            .any(|item| item.layout.modality() != query.query_modality)
    {
        return Err(InvalidRoute("Attachment does not match query_modality"));
    }
    let parts = batch.into_query().await.map_err(Media)?;
    if query.query.as_ref().is_none_or(|s| s.trim().is_empty()) {
        query.query = None;
        if query.enable_query_captioning {
            match surrogate(runtime.as_ref(), &parts).await {
                Ok(text) => query.query = Some(text),
                Err(error) => eprintln!("Query caption unavailable: {error:#}"),
            }
        }
    }
    Ok(parts)
}

async fn surrogate(runtime: &dyn ModelRuntime, parts: &[ModalityPart]) -> Result<String> {
    let mut text = String::new();
    for part in parts {
        let description = caption(runtime, part, CaptionPurpose::Query).await?;
        if !text.is_empty() {
            text.push('\n');
        }
        ensure!(
            text.len() + description.len() <= MAX_TEXT_BYTES,
            "Query captions too long"
        );
        text.push_str(&description);
    }
    Ok(text)
}
