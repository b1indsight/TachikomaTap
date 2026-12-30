use super::{Inference, chunk::Budget};
use anyhow::{Result, ensure};
use tachikoma_core::Attempt;
use tachikoma_core::models::DocumentSource;
use tachikoma_core::{LongTermStore, Passage, Save, passage_tokens};

fn split(request: &mut Save, config: super::Chunking, budget: &mut Budget) -> Result<Vec<Passage>> {
    let mut start = 0;
    if request.spans.is_empty() {
        return config.split(request, budget);
    }
    // Check every explicit child before cloning the shared fallback title.
    for span in &request.spans {
        let text = request
            .content
            .get(start..span.end)
            .ok_or_else(|| anyhow::anyhow!("Invalid speech boundary"))?;
        budget.charge(
            span.heading_path.as_deref().unwrap_or(&request.title),
            &request.title,
            text.len(),
        )?;
        start = span.end + 1;
    }
    let mut passages: Vec<Passage> = Vec::with_capacity(request.spans.len());
    start = 0;
    for span in request.spans.drain(..) {
        let text = &request.content[start..span.end];
        ensure!(!text.trim().is_empty(), "Empty passage");
        ensure!(
            span.end == request.content.len() || request.content.as_bytes()[span.end] == b'\n',
            "Expected newline between passages"
        );

        let heading_path = span.heading_path.unwrap_or_else(|| request.title.clone());
        ensure!(!heading_path.trim().is_empty(), "Empty heading path");
        if span.overlap_prefix_len > 0 {
            let end = text
                .char_indices()
                .nth(span.overlap_prefix_len)
                .map(|(offset, _)| offset)
                .ok_or_else(|| anyhow::anyhow!("Overlap must leave new text"))?;
            ensure!(
                passages
                    .last()
                    .is_some_and(|p| p.content.ends_with(&text[..end])),
                "Overlap must match the previous passage"
            );
        }
        let tokens = passage_tokens(&heading_path, text);
        passages.push(Passage {
            original: None,
            parent_order: 0,
            parent_title: request.title.clone(),
            joiner: if start > 0 && span.overlap_prefix_len == 0 {
                "\n"
            } else {
                ""
            }
            .into(),
            suffix: String::new(),
            start_byte: start,
            end_byte: span.end,
            content: text.into(),
            heading_path,
            overlap_prefix_len: span.overlap_prefix_len,
            tokens,
            metadata: span.metadata,
            vector: None,
        });
        start = span.end + 1;
    }
    ensure!(
        start == request.content.len() + 1,
        "Unindexed trailing text"
    );
    Ok(passages)
}

/// Only immutable references travel through the bounded writer queue.
pub(super) struct Document {
    pub request: Save,
    pub originals: Vec<tachikoma_core::media::Original>,
}

/// All model work precedes replacement, so failures leave the previous document intact.
pub async fn ingest(
    store: &dyn LongTermStore,
    models: Option<&Inference>,
    attempt: Attempt,
    Document {
        mut request,
        originals,
    }: Document,
    config: super::Chunking,
    source: DocumentSource,
) -> Result<()> {
    let mut budget = Budget::new(&request)?;
    let mut passages = split(&mut request, config, &mut budget)?;
    if let Some(models) = models {
        let encode = models.encode(passages, source);
        passages = match source {
            DocumentSource::DirectSave => encode.await?,
            DocumentSource::Consolidation => {
                tokio::time::timeout(super::inference::BACKGROUND_TIMEOUT, encode)
                    .await
                    .map_err(|_| anyhow::anyhow!("Summary embedding timed out"))??
            }
        };
    }
    if !originals.is_empty() {
        let Some(Inference::Runtime(runtime, media)) = models else {
            anyhow::bail!("Media requires full runtime")
        };
        let first = passages.last().unwrap().parent_order + 1;
        for (i, original) in originals.into_iter().enumerate() {
            let part = media
                .resolve(&request.namespace, &original.attachment)
                .await
                .map_err(|err| anyhow::anyhow!("Cannot resolve original: {err:?}"))?;
            let child = super::media::encode(
                runtime.as_ref(),
                original,
                part,
                first + i,
                &request.title,
                &mut budget,
            )
            .await?;
            passages.push(child);
        }
    }
    store
        .commit(attempt, request, passages, models.map(Inference::model_id))
        .await
}
