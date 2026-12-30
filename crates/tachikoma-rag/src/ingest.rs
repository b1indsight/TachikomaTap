use super::{Inference, chunk::Budget};
use anyhow::{Result, ensure};
use tachikoma_core::Attempt;
use tachikoma_core::models::DocumentSource;
use tachikoma_core::{LongTermStore, Passage, Save, passage_tokens};

/// Check input-derived costs before publishing originals. The worker repeats
/// the layout pass so the queue holds neither passage data nor token buffers.
pub(super) fn preflight(request: &Save, config: super::Chunking, attachments: usize) -> Result<()> {
    let mut budget = Budget::for_runtime(request)?;
    // Even the shortest valid caption needs one byte. The worker charges
    // actual lengths against its own budget when each description arrives.
    for _ in 0..attachments {
        budget.media(&request.title, 1)?;
    }
    if request.spans.is_empty() {
        config.preflight(request, &mut budget)
    } else {
        check_spans(request, &mut budget)
    }
}

fn check_spans(request: &Save, budget: &mut Budget) -> Result<()> {
    let mut start = 0;
    let mut previous = None::<&str>;
    for span in &request.spans {
        let text = request
            .content
            .get(start..span.end)
            .ok_or_else(|| anyhow::anyhow!("Invalid speech boundary"))?;
        let heading = span.heading_path.as_deref().unwrap_or(&request.title);
        budget.charge(heading, &request.title, text.len())?;
        ensure!(!text.trim().is_empty(), "Empty passage");
        ensure!(
            span.end == request.content.len() || request.content.as_bytes()[span.end] == b'\n',
            "Expected newline between passages"
        );
        ensure!(!heading.trim().is_empty(), "Empty heading path");
        if span.overlap_prefix_len > 0 {
            let (end, _) = text
                .char_indices()
                .nth(span.overlap_prefix_len)
                .ok_or_else(|| anyhow::anyhow!("Overlap must leave new text"))?;
            ensure!(
                previous.is_some_and(|last| last.ends_with(&text[..end])),
                "Overlap must match the previous passage"
            );
        }
        previous = Some(text);
        start = span.end + 1;
    }
    ensure!(
        start == request.content.len() + 1,
        "Unindexed trailing text"
    );
    Ok(())
}

fn split(request: &mut Save, config: super::Chunking, budget: &mut Budget) -> Result<Vec<Passage>> {
    if request.spans.is_empty() {
        return config.split(request, budget);
    }
    check_spans(request, budget)?;
    let mut passages = Vec::with_capacity(request.spans.len());
    let mut start = 0;
    for span in request.spans.drain(..) {
        let text = &request.content[start..span.end];
        let heading_path = span.heading_path.unwrap_or_else(|| request.title.clone());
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
        let Some(Inference::Runtime(runtime, Some(media))) = models else {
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
