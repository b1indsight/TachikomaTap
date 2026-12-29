use anyhow::{Result, ensure};
use std::sync::Arc;
use tachikoma_core::{LongTermStore, Passage, Save, TextModels, passage_tokens};
use uuid::Uuid;

/// Verify dimension, finiteness and unit norm before committing or scoring.
pub fn validate(vector: &[f32]) -> Result<()> {
    let norm: f32 = vector.iter().map(|v| v * v).sum();
    ensure!(
        vector.len() == 768 && (norm - 1.0).abs() < 1e-3,
        "Expected a normalized 768-dimensional vector"
    );
    Ok(())
}

fn split(request: &mut Save, config: super::Chunking) -> Result<Vec<Passage>> {
    let mut start = 0;
    let mut budget = super::chunk::Budget::new(request)?;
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

/// All model work precedes replacement, so failures leave the previous document intact.
pub async fn ingest(
    store: &dyn LongTermStore,
    models: Option<Arc<dyn TextModels>>,
    id: Uuid,
    mut request: Save,
    config: super::Chunking,
) -> Result<()> {
    store.begin(id).await?;
    let mut passages = split(&mut request, config)?;
    let model = models.as_ref().map(|m| m.model_id());
    if let Some(models) = models {
        passages = tokio::task::spawn_blocking(move || -> Result<_> {
            let vectors = models.documents(
                passages
                    .iter()
                    .map(|p| (p.heading_path.as_str(), p.content.as_str()))
                    .collect(),
            )?;
            ensure!(
                passages.len() == vectors.len(),
                "Incomplete embedding batch"
            );
            for (passage, vector) in passages.iter_mut().zip(vectors) {
                validate(&vector)?;
                passage.vector = Some(vector);
            }
            Ok(passages)
        })
        .await??;
    }
    store.commit(id, request, passages, model).await
}
