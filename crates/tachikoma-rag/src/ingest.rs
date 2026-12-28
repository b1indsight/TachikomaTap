use anyhow::{Result, ensure};
use std::sync::Arc;
use tachikoma_core::{LongTermStore, Passage, Save, TextModels, words};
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

fn split(request: &mut Save) -> Result<Vec<Passage>> {
    let mut start = 0;
    let mut passages = vec![];
    if request.spans.is_empty() {
        request.spans.push(tachikoma_core::Span {
            end: request.content.len(),
            metadata: Default::default(),
        });
    }
    for span in request.spans.drain(..) {
        let text = request
            .content
            .get(start..span.end)
            .ok_or_else(|| anyhow::anyhow!("Invalid speech boundary"))?;
        ensure!(!text.trim().is_empty(), "Empty passage");
        ensure!(
            span.end == request.content.len() || request.content.as_bytes()[span.end] == b'\n',
            "Expected newline between passages"
        );
        start = span.end + 1;
        passages.push(Passage {
            content: text.into(),
            tokens: words(text),
            metadata: span.metadata,
            vector: None,
        });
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
) -> Result<()> {
    store.begin(id).await?;
    let mut passages = split(&mut request)?;
    let model = models.as_ref().map(|m| m.model_id());
    if let Some(models) = models {
        let title = request.title.clone();
        passages = tokio::task::spawn_blocking(move || -> Result<_> {
            let vectors = models.documents(
                &title,
                passages.iter().map(|p| p.content.as_str()).collect(),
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
