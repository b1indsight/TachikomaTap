//! Route text through the shared scheduler or the synchronous evaluation fixture.

use anyhow::{Result, ensure};
use std::sync::Arc;
use tachikoma_core::{
    Passage, TextModels,
    models::{
        DocumentSource, MAX_BATCH_ITEMS, MAX_TEXT_BYTES, ModalityInput, ModalityPart, ModelRuntime,
    },
};
use tokio::task::spawn_blocking;

/// Bound each background stage without cancelling a database commit.
pub(super) const BACKGROUND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(600);

#[derive(Debug)]
pub(super) struct OversizedText;

impl std::fmt::Display for OversizedText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Single model input exceeds {MAX_TEXT_BYTES} text bytes")
    }
}
impl std::error::Error for OversizedText {}

/// Return a nonempty prefix within both limits. An oversized first item
/// cannot succeed by repeating the same request or advancing by zero.
pub(super) fn batch_size(overhead: usize, costs: impl Iterator<Item = usize>) -> Result<usize> {
    let mut used = overhead;
    let count = costs
        .take(MAX_BATCH_ITEMS)
        .take_while(|bytes| {
            used = used.saturating_add(*bytes);
            used <= MAX_TEXT_BYTES
        })
        .count();
    ensure!(count > 0, OversizedText);
    Ok(count)
}

#[derive(Clone)]
pub(super) enum Inference {
    Text(Arc<dyn TextModels>),
    Runtime(Arc<dyn ModelRuntime>),
}

impl Inference {
    pub fn model_id(&self) -> &str {
        match self {
            Self::Text(m) => m.model_id(),
            Self::Runtime(m) => m.model_id(),
        }
    }

    pub async fn query(self, text: String) -> Result<Vec<f32>> {
        match self {
            Self::Text(m) => spawn_blocking(move || m.query(&text)).await?,
            Self::Runtime(m) => Ok(m
                .embed_query(ModalityInput {
                    title: None,
                    parts: vec![ModalityPart::Text(text)],
                })
                .await?),
        }
    }

    pub async fn rerank(self, text: String, candidates: Vec<String>) -> Result<Vec<f64>> {
        match self {
            Self::Text(m) => {
                spawn_blocking(move || {
                    m.rerank(&text, candidates.iter().map(String::as_str).collect())
                })
                .await?
            }
            Self::Runtime(m) => Ok(m.rerank(text, candidates).await?),
        }
    }

    /// Keep the evaluator's single blocking batch. Runtime requests must
    /// fit its document limit and preserve the priority of the caller.
    pub async fn encode(
        &self,
        mut passages: Vec<Passage>,
        source: DocumentSource,
    ) -> Result<Vec<Passage>> {
        match self {
            Self::Text(m) => {
                let m = m.clone();
                spawn_blocking(move || {
                    let vectors = m.documents(
                        passages
                            .iter()
                            .map(|p| (p.heading_path.as_str(), p.content.as_str()))
                            .collect(),
                    )?;
                    attach(&mut passages, vectors)?;
                    Ok(passages)
                })
                .await?
            }
            Self::Runtime(m) => {
                let mut remaining = passages.as_mut_slice();
                while !remaining.is_empty() {
                    let count = batch_size(
                        0,
                        remaining
                            .iter()
                            .map(|p| p.heading_path.capacity() + p.content.capacity()),
                    )?;
                    let (batch, tail) = remaining.split_at_mut(count);
                    remaining = tail;
                    let inputs = batch
                        .iter()
                        .map(|p| ModalityInput {
                            title: Some(p.heading_path.clone()),
                            parts: vec![ModalityPart::Text(p.content.clone())],
                        })
                        .collect();
                    let vectors = m.embed_documents(inputs, source).await?;
                    attach(batch, vectors)?;
                }
                Ok(passages)
            }
        }
    }
}

fn attach(passages: &mut [Passage], vectors: Vec<Vec<f32>>) -> Result<()> {
    ensure!(
        passages.len() == vectors.len(),
        "Incomplete embedding batch"
    );
    for (passage, vector) in passages.iter_mut().zip(vectors) {
        validate(&vector)?;
        passage.vector = Some(vector);
    }
    Ok(())
}

/// Verify dimension, finiteness and unit norm before committing or scoring.
pub fn validate(vector: &[f32]) -> Result<()> {
    let norm: f32 = vector.iter().map(|v| v * v).sum();
    ensure!(
        vector.len() == 768 && (norm - 1.0).abs() < 1e-3,
        "Expected a normalized 768-dimensional vector"
    );
    Ok(())
}

#[test]
fn spare_capacity_counts_even_when_the_text_is_short() {
    let mut body = String::with_capacity(MAX_TEXT_BYTES - 1);
    body.push('a');
    let cost = body.capacity();
    assert_eq!(batch_size(1, [cost, 1].into_iter()).unwrap(), 1);
    assert!(
        batch_size(2, [cost].into_iter())
            .unwrap_err()
            .is::<OversizedText>()
    );
}
