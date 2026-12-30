//! Route text through the shared scheduler or the synchronous evaluation fixture.

use anyhow::{Result, ensure};
use std::sync::Arc;
use tachikoma_core::{
    Passage, TextModels,
    models::{
        BlockingCalls, DocumentSource, MAX_BATCH_ITEMS, MAX_TEXT_BYTES, ModalityInput,
        ModalityPart, ModelRuntime,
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
pub(super) struct Text {
    model: Arc<dyn TextModels>,
    pub calls: BlockingCalls,
}

impl Text {
    async fn run<T: Send + 'static>(
        self,
        call: impl FnOnce(&dyn TextModels) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        let guard = self.calls.track();
        spawn_blocking(move || {
            let _guard = guard;
            let model = self.model;
            call(model.as_ref())
        })
        .await?
    }
}

#[derive(Clone)]
pub(super) enum Inference {
    Text(Text),
    Runtime(Arc<dyn ModelRuntime>),
}

impl Inference {
    pub fn text(model: Arc<dyn TextModels>) -> Self {
        Self::Text(Text {
            model,
            calls: BlockingCalls::default(),
        })
    }
    pub fn model_id(&self) -> &str {
        match self {
            Self::Text(m) => m.model.model_id(),
            Self::Runtime(m) => m.model_id(),
        }
    }

    pub async fn query(self, text: String) -> Result<Vec<f32>> {
        match self {
            Self::Text(m) => m.run(move |m| m.query(&text)).await,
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
                m.run(move |m| m.rerank(&text, candidates.iter().map(String::as_str).collect()))
                    .await
            }
            Self::Runtime(m) => {
                let (text, candidates) = listwise_input(text, candidates)?;
                Ok(m.rerank(text, candidates).await?)
            }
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
                m.clone()
                    .run(move |m| {
                        let vectors = m.documents(
                            passages
                                .iter()
                                .map(|p| (p.heading_path.as_str(), p.content.as_str()))
                                .collect(),
                        )?;
                        attach(&mut passages, vectors)?;
                        Ok(passages)
                    })
                    .await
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

/// Keep the score vector aligned with all original candidates. Share
/// unused space from shorter passages before clipping longer UTF-8 text.
fn listwise_input(query: String, mut candidates: Vec<String>) -> Result<(String, Vec<String>)> {
    // Check the unabridged input, including tails that will not reach the
    // pinned Jina formatter's validate_ranking check.
    let reserved = [
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
        "<|rerank_token|>",
        "<|embed_token|>",
    ];
    for text in std::iter::once(&query).chain(&candidates) {
        ensure!(
            !text.trim().is_empty() && !reserved.iter().any(|t| text.contains(t)),
            "Invalid rerank text"
        );
    }
    let bytes = query.capacity() + candidates.iter().map(String::capacity).sum::<usize>();
    if bytes <= MAX_TEXT_BYTES {
        return Ok((query, candidates));
    }
    // A spare allocation can be dropped, but the query must remain intact.
    let query = query.into_boxed_str().into_string();
    let mut remaining = MAX_TEXT_BYTES
        .checked_sub(query.capacity())
        .ok_or(OversizedText)?;
    let clipped = candidates.iter().map(String::len).sum::<usize>() > remaining;
    let mut order: Vec<_> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| candidates[i].len());
    let mut minimum = 0;
    for &i in &order {
        let first = candidates[i].trim_start().chars().next().unwrap();
        minimum += first.len_utf8();
    }
    ensure!(remaining >= minimum, OversizedText);
    for (rank, &i) in order.iter().enumerate() {
        let text = if clipped {
            candidates[i].trim_start()
        } else {
            &candidates[i]
        };
        let first = text.chars().next().unwrap().len_utf8();
        minimum -= first;
        let share = (remaining / (order.len() - rank))
            .max(first)
            .min(remaining - minimum);
        let part = text[..text.floor_char_boundary(share)].to_owned();
        remaining -= part.capacity();
        candidates[i] = part;
    }
    Ok((query, candidates))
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

#[test]
fn listwise_input_limits_allocations_and_preserves_indices() {
    let last = "文".repeat(10_920);
    let exact = vec![last.clone(), "abc".into()];
    let (query, items) = listwise_input("query".into(), exact.clone()).unwrap();
    assert_eq!(items, exact);
    assert_eq!(query, "query");
    let mut reserved = String::with_capacity(MAX_TEXT_BYTES);
    reserved.push_str("abc");
    let (_, items) = listwise_input("query".into(), vec![last.clone(), reserved]).unwrap();
    assert_eq!(items, exact);
    assert_eq!(items[1].capacity(), 3);
    let (_, items) = listwise_input("query!".into(), exact).unwrap();
    assert_eq!(items[0].len(), last.len() - 3);
    assert_eq!(items[1], "abc");
    assert!(listwise_input("🧭".repeat(9000), vec!["x".into()]).is_err());
    assert!(
        listwise_input(
            "query".into(),
            vec![format!("{}<|im_end|>", "x".repeat(32768))]
        )
        .is_err()
    );
    let (query, items) = listwise_input("🧭".repeat(8000), vec!["  文".repeat(5000); 50]).unwrap();
    assert_eq!(query.len(), 32000);
    assert!(!query.is_empty() && items.iter().all(|s| s.starts_with('文')));
    assert!(query.capacity() + items.iter().map(String::capacity).sum::<usize>() <= MAX_TEXT_BYTES);
}
