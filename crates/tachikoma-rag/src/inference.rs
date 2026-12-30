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

/// Runtime requests clone both strings into compact buffers.
pub(super) fn passage_bytes(heading: &str, body_bytes: usize) -> usize {
    heading.len() + body_bytes
}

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
    Runtime(
        Arc<dyn ModelRuntime>,
        Option<Arc<dyn tachikoma_core::media::ModelMedia>>,
    ),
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
            Self::Runtime(m, _) => m.model_id(),
        }
    }

    pub async fn query(self, text: String, parts: Vec<ModalityPart>) -> Result<Vec<f32>> {
        match self {
            Self::Text(m) => m.run(move |m| m.query(&text)).await,
            Self::Runtime(m, _) => Ok(m
                .embed_query(ModalityInput {
                    title: None,
                    parts: if parts.is_empty() {
                        vec![ModalityPart::Text(text)]
                    } else {
                        parts
                    },
                })
                .await?),
        }
    }

    pub async fn rerank(self, text: String, candidates: Vec<&str>) -> Result<Vec<f64>> {
        match self {
            Self::Text(m) => {
                let candidates: Vec<_> = candidates.into_iter().map(str::to_owned).collect();
                m.run(move |m| m.rerank(&text, candidates.iter().map(String::as_str).collect()))
                    .await
            }
            Self::Runtime(m, _) => {
                m.validate_rerank_text(&text)?;
                for candidate in &candidates {
                    m.validate_rerank_text(candidate)?;
                }
                let (text, candidates) = listwise_input(text, &candidates)?;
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
            Self::Runtime(m, _) => {
                let mut remaining = passages.as_mut_slice();
                while !remaining.is_empty() {
                    let count = batch_size(
                        0,
                        remaining
                            .iter()
                            .map(|p| passage_bytes(&p.heading_path, p.content.len())),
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
fn listwise_input(query: String, candidates: &[&str]) -> Result<(String, Vec<String>)> {
    // Keep the query intact. Only compact, bounded copies cross the queue.
    ensure!(!query.trim().is_empty(), "Blank rerank query");
    let query = query.into_boxed_str().into_string();
    let mut remaining = MAX_TEXT_BYTES
        .checked_sub(query.capacity())
        .ok_or(OversizedText)?;
    let clipped = candidates.iter().map(|s| s.len()).sum::<usize>() > remaining;
    let mut minimum = 0;
    let mut order = Vec::with_capacity(candidates.len());
    for (index, &raw) in candidates.iter().enumerate() {
        let trimmed = raw.trim_start();
        ensure!(!trimmed.is_empty(), "Blank rerank candidate");
        let text = if clipped { trimmed } else { raw };
        let first = text.chars().next().unwrap().len_utf8();
        minimum += first;
        order.push((index, text, first));
    }
    ensure!(remaining >= minimum, OversizedText);
    order.sort_by_key(|(_, text, _)| text.len());
    let mut excerpts = vec![String::new(); candidates.len()];
    for (rank, (index, text, first)) in order.into_iter().enumerate() {
        minimum -= first;
        let share = (remaining / (candidates.len() - rank))
            .max(first)
            .min(remaining - minimum);
        let part = text[..text.floor_char_boundary(share)].to_owned();
        remaining -= part.capacity();
        excerpts[index] = part;
    }
    Ok((query, excerpts))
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
    let exact = [last.as_str(), "abc"];
    let (query, items) = listwise_input("query".into(), &exact).unwrap();
    assert_eq!(items, exact);
    assert_eq!(query, "query");
    let mut reserved = String::with_capacity(MAX_TEXT_BYTES);
    reserved.push_str("abc");
    let (_, items) = listwise_input("query".into(), &[&last, &reserved]).unwrap();
    assert_eq!(items, exact);
    assert_eq!(items[1].capacity(), 3);
    let (_, items) = listwise_input("query!".into(), &exact).unwrap();
    assert_eq!(items[0].len(), last.len() - 3);
    assert_eq!(items[1], "abc");
    assert!(listwise_input("🧭".repeat(9000), &["x"]).is_err());
    let body = "  文".repeat(5000);
    let (query, items) = listwise_input("🧭".repeat(8000), &[body.as_str(); 50]).unwrap();
    assert_eq!(query.len(), 32000);
    assert!(!query.is_empty() && items.iter().all(|s| s.starts_with('文')));
    assert!(query.capacity() + items.iter().map(String::capacity).sum::<usize>() <= MAX_TEXT_BYTES);
}

#[test]
fn leading_whitespace_cannot_reduce_another_candidates_share() {
    let evidence = "证".repeat(6800);
    let padded = format!("{}🧭", "　".repeat(7400));
    for items in [
        [evidence.as_str(), padded.as_str()],
        [padded.as_str(), evidence.as_str()],
    ] {
        let (_, actual) = listwise_input("literal".into(), &items).unwrap();
        for (before, after) in items.iter().zip(actual) {
            assert_eq!(after, before.trim_start());
        }
    }
}
