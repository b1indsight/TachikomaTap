//! A single shared queue owns all full-runtime calls, including startup and teardown.

mod input;
mod python;

use crate::scheduler::{Priority, Scheduler};
use async_trait::async_trait;
use input::{Budget, REQUEST_BYTES, framed};
use python::Runtime;
use std::path::PathBuf;
use tachikoma_core::models::*;

#[derive(Clone, Copy)]
pub enum Precision {
    Bf16,
    Fp32,
}

/// Local Transformers directories and admission limits for one CPU runtime.
pub struct FullConfig {
    pub embed: PathBuf,
    pub rerank: PathBuf,
    pub instruct: PathBuf,
    /// Include the embedding checkpoint revision. Keep it separate from text demo caches.
    pub model_id: String,
    pub precision: Precision,
    pub memory_bytes: usize,
    /// Operator reservation for activation tensors, decoders and Python overhead.
    pub workspace_bytes: usize,
    pub queue_capacity: usize,
    pub image_tokens: usize,
    pub max_new_tokens: usize,
    pub rerank_tokens: usize,
}

impl FullConfig {
    fn resident_budget(&self) -> Result<usize, ModelError> {
        if self.model_id.trim().is_empty()
            || !(1..=128).contains(&self.queue_capacity)
            || !matches!(self.image_tokens, 70 | 140 | 280 | 560 | 1120)
            || !(1..=1024).contains(&self.max_new_tokens)
            || !(1..=8192).contains(&self.rerank_tokens)
            || self.workspace_bytes < 1024 * 1024 * 1024
        {
            return Err(ModelError::Load(
                "invalid model identity, queue, workspace or token limits".into(),
            ));
        }
        // Space for each accepted payload, including one in flight and text/metadata.
        self.memory_bytes
            .checked_sub(self.workspace_bytes)
            .and_then(|bytes| {
                bytes.checked_sub((REQUEST_BYTES + 1024 * 1024) * (self.queue_capacity + 1))
            })
            .ok_or_else(|| ModelError::Load("insufficient memory for workspace and queue".into()))
    }
}

/// Load once and share via `Arc<dyn ModelRuntime>` across ingestion and retrieval.
/// Supply resolved media alongside each entry in a summary batch. The runtime
/// drops attachment handles before queueing and retains entry IDs for attribution.
pub struct FullModels {
    model_id: String,
    scheduler: Scheduler<Runtime>,
}

impl FullModels {
    /// Resolves only local safetensors packages. Startup failures leave no usable handle.
    pub async fn load(config: FullConfig) -> Result<Self, ModelError> {
        let resident = config.resident_budget()?;
        let model_id = config.model_id.clone();
        let scheduler = Scheduler::start(config.queue_capacity, &crate::MODEL_SLOT, move || {
            Runtime::load(config, resident)
        })
        .await?;
        Ok(Self {
            model_id,
            scheduler,
        })
    }
}

fn validate_vector(vector: Vec<f32>) -> Result<Vec<f32>, ModelError> {
    let norm = vector.iter().map(|x| x * x).sum::<f32>();
    if vector.len() != 768 || !norm.is_finite() || (norm - 1.).abs() > 0.001 {
        return Err(ModelError::Output(
            "expected a finite 768-dimensional unit vector".into(),
        ));
    }
    Ok(vector)
}

fn valid_tags(tags: &[String]) -> bool {
    tags.len() <= 32 && tags.iter().all(|t| !t.trim().is_empty() && t.len() <= 256)
}

// Instruct models may wrap a single JSON value in a Markdown code block.
fn json_body(raw: &str) -> &str {
    raw.trim()
        .strip_prefix("```json\n")
        .and_then(|text| text.strip_suffix("\n```"))
        .unwrap_or(raw)
}

fn parse_summary(raw: &str, batch: &SummarizationBatch) -> Result<DistilledMemory, ModelError> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Summary {
        title: String,
        summary_markdown: String,
        tags: Vec<String>,
    }

    let summary: Summary =
        serde_json::from_str(json_body(raw)).map_err(|e| ModelError::Output(e.to_string()))?;
    if summary.title.trim().is_empty()
        || summary.summary_markdown.trim().is_empty()
        || !valid_tags(&summary.tags)
    {
        return Err(ModelError::Output("invalid summary".into()));
    }
    // Admission verified unique IDs. Copy them from the same immutable snapshot
    // so a large batch never spends completion tokens reproducing UUIDs.
    Ok(DistilledMemory {
        title: summary.title,
        summary_markdown: summary.summary_markdown,
        tags: summary.tags,
        source_entry_ids: batch
            .entries
            .iter()
            .map(|(entry, _)| entry.entry_id)
            .collect(),
    })
}

fn parse_caption(raw: &str) -> Result<MediaDescription, ModelError> {
    let caption: MediaDescription =
        serde_json::from_str(json_body(raw)).map_err(|e| ModelError::Output(e.to_string()))?;
    if caption.caption_markdown.trim().is_empty() || !valid_tags(&caption.extracted_tags) {
        return Err(ModelError::Output("invalid media description".into()));
    }
    Ok(caption)
}

#[async_trait]
impl ModelRuntime for FullModels {
    fn tracked(&self, calls: BlockingCalls) -> Option<std::sync::Arc<dyn ModelRuntime>> {
        Some(std::sync::Arc::new(Self {
            model_id: self.model_id.clone(),
            scheduler: self.scheduler.tracked(calls),
        }))
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    async fn embed_query(&self, input: ModalityInput) -> Result<Vec<f32>, ModelError> {
        Budget::default().document(&input)?;
        self.scheduler
            .run(Priority::Interactive, move |runtime| {
                let (vector, _) = runtime.embed(framed(input, true), None)?;
                validate_vector(vector)
            })
            .await
    }

    async fn embed_documents(
        &self,
        inputs: Vec<ModalityInput>,
        source: DocumentSource,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        if inputs.is_empty() || inputs.len() > MAX_BATCH_ITEMS {
            return Err(ModelError::Invalid("expected 1–32 documents".into()));
        }
        let mut budget = Budget::default();
        budget.container(&inputs)?;
        for input in &inputs {
            budget.document(input)?;
        }
        // Re-enter the queue between documents so queries can overtake bulk ingestion.
        let mut admission = self.scheduler.admit(match source {
            DocumentSource::DirectSave => Priority::Save,
            DocumentSource::Consolidation => Priority::Background,
        })?;
        let mut vectors = Vec::with_capacity(inputs.len());
        // Keep the counters with this batch across dispatches. Other callers
        // can run between documents without sharing or resetting the budget.
        let mut remaining = None;
        for input in inputs {
            let (vector, left) = admission
                .run(move |runtime| runtime.embed(framed(input, false), remaining))
                .await?;
            vectors.push(validate_vector(vector)?);
            remaining = Some(left);
        }
        Ok(vectors)
    }

    fn validate_rerank_text(&self, text: &str) -> Result<(), ModelError> {
        crate::validate_jina_text(text)
    }

    async fn rerank(&self, query: String, candidates: Vec<String>) -> Result<Vec<f64>, ModelError> {
        if candidates.is_empty() || candidates.len() > 125 {
            return Err(ModelError::Invalid("expected 1–125 candidates".into()));
        }
        let mut budget = Budget::default();
        budget.container(&candidates)?;
        for text in std::iter::once(&query).chain(&candidates) {
            self.validate_rerank_text(text)?;
            budget.text(text)?;
            if text.trim().is_empty() {
                return Err(ModelError::Invalid("blank rerank text".into()));
            }
        }
        self.scheduler
            .run(Priority::Interactive, move |runtime| {
                let count = candidates.len();
                let scores = runtime.rerank(query, candidates)?;
                if scores.len() != count || scores.iter().any(|x| !x.is_finite()) {
                    return Err(ModelError::Output("invalid rerank scores".into()));
                }
                Ok(scores)
            })
            .await
    }

    async fn summarize_blackboard(
        &self,
        mut batch: SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError> {
        Budget::default().summary(&batch)?;
        // The model consumes resolved media. Release the handles and their
        // backing allocation before the scheduler captures this private copy.
        for (entry, _) in &mut batch.entries {
            entry.attachments = Vec::new();
        }
        self.scheduler
            .run(Priority::Background, move |runtime| {
                let raw = runtime.summary(&batch)?;
                parse_summary(&raw, &batch)
            })
            .await
    }

    async fn describe_media(
        &self,
        media: ModalityPart,
        context_hint: Option<String>,
        purpose: CaptionPurpose,
    ) -> Result<MediaDescription, ModelError> {
        let mut budget = Budget::default();
        budget.media(&media)?;
        let mut parts = vec![media];
        if let Some(hint) = context_hint {
            budget.text(&hint)?;
            parts.push(ModalityPart::Text(hint));
        }
        let priority = match purpose {
            CaptionPurpose::Query => Priority::Interactive,
            CaptionPurpose::DirectSave => Priority::Save,
        };
        self.scheduler
            .run(priority, move |runtime| {
                parse_caption(&runtime.caption(parts)?)
            })
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_only_populated_source_seconds() {
        let samples = |count, fps| input::video_indices(count, fps).collect::<Vec<_>>();
        assert_eq!(samples(60, 29.97), [0, 30]);
        assert_eq!(samples(91, 29.97), [0, 30, 60, 90]);
        assert_eq!(samples(10, 2.5), [0, 3, 5, 8]);
        assert_eq!(samples(4, 0.6), [0, 1, 2, 3]);
    }

    #[test]
    fn rejects_unbounded_or_malformed_media_before_enqueue() {
        for media in [
            ModalityPart::Image {
                mime_type: "image/gif".into(),
                bytes: vec![1].into(),
            },
            ModalityPart::Image {
                mime_type: "image/png".into(),
                bytes: vec![0; REQUEST_BYTES + 1].into(),
            },
            ModalityPart::Audio {
                sample_rate: 16000,
                channels: 1,
                pcm: vec![0.; 480001].into(),
            },
            ModalityPart::VideoFrames {
                width: 8,
                height: 8,
                fps: 1.,
                frames: vec![vec![0; 192]; 33].into(),
            },
            ModalityPart::VideoFrames {
                width: 8,
                height: 8,
                fps: 2.,
                frames: vec![vec![0; 191]].into(),
            },
        ] {
            assert!(matches!(
                Budget::default().media(&media),
                Err(ModelError::Invalid(_))
            ));
        }
    }

    #[test]
    fn rejects_corrupt_vectors_and_unstructured_generation() {
        for vector in [vec![1.], vec![f32::NAN; 768], vec![0.; 768]] {
            assert!(matches!(
                validate_vector(vector),
                Err(ModelError::Output(_))
            ));
        }
        let raw = r#"{"caption_markdown":"graph","extracted_tags":[]}"#;
        assert!(parse_caption(&format!("```json\n{raw}\n```")).is_ok());
        for invalid in [
            format!("Answer: {raw}"),
            raw.replace("graph", " "),
            raw.replace("[]", "[3]"),
            raw.replace("[]", "[],\"extra\":1"),
        ] {
            assert!(matches!(
                parse_caption(&invalid),
                Err(ModelError::Output(_))
            ));
        }
    }
}
