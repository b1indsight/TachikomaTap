//! Owned inputs for bounded asynchronous inference. Resolve assets before submission.
//! The synchronous text evaluation contracts remain at the crate root.

use crate::Entry;
use async_trait::async_trait;
use serde::Deserialize;
use std::sync::Arc;
use tokio::sync::OwnedSemaphorePermit;
use uuid::Uuid;

/// Shared admission limits for each summary or document embedding call.
pub const MAX_BATCH_ITEMS: usize = 32;
pub const MAX_TEXT_BYTES: usize = 32_768;

impl Entry {
    /// Charge the allocation retained by each textual field, including spare capacity.
    pub fn summary_text_bytes(&self) -> usize {
        [&self.topic, &self.key, &self.agent_id, &self.content]
            .into_iter()
            .chain(&self.tags)
            .map(String::capacity)
            .sum()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    /// The complete formatted request exceeds the model's context.
    #[error("model context exceeded: {0}")]
    ContextLimit(String),
    #[error("invalid model input: {0}")]
    Invalid(String),
    #[error("model initialization failed: {0}")]
    Load(String),
    #[error("inference resources busy")]
    Busy,
    #[error("inference worker unavailable")]
    Worker,
    #[error("inference failed: {0}")]
    Inference(String),
    #[error("invalid model output: {0}")]
    Output(String),
}

/// Which workflow owns a batch of documents.
#[derive(Clone, Copy, Debug)]
pub enum DocumentSource {
    DirectSave,
    Consolidation,
}

/// Captions may serve a live search or a direct save.
#[derive(Clone, Copy, Debug)]
pub enum CaptionPurpose {
    Query,
    DirectSave,
}

/// Captioning and embedding share immutable input. A transient query keeps
/// its batch permit until the final caller or scheduled worker drops it.
#[derive(Clone, Debug)]
pub struct MediaBuffer<T> {
    data: Arc<Vec<T>>,
    _permit: Option<Arc<OwnedSemaphorePermit>>,
}

impl<T> MediaBuffer<T> {
    pub fn new(data: Vec<T>, permit: Option<Arc<OwnedSemaphorePermit>>) -> Self {
        Self {
            data: Arc::new(data),
            _permit: permit,
        }
    }
}

impl<T> From<Vec<T>> for MediaBuffer<T> {
    fn from(data: Vec<T>) -> Self {
        Self::new(data, None)
    }
}

impl<T> std::ops::Deref for MediaBuffer<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

#[derive(Clone, Debug)]
pub enum ModalityPart {
    Text(String),
    /// One JPEG, PNG or WebP file.
    Image {
        mime_type: String,
        bytes: MediaBuffer<u8>,
    },
    /// Interleaved, normalized mono or stereo samples at 16–48 kHz.
    Audio {
        sample_rate: u32,
        channels: u8,
        pcm: MediaBuffer<f32>,
    },
    /// Consecutive RGB8 frames with a common size and source frame rate.
    VideoFrames {
        width: u32,
        height: u32,
        fps: f32,
        frames: MediaBuffer<Vec<u8>>,
    },
}

#[derive(Debug)]
pub struct ModalityInput {
    /// Used only for pure text documents.
    pub title: Option<String>,
    pub parts: Vec<ModalityPart>,
}

/// Each live snapshot travels with its own resolved attachments.
pub struct SummarizationBatch {
    pub namespace: String,
    pub session_id: String,
    pub entries: Vec<(Entry, Vec<ModalityPart>)>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistilledMemory {
    pub title: String,
    pub summary_markdown: String,
    pub tags: Vec<String>,
    pub source_entry_ids: Vec<Uuid>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaDescription {
    pub caption_markdown: String,
    pub extracted_tags: Vec<String>,
}

/// A daemon waits for the last native work guard after stopping submissions.
/// A guard belongs to the work itself, including unwinding and model teardown.
#[derive(Clone)]
pub struct BlockingCalls(tokio::sync::watch::Sender<()>);

impl Default for BlockingCalls {
    fn default() -> Self {
        Self(tokio::sync::watch::Sender::new(()))
    }
}

impl BlockingCalls {
    pub fn track(&self) -> tokio::sync::watch::Receiver<()> {
        self.0.subscribe()
    }
    pub async fn drained(&self) {
        self.0.closed().await;
    }
}

/// Share one runtime across clients. Retry policy belongs to the owning job.
#[async_trait]
pub trait ModelRuntime: Send + Sync {
    /// Native schedulers return a view of the same runtime whose work outlives
    /// dropped futures. Purely asynchronous implementations need no view.
    fn tracked(&self, _calls: BlockingCalls) -> Option<std::sync::Arc<dyn ModelRuntime>> {
        None
    }

    /// Stable vector-space identity for persistence and retrieval.
    fn model_id(&self) -> &str;
    async fn embed_query(&self, input: ModalityInput) -> Result<Vec<f32>, ModelError>;
    /// Return one normalized 768-vector per input in caller order.
    async fn embed_documents(
        &self,
        inputs: Vec<ModalityInput>,
        source: DocumentSource,
    ) -> Result<Vec<Vec<f32>>, ModelError>;
    /// Inspect each complete query and candidate by reference before the
    /// caller budgets excerpts. Implementations own any format restrictions.
    fn validate_rerank_text(&self, _text: &str) -> Result<(), ModelError> {
        Ok(())
    }

    /// Return scores in candidate order. Supply text or resolved captions only.
    async fn rerank(&self, query: String, candidates: Vec<String>) -> Result<Vec<f64>, ModelError>;
    async fn summarize_blackboard(
        &self,
        batch: SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError>;
    /// Specify the caller workflow. The runtime owns dispatch order.
    async fn describe_media(
        &self,
        media: ModalityPart,
        context_hint: Option<String>,
        purpose: CaptionPurpose,
    ) -> Result<MediaDescription, ModelError>;
}
