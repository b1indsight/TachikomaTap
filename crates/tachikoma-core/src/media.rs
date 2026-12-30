//! Model-independent original media shared by live notes and workers.

use async_trait::async_trait;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const MAX_ATTACHMENTS: usize = 4;
pub const MAX_BLOB_BYTES: usize = 32 << 20;
pub const MAX_BATCH_BYTES: usize = 32 << 20;

/// Wire input. Supply exactly one of standard padded base64 or a local blob URI.
#[derive(Debug, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AttachmentInput {
    pub mime_type: String,
    pub base64: Option<String>,
    pub uri: Option<String>,
}

/// Immutable handle issued by a trusted media adapter after validation.
/// Never deserialize this type from caller input.
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Attachment {
    #[serde(skip)]
    namespace: Box<str>,
    mime_type: &'static str,
    uri: Box<str>,
    bytes: usize,
}

impl Attachment {
    /// For storage implementations. Bind the validated original to its namespace.
    pub fn validated(namespace: &str, mime_type: &'static str, uri: String, bytes: usize) -> Self {
        Self {
            namespace: namespace.into(),
            mime_type,
            uri: uri.into(),
            bytes,
        }
    }

    pub fn mime_type(&self) -> &'static str {
        self.mime_type
    }

    pub fn uri(&self) -> &str {
        &self.uri
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn belongs_to(&self, namespace: &str) -> bool {
        &*self.namespace == namespace
    }

    /// Charge the descriptor and both allocations to each live copy.
    pub fn resident_bytes(&self) -> usize {
        size_of::<Self>() + self.uri.len() + self.namespace.len()
    }
}

/// Media errors expose the failed limit without leaking paths or original bytes.
#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum MediaError {
    #[error("Invalid media input")]
    InvalidInput,
    #[error("Unsupported media")]
    Unsupported,
    #[error("Media exceeds {limit} limit of {max}")]
    TooLarge { limit: &'static str, max: usize },
    #[error("Media storage error")]
    Storage,
    #[error("Busy media worker")]
    Busy,
}

impl MediaError {
    pub fn check(limit: &'static str, actual: usize, max: usize) -> Result<(), Self> {
        if actual > max {
            Err(Self::TooLarge { limit, max })
        } else {
            Ok(())
        }
    }
}

/// A validated original. Query callers can inspect bytes without publishing.
pub struct ValidatedMedia {
    pub layout: Layout,
    pub attachment: Attachment,
    pub data: Vec<u8>,
}

/// A batch is tied to the validating store. Drop to discard unpublished inputs.
#[async_trait]
pub trait ValidatedBatch: Send {
    fn originals(&self) -> &[ValidatedMedia];
    async fn publish(self: Box<Self>) -> Result<Vec<Attachment>, MediaError>;
}

/// A document batch has passed the native budget for each original.
/// Retain the validated bytes and permit until publication or drop.
pub trait DocumentBatch: Send {
    /// Consume the checked batch on the caller's blocking worker.
    fn publish_documents(self: Box<Self>) -> Result<Vec<Original>, MediaError>;
}

/// Query inputs share one aggregate model budget.
#[async_trait]
pub trait ModelBatch: Send {
    /// Inspect the validated modalities without gaining publication rights.
    fn originals(&self) -> &[ValidatedMedia];
    /// Check the combined model budget and convert transient query bytes without creating a persistent handle.
    async fn into_query(self: Box<Self>) -> Result<Vec<crate::models::ModalityPart>, MediaError>;
}

/// Validate the whole batch before publishing any originals. Reads enforce
/// both the supplied bound and the store ceiling, and verify content identity.
#[async_trait]
pub trait MediaStore: Send + Sync {
    async fn validate(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ValidatedBatch>, MediaError>;
    async fn read(
        &self,
        namespace: &str,
        attachment: &Attachment,
        max_bytes: usize,
    ) -> Result<Vec<u8>, MediaError>;
}

/// Resolve a verified original to the runtime's encoded image, PCM or RGB input.
#[async_trait]
pub trait MediaResolver: Send + Sync {
    async fn resolve(
        &self,
        namespace: &str,
        attachment: &Attachment,
    ) -> Result<crate::models::ModalityPart, MediaError>;
}

/// Full runtimes must also check incoming originals before model admission.
#[async_trait]
pub trait ModelMedia: MediaStore + MediaResolver {
    /// Run on the writer's blocking pool. Do not publish any original here.
    fn validate_documents(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn DocumentBatch>, MediaError>;

    /// Validate transient query inputs before conversion and aggregate checks.
    async fn validate_model(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ModelBatch>, MediaError>;
}

/// Decoded geometry from the validated container. Save encodes each original
/// separately, while a query must fit all its parts into one model request.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    Image {
        metadata_bytes: usize,
        width: u32,
        height: u32,
    },
    Audio {
        rate: u32,
        channels: u8,
        samples: usize,
    },
    Video {
        width: u32,
        height: u32,
        fps: f32,
        frames: usize,
    },
}

pub const PNG_METADATA_BYTES: usize = 1 << 20;
pub const REQUEST_BYTES: usize = 16 * 1024 * 1024;

/// Select the first frame in each populated second of the source timeline.
pub fn video_indices(frames: usize, fps: f32) -> impl Iterator<Item = usize> {
    let second = move |i: usize| (i as f32 / fps) as usize;
    (0..frames).filter(move |&i| i == 0 || second(i) != second(i - 1))
}

/// Shared by original preflight and runtime admission. The latter charges
/// actual allocation capacities, including spare space from native callers.
#[derive(Default)]
pub struct MediaBudget {
    bytes: usize,
    frames: usize,
    pixels: usize,
    image_metadata: usize,
    audio: Vec<(u128, u128)>,
}

impl MediaBudget {
    pub fn bytes(&mut self, size: usize) -> Result<(), MediaError> {
        self.bytes += size;
        MediaError::check("model_bytes", self.bytes, REQUEST_BYTES)
    }

    pub fn audio(&mut self, samples: usize, rate: u32, channels: u8) -> Result<(), MediaError> {
        let rate = rate as usize;
        let channels = channels as usize;
        if !(16000..=48000).contains(&rate)
            || !(1..=2).contains(&channels)
            || !samples.is_multiple_of(channels)
            || samples / channels < rate.div_ceil(100)
        {
            return Err(MediaError::Unsupported);
        }
        let frames = samples / channels;
        MediaError::check("model_audio_seconds", frames.div_ceil(rate), 30)?;
        // Feature extraction pads all clips to the longest in the request.
        MediaError::check("audio_clips", self.audio.len() + 1, 8)?;
        self.audio.push((frames as u128, rate as u128));
        // Fractional ticks are bounded by 8 * 48000^8, which fits u128.
        let ticks_per_second: u128 = self.audio.iter().map(|&(_, rate)| rate).product();
        let mut seconds = 0;
        let mut ticks = 0;
        for &(frames, rate) in &self.audio {
            seconds += frames / rate;
            ticks += (frames % rate) * (ticks_per_second / rate);
        }
        MediaError::check(
            "batch_audio_seconds",
            (seconds + ticks.div_ceil(ticks_per_second)) as usize,
            60,
        )
    }

    pub fn video(
        &mut self,
        width: u32,
        height: u32,
        fps: f32,
        frames: usize,
    ) -> Result<(), MediaError> {
        if !(8..=8192).contains(&width)
            || !(8..=8192).contains(&height)
            || !(0.1..=120.).contains(&fps)
            || frames == 0
        {
            return Err(MediaError::Unsupported);
        }
        MediaError::check("video_frames", frames, 256)?;
        self.frames += video_indices(frames, fps).count();
        MediaError::check("sampled_video_frames", self.frames, 32)
    }

    /// Compute the exact size of compact PCM, RGB or encoded image buffers.
    pub fn original(&mut self, item: &ValidatedMedia) -> Result<(), MediaError> {
        let size = match item.layout {
            Layout::Image {
                width,
                height,
                metadata_bytes,
            } => {
                self.image_metadata += metadata_bytes;
                MediaError::check("png_metadata", self.image_metadata, PNG_METADATA_BYTES)?;
                self.pixels += (width * height) as usize;
                MediaError::check("model_pixels", self.pixels, 16_000_000)?;
                item.data.len() + item.attachment.mime_type().len()
            }
            Layout::Audio {
                rate,
                channels,
                samples,
            } => {
                self.audio(samples, rate, channels)?;
                samples * size_of::<f32>()
            }
            Layout::Video {
                width,
                height,
                fps,
                frames,
            } => {
                self.video(width, height, fps, frames)?;
                (width * height * 3) as usize * frames
            }
        };
        self.bytes(size)
    }
}

/// Read-only result joined from committed assets, never an input handle.
#[derive(Debug, Serialize, Deserialize)]
pub struct Reference {
    pub mime_type: String,
    pub uri: String,
    pub bytes: usize,
}

/// Trusted association carried with a prepared media passage.
#[derive(Debug, Serialize)]
pub struct Original {
    #[serde(flatten)]
    pub attachment: Attachment,
    #[serde(skip)]
    pub layout: Layout,
}

impl Layout {
    pub fn modality(&self) -> &'static str {
        match self {
            Layout::Image { .. } => "image",
            Layout::Audio { .. } => "audio",
            Layout::Video { .. } => "video",
        }
    }
}
