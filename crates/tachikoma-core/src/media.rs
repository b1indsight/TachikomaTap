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
#[derive(Debug, PartialEq, Eq)]
pub enum MediaError {
    InvalidInput,
    Unsupported,
    TooLarge { limit: &'static str, max: usize },
    Storage,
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
    pub attachment: Attachment,
    pub data: Vec<u8>,
}

/// A batch is tied to the validating store. Drop to discard unpublished inputs.
#[async_trait]
pub trait ValidatedBatch: Send {
    fn originals(&self) -> &[ValidatedMedia];
    async fn publish(self: Box<Self>) -> Result<Vec<Attachment>, MediaError>;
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
pub trait ModelMedia: MediaStore {
    async fn resolve(
        &self,
        namespace: &str,
        attachment: &Attachment,
    ) -> Result<crate::models::ModalityPart, MediaError>;
}
