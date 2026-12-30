//! Local validation and content-addressed storage for original media.

mod formats;
mod png_metadata;
mod storage;

use async_trait::async_trait;
use base64::prelude::*;
use std::{fs::File, io::Read, path::Path, sync::Arc};
use tachikoma_core::media::{
    Attachment, AttachmentInput, DocumentBatch, MAX_ATTACHMENTS, MAX_BATCH_BYTES, MAX_BLOB_BYTES,
    MediaBudget,
    MediaError::{self, Busy, InvalidInput, Storage, Unsupported},
    MediaStore, ModelBatch, Original, PNG_METADATA_BYTES, ValidatedBatch, ValidatedMedia,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

type Result<T> = std::result::Result<T, MediaError>;
pub const INLINE_BYTES: usize = 128 << 10;

/// Directory-wide ceilings shared by all namespaces.
#[derive(Clone, Copy)]
pub struct StorageLimits {
    pub files: usize,
    pub bytes: usize,
}

impl Default for StorageLimits {
    fn default() -> Self {
        Self {
            files: 8192,
            bytes: 1 << 30,
        }
    }
}

/// Share one adapter across daemon callers. Each accepted batch holds a
/// worker permit through publication, including after async cancellation.
#[derive(Clone)]
pub struct LocalMedia {
    root: Arc<Directory>,
    limits: StorageLimits,
    workers: Arc<Semaphore>,
}

// A file descriptor alone does not prevent unlinking its directory.
struct Directory {
    file: File,
    _temporary: Option<Arc<tempfile::TempDir>>,
}

struct Batch {
    store: LocalMedia,
    namespace: String,
    originals: Vec<ValidatedMedia>,
    _permit: OwnedSemaphorePermit,
}

impl Batch {
    fn publish_all(&self) -> Result<()> {
        storage::publish(
            &self.store.root.file,
            &self.namespace,
            self.store.limits,
            &self.originals,
        )
    }
}

#[async_trait]
impl ValidatedBatch for Batch {
    fn originals(&self) -> &[ValidatedMedia] {
        &self.originals
    }

    async fn publish(self: Box<Self>) -> Result<Vec<Attachment>> {
        blocking(move || {
            self.publish_all()?;
            Ok(self.originals.into_iter().map(|m| m.attachment).collect())
        })
        .await
    }
}

// Only validate_documents can turn a private, immutable batch into a
// publication capability. Queries never acquire this capability.
struct Documents(Batch);

impl DocumentBatch for Documents {
    fn publish_documents(self: Box<Self>) -> Result<Vec<Original>> {
        self.0.publish_all()?;
        Ok(self
            .0
            .originals
            .into_iter()
            .map(|item| Original {
                attachment: item.attachment,
                layout: item.layout,
            })
            .collect())
    }
}

#[async_trait]
impl ModelBatch for Batch {
    fn originals(&self) -> &[ValidatedMedia] {
        &self.originals
    }

    async fn into_query(self: Box<Self>) -> Result<Vec<tachikoma_core::models::ModalityPart>> {
        blocking(move || {
            preflight(&self.originals)?;
            let permit = Arc::new(self._permit);
            self.originals
                .into_iter()
                .map(|item| {
                    formats::validated_part(
                        item.attachment.mime_type(),
                        item.data,
                        Some(permit.clone()),
                    )
                })
                .collect()
        })
        .await
    }
}

/// Preflight one complete encoder request before allocating PCM or RGB.
fn preflight(items: &[ValidatedMedia]) -> Result<()> {
    let mut budget = MediaBudget::default();
    for item in items {
        budget.original(item)?;
    }
    Ok(())
}

async fn blocking<T: Send + 'static>(
    work: impl FnOnce() -> Result<T> + Send + 'static,
) -> Result<T> {
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|_| Storage)?
}

fn checked(
    namespace: &str,
    mime: &'static str,
    data: Vec<u8>,
    png_limit: usize,
) -> Result<ValidatedMedia> {
    let layout = formats::validate(mime, &data, png_limit)?;
    let data = data.into_boxed_slice().into_vec();
    let attachment =
        Attachment::validated(namespace, mime, storage::uri(namespace, &data), data.len());
    Ok(ValidatedMedia {
        attachment,
        data,
        layout,
    })
}

impl LocalMedia {
    /// Open an existing private, operator-owned directory at startup.
    pub fn open(root: impl AsRef<Path>, limits: StorageLimits) -> std::io::Result<Self> {
        Ok(Self::new(storage::open(root.as_ref())?, None, limits))
    }

    /// Keep the temporary directory alive through the last batch or blocking
    /// operation, even when its caller has already dropped the request.
    pub fn open_temporary(
        directory: Arc<tempfile::TempDir>,
        limits: StorageLimits,
    ) -> std::io::Result<Self> {
        let file = storage::open(directory.path())?;
        Ok(Self::new(file, Some(directory), limits))
    }

    fn new(file: File, temporary: Option<Arc<tempfile::TempDir>>, limits: StorageLimits) -> Self {
        Self {
            root: Arc::new(Directory {
                file,
                _temporary: temporary,
            }),
            limits,
            workers: Arc::new(Semaphore::new(2)),
        }
    }

    /// Probe this open directory under the same lock as quota admission.
    /// Call from a blocking worker during startup, before serving clients.
    pub fn check_writable(&self) -> std::io::Result<()> {
        storage::check_writable(&self.root.file)
    }

    fn permit(&self) -> Result<OwnedSemaphorePermit> {
        self.workers.clone().try_acquire_owned().map_err(|_| Busy)
    }

    fn batch(&self, namespace: &str, count: usize) -> Result<Batch> {
        MediaError::check("attachments", count, MAX_ATTACHMENTS)?;
        if namespace.trim().is_empty() {
            return Err(InvalidInput);
        }
        Ok(Batch {
            store: self.clone(),
            namespace: namespace.into(),
            originals: Vec::new(),
            _permit: self.permit()?,
        })
    }

    /// Keep one permit through verification and conversion, even if the
    /// caller drops its future while the blocking worker is still running.
    async fn with_original<T: Send + 'static>(
        &self,
        namespace: &str,
        attachment: &Attachment,
        max_bytes: usize,
        convert: impl FnOnce(Vec<u8>) -> Result<T> + Send + 'static,
    ) -> Result<T> {
        if !attachment.belongs_to(namespace) {
            return Err(InvalidInput);
        }
        MediaError::check(
            "blob_bytes",
            attachment.bytes(),
            max_bytes.min(MAX_BLOB_BYTES),
        )?;
        let permit = self.permit()?;
        let root = self.root.clone();
        let namespace = namespace.to_owned();
        let attachment = attachment.clone();
        blocking(move || {
            let _permit = permit;
            let data = storage::read(&root.file, &namespace, attachment.uri(), max_bytes)?;
            if data.len() != attachment.bytes() {
                return Err(Storage);
            }
            convert(data)
        })
        .await
    }

    /// Import a trusted local stream (for example stdin) above the inline cap.
    /// The caller supplies bytes, never a path received over MCP.
    pub async fn import(
        &self,
        namespace: &str,
        mime: &str,
        reader: impl Read + Send + 'static,
    ) -> Result<Attachment> {
        let mut batch = self.batch(namespace, 1)?;
        let mime = formats::mime(mime)?;
        let batch = blocking(move || {
            let data = storage::bounded(reader, MAX_BLOB_BYTES)?;
            batch.originals.push(checked(
                &batch.namespace,
                mime,
                data,
                formats::PNG_DECODE_BYTES,
            )?);
            Ok(batch)
        })
        .await?;
        Ok(Box::new(batch).publish().await?.remove(0))
    }

    async fn validate_batch(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
        png_limit: usize,
    ) -> Result<Box<Batch>> {
        let batch = self.batch(namespace, inputs.len())?;
        blocking(move || batch.validate(inputs, png_limit).map(Box::new)).await
    }
}

impl Batch {
    fn validate(mut self, inputs: Vec<AttachmentInput>, png_limit: usize) -> Result<Self> {
        let mut total = 0;
        for input in inputs {
            let mime = formats::mime(&input.mime_type)?;
            let data = match (input.base64, input.uri) {
                (Some(encoded), None) => {
                    if encoded.len() > INLINE_BYTES.div_ceil(3) * 4 {
                        return Err(MediaError::TooLarge {
                            limit: "inline_bytes",
                            max: INLINE_BYTES,
                        });
                    }
                    let data = BASE64_STANDARD.decode(encoded).map_err(|_| Unsupported)?;
                    MediaError::check("inline_bytes", data.len(), INLINE_BYTES)?;
                    data
                }
                (None, Some(uri)) => storage::read(
                    &self.store.root.file,
                    &self.namespace,
                    &uri,
                    MAX_BATCH_BYTES - total,
                )
                .map_err(|error| match error {
                    MediaError::TooLarge { .. } if total > 0 => MediaError::TooLarge {
                        limit: "batch_bytes",
                        max: MAX_BATCH_BYTES,
                    },
                    other => other,
                })?,
                _ => return Err(InvalidInput),
            };
            total += data.len();
            MediaError::check("batch_bytes", total, MAX_BATCH_BYTES)?;
            self.originals
                .push(checked(&self.namespace, mime, data, png_limit)?);
        }
        Ok(self)
    }
}

#[async_trait]
impl MediaStore for LocalMedia {
    async fn validate(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ValidatedBatch>> {
        Ok(self
            .validate_batch(namespace, inputs, formats::PNG_DECODE_BYTES)
            .await?)
    }

    async fn read(
        &self,
        namespace: &str,
        attachment: &Attachment,
        max_bytes: usize,
    ) -> Result<Vec<u8>> {
        self.with_original(namespace, attachment, max_bytes, Ok)
            .await
    }
}

#[async_trait]
impl tachikoma_core::media::ModelMedia for LocalMedia {
    fn validate_documents(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn DocumentBatch>> {
        let batch = self
            .batch(namespace, inputs.len())?
            .validate(inputs, PNG_METADATA_BYTES)?;
        for item in &batch.originals {
            MediaBudget::default().original(item)?;
        }
        Ok(Box::new(Documents(batch)))
    }

    async fn validate_model(
        &self,
        namespace: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ModelBatch>> {
        Ok(self
            .validate_batch(namespace, inputs, PNG_METADATA_BYTES)
            .await?)
    }
}

#[async_trait]
impl tachikoma_core::media::MediaResolver for LocalMedia {
    async fn resolve(
        &self,
        namespace: &str,
        attachment: &Attachment,
    ) -> Result<tachikoma_core::models::ModalityPart> {
        let mime = formats::mime(attachment.mime_type())?;
        self.with_original(namespace, attachment, MAX_BLOB_BYTES, move |data| {
            if mime.starts_with("image/") {
                formats::validate(mime, &data, PNG_METADATA_BYTES)?;
            }
            formats::validated_part(mime, data.into_boxed_slice().into_vec(), None)
        })
        .await
    }
}
