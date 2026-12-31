//! Catalog changes share the transaction and revision guard of the writer.
use anyhow::{Result, ensure};
use tachikoma_core::{Passage, media::Layout};
use tokio_postgres::Transaction;

/// Acquire conflicting uniqueness locks in digest order across documents.
/// A subsequent statement in READ COMMITTED can also see a concurrent winner.
pub(super) async fn register(
    tx: &Transaction<'_>,
    namespace: &str,
    passages: &[Passage],
) -> Result<()> {
    let mut originals: Vec<_> = passages
        .iter()
        .filter_map(|p| p.original.as_ref())
        .collect();
    originals.sort_by_key(|o| o.attachment.uri());
    for original in originals {
        let handle = &original.attachment;
        ensure!(handle.belongs_to(namespace), "Foreign media handle");
        let (_, hash) = handle
            .uri()
            .rsplit_once('-')
            .ok_or_else(|| anyhow::anyhow!("Invalid media URI"))?;
        let (dimensions, duration) = match original.layout {
            Layout::Image { width, height, .. } => (Some((width, height)), None),
            Layout::Video {
                width,
                height,
                fps,
                frames,
            } => (
                Some((width, height)),
                Some((frames as f64 * 1000. / fps as f64).round() as i32),
            ),
            Layout::Audio {
                samples,
                channels,
                rate,
            } => (
                None,
                Some((samples * 1000 / (channels as usize * rate as usize)) as i32),
            ),
        };
        tx.execute(
            "INSERT INTO media_assets
            (namespace,sha256,storage_uri,modality,mime_type,byte_size,width,height,duration_ms)
            VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
            ON CONFLICT(namespace,sha256) DO NOTHING",
            &[
                &namespace,
                &hash,
                &handle.uri(),
                &original.layout.modality(),
                &handle.mime_type(),
                &(handle.bytes() as i64),
                &dimensions.map(|d| d.0 as i32),
                &dimensions.map(|d| d.1 as i32),
                &duration,
            ],
        )
        .await?;
    }
    Ok(())
}
