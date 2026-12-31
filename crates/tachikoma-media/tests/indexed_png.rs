//! Indexed PNGs must be renderable before either media entry point accepts them.

use base64::prelude::*;
use png::BitDepth::{self, Eight, Four, One, Two};
use std::io::Cursor;
use tachikoma_core::media::{AttachmentInput, MediaError, MediaStore};
use tachikoma_media::{LocalMedia, StorageLimits};

const MIME: &str = "image/png";

fn inline(data: &[u8]) -> AttachmentInput {
    AttachmentInput {
        mime_type: MIME.into(),
        base64: Some(BASE64_STANDARD.encode(data)),
        uri: None,
    }
}

/// Two rows, each containing one packed byte followed by one more pixel.
fn indexed(depth: BitDepth, palette_bytes: usize, alpha: usize, rows: [u8; 4]) -> Vec<u8> {
    let mut data = Vec::new();
    let mut encoder = png::Encoder::new(&mut data, 8 / depth as u32 + 1, 2);
    encoder.set_color(png::ColorType::Indexed);
    encoder.set_depth(depth);
    encoder.set_palette(vec![64; palette_bytes]);
    if alpha > 0 {
        encoder.set_trns(vec![0; alpha]);
    }
    let mut writer = encoder.write_header().unwrap();
    writer.write_image_data(&rows).unwrap();
    writer.finish().unwrap();
    data
}

#[tokio::test]
async fn indexed_png_keeps_transparency_and_ignores_row_padding() {
    let root = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(root.path(), StorageLimits::default()).unwrap();
    for depth in [One, Two, Four, Eight] {
        let capacity = 1usize << depth as usize;
        // Ones in unused low bits would index a missing entry if treated as pixels.
        let last = ((capacity - 2) << (8 - depth as usize)) as u8;
        let padding = (u8::MAX as usize >> depth as usize) as u8;
        for data in [
            indexed(depth, 3 * capacity, 0, [255; 4]),
            indexed(depth, 3 * capacity, capacity, [255; 4]),
            indexed(
                depth,
                3 * (capacity - 1),
                1,
                [0, padding, 0, last | padding],
            ),
        ] {
            let batch = store.validate("n", vec![inline(&data)]).await.unwrap();
            assert_eq!(batch.originals()[0].data, data);
            drop(batch);
            let item = store
                .import("n", MIME, Cursor::new(data.clone()))
                .await
                .unwrap();
            assert_eq!(store.read("n", &item, data.len()).await.unwrap(), data);
        }
    }
}

#[tokio::test]
async fn invalid_indexed_png_is_never_published() {
    let root = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(root.path(), StorageLimits::default()).unwrap();
    for depth in [One, Two, Four, Eight] {
        let capacity = 1usize << depth as usize;
        let short = 3 * (capacity - 1);
        let mut missing = indexed(depth, 3, 0, [0; 4]);
        // The encoder requires PLTE. Remove its one-entry chunk after IHDR.
        assert_eq!(&missing[37..41], b"PLTE");
        missing.drain(33..48);
        for (case, data) in [
            ("missing PLTE", missing),
            ("partial RGB", indexed(depth, 4, 0, [0; 4])),
            (
                "too many colors",
                indexed(depth, 3 * (capacity + 1), 0, [0; 4]),
            ),
            (
                "too many alpha values",
                indexed(depth, short, capacity, [0; 4]),
            ),
            ("oversized tRNS", indexed(depth, 3 * capacity, 257, [0; 4])),
            (
                "packed index",
                indexed(depth, short, 0, [(capacity - 1) as u8, 0, 0, 0]),
            ),
            ("last index", indexed(depth, short, 0, [0, 0, 0, 255])),
        ] {
            let validated = store.validate("n", vec![inline(&data)]).await;
            let imported = store.import("n", MIME, Cursor::new(data)).await;
            assert!(
                matches!(validated, Err(MediaError::Unsupported)),
                "validate {case}, {depth:?}"
            );
            assert_eq!(
                imported,
                Err(MediaError::Unsupported),
                "import {case}, {depth:?}"
            );
            assert_eq!(root.path().read_dir().unwrap().count(), 0);
        }
    }
}
