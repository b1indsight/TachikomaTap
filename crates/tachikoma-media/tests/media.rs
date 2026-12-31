use base64::prelude::*;
use image::{DynamicImage, ImageFormat};
use std::{fs, io::Cursor, os::unix::fs::symlink};
use tachikoma_core::media::{
    AttachmentInput, MAX_BLOB_BYTES,
    MediaError::{self, *},
    MediaResolver, MediaStore, ModelMedia,
};
use tachikoma_media::{INLINE_BYTES, LocalMedia, StorageLimits};

fn inline(mime: &str, data: &[u8]) -> AttachmentInput {
    AttachmentInput {
        mime_type: mime.into(),
        base64: Some(BASE64_STANDARD.encode(data)),
        uri: None,
    }
}

fn reference(mime: &str, uri: &str) -> AttachmentInput {
    AttachmentInput {
        mime_type: mime.into(),
        base64: None,
        uri: Some(uri.into()),
    }
}

fn video(frames: usize) -> Vec<u8> {
    let mut data = b"YUV4MPEG2 W2 H2 F25:1 Ip A1:1 C420jpeg\n".to_vec();
    data.extend(b"FRAME\nabcdef".repeat(frames));
    data
}

fn wav(bytes: usize) -> Vec<u8> {
    let mut data = b"RIFF".to_vec();
    data.extend((bytes as u32 + 36).to_le_bytes());
    data.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    data.extend(8000u32.to_le_bytes());
    data.extend(16000u32.to_le_bytes());
    data.extend(b"\x02\0\x10\0data");
    data.extend((bytes as u32).to_le_bytes());
    data.resize(bytes + 44, 0);
    data
}

const VIDEO: &str = "video/x-yuv4mpeg";

#[tokio::test]
async fn original_formats_and_corrupt_payloads() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut examples = vec![(VIDEO, video(120)), ("audio/wav", wav(INLINE_BYTES - 44))];
    for (mime, format) in [
        ("image/jpeg", ImageFormat::Jpeg),
        ("image/png", ImageFormat::Png),
        ("image/webp", ImageFormat::WebP),
    ] {
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::new_rgb8(32, 32)
            .write_to(&mut buf, format)
            .unwrap();
        examples.push((mime, buf.into_inner()));
    }
    for (mime, mut data) in examples {
        let batch = store
            .validate("team", vec![inline(mime, &data)])
            .await
            .unwrap();
        assert_eq!(batch.originals()[0].data, data);
        let published = batch.publish().await.unwrap();
        let handle = &published[0];
        assert_eq!(store.read("team", handle, data.len()).await.unwrap(), data);
        assert!(matches!(
            store.read("team", handle, data.len() - 1).await,
            Err(TooLarge {
                limit: "blob_bytes",
                ..
            })
        ));
        assert_eq!(
            store.read("foreign", handle, data.len()).await,
            Err(InvalidInput)
        );
        data.pop();
        assert!(matches!(
            store.validate("team", vec![inline(mime, &data)]).await,
            Err(Unsupported)
        ));
    }
}

#[tokio::test]
async fn limits_before_publication() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut png = Cursor::new(Vec::new());
    DynamicImage::new_luma8(4096, 2049)
        .write_to(&mut png, ImageFormat::Png)
        .unwrap();
    for (mime, data, limit) in [
        ("image/png", png.into_inner(), "pixels"),
        (VIDEO, video(121), "video_frames"),
        ("audio/wav", wav(INLINE_BYTES - 42), "inline_bytes"),
    ] {
        assert!(
            matches!(store.validate("team",vec![inline(VIDEO,&video(1)),inline(mime,&data)]).await,Err(TooLarge{limit:l,..}) if l==limit)
        );
    }
    assert_eq!(
        store
            .import("team", "audio/wav", Cursor::new(wav(330 * 16000 + 2)))
            .await,
        Err(TooLarge {
            limit: "audio_seconds",
            max: 330
        })
    );
    assert!(matches!(
        store.import("team", "audio/wav", std::io::repeat(0)).await,
        Err(TooLarge {
            limit: "blob_bytes",
            max: MAX_BLOB_BYTES
        })
    ));
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    let data = wav(330 * 16000);
    let item = store
        .import("team", "audio/wav", Cursor::new(data.clone()))
        .await
        .unwrap();
    let batch = store
        .validate("team", vec![reference("audio/wav", item.uri())])
        .await
        .unwrap();
    assert_eq!(batch.originals()[0].data, data);
}

// A cancelled handler can leave publication running on the blocking pool.
// Keep the directory locked until the future and its caller are both gone.
#[tokio::test]
async fn cancelled_publication_retains_temporary_directory() {
    let dir = std::sync::Arc::new(tempfile::tempdir().unwrap());
    let path = dir.path().to_owned();
    let store = LocalMedia::open_temporary(dir.clone(), Default::default()).unwrap();
    let batch = store
        .validate("n", vec![inline(VIDEO, &video(1))])
        .await
        .unwrap();
    let lock = fs::File::open(&path).unwrap();
    lock.lock().unwrap();
    tokio::select! {
        biased;
        _ = batch.publish() => panic!("publication bypassed the directory lock"),
        _ = std::future::ready(()) => {}
    }
    drop(store);
    drop(dir);
    assert!(path.is_dir());
    drop(lock);
    tokio::time::timeout(std::time::Duration::from_secs(3), async {
        while path.try_exists().unwrap() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn quota_and_concurrent_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let data = video(1);
    let open = || {
        LocalMedia::open(
            dir.path(),
            StorageLimits {
                files: 1,
                bytes: data.len(),
            },
        )
        .unwrap()
    };
    let import = |store: LocalMedia| async move {
        store
            .import("n", VIDEO, Cursor::new(video(1)))
            .await
            .unwrap()
    };
    // A startup probe in another instance must neither consume the last
    // available file slot nor race the writer's directory scan.
    let probe = open();
    let lock = fs::File::open(dir.path()).unwrap();
    lock.lock().unwrap();
    let (started, ready) = tokio::sync::oneshot::channel();
    let mut check = tokio::task::spawn_blocking(move || {
        started.send(()).unwrap();
        probe.check_writable()
    });
    ready.await.unwrap();
    let a = tokio::spawn(import(open()));
    let b = tokio::spawn(import(open()));
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(200), &mut check)
            .await
            .is_err()
    );
    assert_eq!(dir.path().read_dir().unwrap().count(), 0);
    drop(lock);
    check.await.unwrap().unwrap();
    let (a, b) = (a.await.unwrap(), b.await.unwrap());
    assert_eq!(a, b);
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
    assert_eq!(open().read("n", &a, data.len()).await.unwrap(), data);
    assert!(matches!(
        open().import("other", VIDEO, Cursor::new(data)).await,
        Err(TooLarge {
            limit: "store_files",
            ..
        })
    ));
    let store = LocalMedia::open(
        dir.path(),
        StorageLimits {
            files: 2,
            bytes: a.bytes(),
        },
    )
    .unwrap();
    assert!(matches!(
        store.import("n", VIDEO, Cursor::new(video(2))).await,
        Err(TooLarge {
            limit: "store_bytes",
            ..
        })
    ));
    let first = store
        .validate("n", vec![reference(VIDEO, a.uri())])
        .await
        .unwrap();
    let second = store
        .validate("n", vec![reference(VIDEO, a.uri())])
        .await
        .unwrap();
    assert!(matches!(
        store.validate("n", vec![reference(VIDEO, a.uri())]).await,
        Err(Busy)
    ));
    assert!(matches!(store.resolve("n", &a).await, Err(Busy)));
    drop(first);
    store.resolve("n", &a).await.unwrap();
    // A failed read must release the last permit too.
    let missing = tachikoma_core::media::Attachment::validated(
        "n",
        VIDEO,
        "blob://invalid".into(),
        a.bytes(),
    );
    assert!(store.resolve("n", &missing).await.is_err());
    store.resolve("n", &a).await.unwrap();
    drop(second);
    assert_eq!(store.read("n", &a, a.bytes()).await.unwrap(), video(1));
}

#[tokio::test]
async fn restricted_addresses_and_integrity() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let handle = store
        .import("n", VIDEO, Cursor::new(video(1)))
        .await
        .unwrap();
    for uri in [
        "file:///etc/hosts",
        "../../other",
        "https://example.org",
        "blob:sha256:..",
        &format!("{}/../bad", handle.uri()),
    ] {
        assert!(matches!(
            store.validate("n", vec![reference(VIDEO, uri)]).await,
            Err(InvalidInput)
        ));
    }
    let target = dir
        .path()
        .read_dir()
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let mut changed = video(1);
    *changed.last_mut().unwrap() = 0;
    fs::write(&target, changed).unwrap();
    assert_eq!(store.read("n", &handle, handle.bytes()).await, Err(Storage));
    assert_eq!(
        store.import("n", VIDEO, Cursor::new(video(1))).await,
        Err(Storage)
    );
    fs::remove_file(&target).unwrap();
    let outside = tempfile::NamedTempFile::new().unwrap();
    fs::write(outside.path(), video(1)).unwrap();
    symlink(outside.path(), target).unwrap();
    assert_eq!(
        store.read("n", &handle, handle.bytes()).await,
        Err(MediaError::Storage)
    );
}

#[tokio::test]
async fn directory_identity_survives_path_replacement() {
    // A renamed deployment directory cannot redirect an active daemon.
    let dir = tempfile::tempdir().unwrap();
    let root = dir.path().join("assets");
    let moved = dir.path().join("moved");
    let outside = tempfile::tempdir().unwrap();
    fs::create_dir(&root).unwrap();
    let store = LocalMedia::open(&root, StorageLimits::default()).unwrap();
    fs::rename(&root, &moved).unwrap();
    symlink(outside.path(), &root).unwrap();
    assert!(LocalMedia::open(&root, StorageLimits::default()).is_err());
    let item = store
        .import("n", VIDEO, Cursor::new(video(1)))
        .await
        .unwrap();
    assert_eq!(
        store.read("n", &item, item.bytes()).await.unwrap(),
        video(1)
    );
    assert_eq!(outside.path().read_dir().unwrap().count(), 0);
    assert_eq!(moved.read_dir().unwrap().count(), 1);
}

#[tokio::test]
async fn repeated_reference_counts_towards_batch_limit() {
    // Deduplication on disk must not discount work for a repeated input.
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut clip = b"YUV4MPEG2 W640 H480 F30:1 Ip C420jpeg\n".to_vec();
    for _ in 0..38 {
        clip.extend(b"FRAME\n");
        clip.resize(clip.len() + 640 * 480 * 3 / 2, 128);
    }
    let item = store.import("n", VIDEO, Cursor::new(clip)).await.unwrap();
    let input = || reference(VIDEO, item.uri());
    assert!(matches!(
        store.validate("n", vec![input(), input()]).await,
        Err(TooLarge {
            limit: "batch_bytes",
            ..
        })
    ));
}

#[tokio::test]
async fn concurrent_distinct_imports_cannot_overbook() {
    let dir = tempfile::tempdir().unwrap();
    let open = || {
        LocalMedia::open(
            dir.path(),
            StorageLimits {
                files: 1,
                bytes: 1024,
            },
        )
        .unwrap()
    };
    let (a, b) = (open(), open());
    let (first, second) = tokio::join!(
        a.import("team", VIDEO, Cursor::new(video(1))),
        b.import("team", VIDEO, Cursor::new(video(2)))
    );
    assert_ne!(first.is_ok(), second.is_ok());
    assert_eq!(dir.path().read_dir().unwrap().count(), 1);
}

#[tokio::test]
async fn import_reader_runs_off_reactor() {
    struct LocalStream(std::thread::ThreadId, Cursor<Vec<u8>>);
    impl std::io::Read for LocalStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            assert_ne!(self.0, std::thread::current().id());
            self.1.read(buf)
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let stream = LocalStream(std::thread::current().id(), Cursor::new(video(2)));
    store.import("team", VIDEO, stream).await.unwrap();
}

#[tokio::test]
async fn single_image_boundaries_ignore_marker_bytes_in_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut failures = Vec::new();
    for (mime, format) in [
        ("image/jpeg", ImageFormat::Jpeg),
        ("image/png", ImageFormat::Png),
    ] {
        let mut buf = Cursor::new(Vec::new());
        DynamicImage::new_rgb8(1, 1)
            .write_to(&mut buf, format)
            .unwrap();
        let mut data = buf.into_inner();
        // JPEG comments and private ancillary PNG chunks may contain arbitrary
        // binary metadata, including bytes identical to an end marker.
        if format == ImageFormat::Jpeg {
            data.splice(2..2, b"\xff\xfe\0\x06\xff\xd9\xff\xd8".iter().copied());
        } else {
            let end = data.len() - 12;
            data.splice(
                end..end,
                b"\0\0\0\x0cteSt\0\0\0\0IEND\xaeB\x60\x82\xb7\x53\x1f\x49"
                    .iter()
                    .copied(),
            );
        }
        store
            .validate("n", vec![inline(mime, &data)])
            .await
            .unwrap();
        if !matches!(
            store
                .validate("n", vec![inline(mime, &data.repeat(2))])
                .await,
            Err(Unsupported)
        ) {
            failures.push(mime);
        }
        if format == ImageFormat::Png {
            // Corrupt the ancillary CRC just before IEND, beyond the frame.
            let last_crc_byte = data.len() - 13;
            data[last_crc_byte] ^= 1;
            assert!(matches!(
                store.validate("n", vec![inline(mime, &data)]).await,
                Err(Unsupported)
            ));
        }
    }
    assert!(failures.is_empty(), "accepted concatenated {failures:?}");
}

#[tokio::test]
async fn video_aspect_ratio_is_optional_and_unique() {
    let dir = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let clip = |aspect: &str| {
        inline(
            VIDEO,
            format!("YUV4MPEG2 W2 H2 F25:1 Ip {aspect} C420jpeg\nFRAME\nabcdef").as_bytes(),
        )
    };
    for valid in ["", "A0:0", "A16:9"] {
        store.validate("n", vec![clip(valid)]).await.unwrap();
    }
    for invalid in [
        "Awrong",
        "A1:1 A2:1",
        "A0:1",
        "A1:0",
        "A1:1:1",
        "A+1:2",
        "A4294967296:1",
    ] {
        assert!(
            matches!(
                store.validate("n", vec![clip(invalid)]).await,
                Err(Unsupported)
            ),
            "{invalid}"
        );
    }
}

#[tokio::test]
async fn model_parts_preserve_signed_samples_and_declared_video_range() {
    use tachikoma_core::models::ModalityPart;
    let root = tempfile::tempdir().unwrap();
    let store = LocalMedia::open(root.path(), Default::default()).unwrap();
    let mut samples = wav(6);
    samples[44..].copy_from_slice(&[0, 128, 0, 64, 1, 0]);
    let audio = store
        .import("n", "audio/wav", Cursor::new(samples))
        .await
        .unwrap();
    let ModalityPart::Audio { pcm, .. } = store.resolve("n", &audio).await.unwrap() else {
        panic!()
    };
    assert_eq!(pcm.as_slice(), [-1., 0.5, 1. / 32768.]);
    // A stored handle with a stale MIME type must not fall through to
    // the fast path for previously validated image bytes.
    let stale = tachikoma_core::media::Attachment::validated(
        "n",
        "text/plain",
        audio.uri().into(),
        audio.bytes(),
    );
    assert!(matches!(store.resolve("n", &stale).await, Err(Unsupported)));
    let clip = |range: &str| {
        let mut bytes = format!("YUV4MPEG2 W4 H2 F25:1 Ip C420jpeg {range}\nFRAME\n").into_bytes();
        bytes.extend([16, 235, 128, 128, 16, 235, 128, 128, 128, 192, 128, 64]);
        bytes
    };
    for range in ["", "XCOLORRANGE=LIMITED", "XCOLORRANGE=FULL"] {
        let asset = store
            .import("n", VIDEO, Cursor::new(clip(range)))
            .await
            .unwrap();
        let ModalityPart::VideoFrames { frames, .. } = store.resolve("n", &asset).await.unwrap()
        else {
            panic!()
        };
        let expected = if range.ends_with("FULL") {
            [16, 16, 16, 235, 235, 235, 38, 152, 241]
        } else {
            [0, 0, 0, 255, 255, 255, 28, 157, 255]
        };
        assert_eq!(frames[0][..9], expected);
    }
    for range in [
        "XCOLORRANGE=FULL XCOLORRANGE=LIMITED",
        "XCOLORRANGE=UNKNOWN",
    ] {
        assert!(matches!(
            store.import("n", VIDEO, Cursor::new(clip(range))).await,
            Err(Unsupported)
        ));
    }
}

#[tokio::test]
async fn compressed_png_profiles_use_the_combined_query_budget() {
    // Individually admissible images can exceed the processor's metadata
    // limit together even when both compressed originals fit inline.
    let root = tempfile::tempdir().unwrap();
    let media = LocalMedia::open(root.path(), Default::default()).unwrap();
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder
            .add_ztxt_chunk("comment".into(), "a".repeat(600_000))
            .unwrap();
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0])
            .unwrap();
    }
    let inputs = || vec![inline("image/png", &png), inline("image/png", &png)];
    let query = media.validate_model("team", inputs()).await.unwrap();
    assert!(matches!(
        query.into_query().await,
        Err(TooLarge {
            limit: "png_metadata",
            ..
        })
    ));
    let documents = media.validate_documents("team", inputs()).unwrap();
    // A checked write retains its media worker until publication or drop.
    let another = media.validate_documents("team", inputs()).unwrap();
    assert!(matches!(
        media.validate_model("team", inputs()).await,
        Err(Busy)
    ));
    drop(another);
    assert_eq!(root.path().read_dir().unwrap().count(), 0);
    let originals = documents.publish_documents().unwrap();
    assert_eq!(originals.len(), 2);
    assert_eq!(
        media
            .read("team", &originals[0].attachment, MAX_BLOB_BYTES)
            .await
            .unwrap(),
        png
    );
}

#[tokio::test]
async fn query_buffers_share_storage_and_hold_admission_until_last_use() {
    use tachikoma_core::models::ModalityPart;
    let dir = tempfile::tempdir().unwrap();
    let media = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut clip = b"YUV4MPEG2 W8 H8 F25:1 Ip C420jpeg\nFRAME\n".to_vec();
    clip.extend([128; 96]);
    let batch = || media.validate_model("n", vec![inline(VIDEO, &clip)]);
    let first = batch().await.unwrap().into_query().await.unwrap();
    let second = batch().await.unwrap().into_query().await.unwrap();
    let worker = first[0].clone();
    let address = |part: &ModalityPart| match part {
        ModalityPart::VideoFrames { frames, .. } => frames[0].as_ptr(),
        _ => unreachable!(),
    };
    assert_eq!(address(&worker), address(&first[0]));
    let (resume, paused) = tokio::sync::oneshot::channel();
    let task = tokio::spawn(async move {
        paused.await.unwrap();
        drop(worker);
        Err::<(), _>(Busy)
    });
    // The caller times out, but a submitted caption still owns its input.
    let caller = async move {
        std::future::pending::<()>().await;
        drop(first);
    };
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(1), caller)
            .await
            .is_err()
    );
    assert!(matches!(batch().await, Err(Busy)));
    resume.send(()).unwrap();
    assert!(matches!(task.await.unwrap(), Err(Busy)));
    let third = batch().await.unwrap();
    assert!(matches!(batch().await, Err(Busy)));
    drop(second);
    drop(third);
    batch().await.unwrap();
}

// The same URI may be passively reattached or resolved by a summary worker.
// Reopening it must select the budget of the actual operation.
#[tokio::test]
async fn large_png_comment_is_storage_only() {
    let dir = tempfile::tempdir().unwrap();
    let media = LocalMedia::open(dir.path(), StorageLimits::default()).unwrap();
    let mut png = Vec::new();
    {
        let mut encoder = png::Encoder::new(&mut png, 1, 1);
        encoder
            .add_ztxt_chunk("comment".into(), "a".repeat(2 << 20))
            .unwrap();
        encoder
            .write_header()
            .unwrap()
            .write_image_data(&[0])
            .unwrap();
    }
    let mime = "image/png";
    let original = media
        .import("team", mime, Cursor::new(png.clone()))
        .await
        .unwrap();
    let input = || vec![reference(mime, original.uri())];
    let handles = media
        .validate("team", input())
        .await
        .unwrap()
        .publish()
        .await
        .unwrap();
    assert_eq!(handles[0], original);
    assert_eq!(
        media.read("team", &original, MAX_BLOB_BYTES).await.unwrap(),
        png
    );
    assert!(matches!(
        media.validate_documents("team", input()),
        Err(TooLarge {
            limit: "png_metadata",
            ..
        })
    ));
    let over = TooLarge {
        limit: "png_metadata",
        max: 1 << 20,
    };
    assert_eq!(
        media.validate_model("team", input()).await.err(),
        Some(over)
    );
    assert!(matches!(
        media.resolve("team", &original).await,
        Err(TooLarge {
            limit: "png_metadata",
            ..
        })
    ));
}
