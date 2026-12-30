//! Flat, private directory. Never join an unchecked caller string to the root.

use crate::{Result, StorageLimits};
use rustix::{
    fs::{self, AtFlags, Dir, FileType, Mode, OFlags},
    io::Errno,
};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Write},
    os::unix::fs::MetadataExt,
    path::Path,
};
use tachikoma_core::media::{
    MAX_BLOB_BYTES,
    MediaError::{self, InvalidInput, Storage},
    ValidatedMedia,
};

fn digest(data: &[u8]) -> String {
    Sha256::digest(data)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn uri(namespace: &str, data: &[u8]) -> String {
    format!(
        "blob:sha256:{}-{}",
        digest(namespace.as_bytes()),
        digest(data)
    )
}

const DIRECTORY: OFlags = OFlags::DIRECTORY
    .union(OFlags::CLOEXEC)
    .union(OFlags::NOFOLLOW);

pub fn open(root: &Path) -> io::Result<File> {
    Ok(fs::open(root, DIRECTORY, Mode::empty())?.into())
}

fn filename<'a>(namespace: &str, uri: &'a str) -> Result<&'a str> {
    let name = uri.strip_prefix("blob:sha256:").ok_or(InvalidInput)?;
    let (scope, hash) = name.split_once('-').ok_or(InvalidInput)?;
    if scope != digest(namespace.as_bytes())
        || hash.len() != 64
        || !hash
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(InvalidInput);
    }
    Ok(name)
}

pub fn bounded(reader: impl Read, limit: usize) -> Result<Vec<u8>> {
    let max = limit.min(MAX_BLOB_BYTES);
    let mut bytes = Vec::new();
    reader
        .take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| Storage)?;
    MediaError::check("blob_bytes", bytes.len(), max)?;
    Ok(bytes)
}

pub fn read(root: &File, namespace: &str, address: &str, limit: usize) -> Result<Vec<u8>> {
    let flags = OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::NONBLOCK | OFlags::CLOEXEC;
    let file = File::from(
        fs::openat(root, filename(namespace, address)?, flags, Mode::empty()).map_err(|e| {
            if e == Errno::NOENT {
                InvalidInput
            } else {
                Storage
            }
        })?,
    );
    let meta = file.metadata().map_err(|_| Storage)?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(Storage);
    }
    MediaError::check(
        "blob_bytes",
        usize::try_from(meta.len()).map_err(|_| Storage)?,
        limit.min(MAX_BLOB_BYTES),
    )?;
    let bytes = bounded(file, limit)?;
    if uri(namespace, &bytes) != address {
        return Err(Storage);
    }
    Ok(bytes)
}

// Each writer needs a separate open file description for the lock.
fn lock_writer(root: &File) -> io::Result<File> {
    let directory = File::from(fs::openat(root, ".", DIRECTORY, Mode::empty())?);
    directory.lock()?;
    Ok(directory)
}

fn create_stage(root: &File) -> io::Result<(String, File)> {
    let stage = format!(".stage-{}", uuid::Uuid::new_v4());
    let flags = OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC;
    let file = fs::openat(root, &stage, flags, Mode::RUSR | Mode::WUSR)?;
    Ok((stage, File::from(file)))
}

pub fn check_writable(root: &File) -> io::Result<()> {
    let directory = lock_writer(root)?;
    let (stage, mut file) = create_stage(&directory)?;
    // Unlink even on a short write or failed sync. A concurrent quota scan
    // must never see this file, so retain the lock through cleanup.
    let written = file.write_all(b"x").and_then(|_| file.sync_all());
    fs::unlinkat(&directory, &stage, AtFlags::empty())?;
    written?;
    directory.sync_all()
}

/// Serialize quota admission across independent daemons and importers.
/// Count leftover staging files too. Atomic rename exposes only complete files.
pub fn publish(
    root: &File,
    namespace: &str,
    limits: StorageLimits,
    originals: &[ValidatedMedia],
) -> Result<()> {
    let directory = lock_writer(root).map_err(|_| Storage)?;
    let mut pending = BTreeMap::new();
    for original in originals {
        let address = original.attachment.uri();
        let target = filename(namespace, address)?;
        match fs::statat(root, target, AtFlags::SYMLINK_NOFOLLOW) {
            Ok(_) => {
                read(root, namespace, address, MAX_BLOB_BYTES)?;
            }
            Err(Errno::NOENT) => {
                pending.insert(target, &original.data);
            }
            Err(_) => return Err(Storage),
        }
    }
    if pending.is_empty() {
        return Ok(());
    }
    let mut files = pending.len();
    let mut bytes = pending.values().map(|data| data.len()).sum::<usize>();
    MediaError::check("store_files", files, limits.files)?;
    MediaError::check("store_bytes", bytes, limits.bytes)?;
    for item in Dir::read_from(&directory).map_err(|_| Storage)? {
        let item = item.map_err(|_| Storage)?;
        let name = item.file_name();
        if matches!(name.to_bytes(), b"." | b"..") {
            continue;
        }
        let meta = fs::statat(root, name, AtFlags::SYMLINK_NOFOLLOW).map_err(|_| Storage)?;
        if !FileType::from_raw_mode(meta.st_mode).is_file() || meta.st_nlink != 1 {
            return Err(Storage);
        }
        files += 1;
        bytes = bytes
            .checked_add(usize::try_from(meta.st_size).map_err(|_| Storage)?)
            .ok_or(Storage)?;
        MediaError::check("store_files", files, limits.files)?;
        MediaError::check("store_bytes", bytes, limits.bytes)?;
    }
    for (target, data) in pending {
        let (stage, mut file) = create_stage(root).map_err(|_| Storage)?;
        if file.write_all(data).and_then(|_| file.sync_all()).is_err()
            || fs::renameat(root, &stage, root, target).is_err()
        {
            let _ = fs::unlinkat(root, &stage, AtFlags::empty());
            return Err(Storage);
        }
    }
    directory.sync_all().map_err(|_| Storage)
}
