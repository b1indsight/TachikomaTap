//! Bound the same ancillary chunks as ImageBudget in tachikoma_images.py
//! before handing any input to the pixel decoder.
use flate2::{Decompress, FlushDecompress, Status};
use tachikoma_core::media::MediaError::{self, Unsupported};

struct Budget {
    limit: usize,
    used: usize,
}

impl Budget {
    fn charge(&mut self, bytes: usize) -> Result<(), MediaError> {
        self.used += bytes;
        MediaError::check("png_metadata", self.used, self.limit)
    }
}

/// A read adapter can report EOF for a truncated zlib stream. Require the
/// actual stream end, no trailing input and at most one byte past the cap.
fn inflate(data: &[u8], budget: &mut Budget) -> Result<(), MediaError> {
    let mut decoder = Decompress::new(true);
    let mut scratch = [0; 8192];
    loop {
        let input = decoder.total_in() as usize;
        let output = decoder.total_out();
        let limit = scratch.len().min(budget.limit + 1 - budget.used);
        let status = decoder
            .decompress(&data[input..], &mut scratch[..limit], FlushDecompress::None)
            .map_err(|_| Unsupported)?;
        let written = (decoder.total_out() - output) as usize;
        budget.charge(written)?;
        if status == Status::StreamEnd {
            return if decoder.total_in() as usize == data.len() {
                Ok(())
            } else {
                Err(Unsupported)
            };
        }
        if decoder.total_in() as usize == input && written == 0 {
            return Err(Unsupported);
        }
    }
}

fn after_separator(bytes: &[u8]) -> Result<&[u8], MediaError> {
    let end = bytes.iter().position(|&b| b == 0).ok_or(Unsupported)?;
    Ok(&bytes[end + 1..])
}

fn profile(kind: &[u8], payload: &[u8], budget: &mut Budget) -> Result<(), MediaError> {
    let body = after_separator(payload)?;
    match kind {
        b"tEXt" => Ok(()),
        b"iTXt" => {
            let [flag, 0, fields @ ..] = body else {
                return Err(Unsupported);
            };
            let text = after_separator(after_separator(fields)?)?;
            match flag {
                0 => Ok(()),
                1 => inflate(text, budget),
                _ => Err(Unsupported),
            }
        }
        _ => inflate(body.strip_prefix(&[0]).ok_or(Unsupported)?, budget),
    }
}

/// Scan through IEND, including chunks following the last image data.
pub(super) fn check(data: &[u8], limit: usize) -> Result<usize, MediaError> {
    let mut chunks = data.strip_prefix(b"\x89PNG\r\n\x1a\n").ok_or(Unsupported)?;
    if !chunks.starts_with(b"\0\0\0\rIHDR") {
        return Err(Unsupported);
    }
    let mut budget = Budget { limit, used: 0 };
    loop {
        let (length, rest) = chunks.split_first_chunk::<4>().ok_or(Unsupported)?;
        let len = u32::from_be_bytes(*length) as usize;
        let (chunk, rest) = rest
            .split_at_checked(len.checked_add(4).ok_or(Unsupported)?)
            .ok_or(Unsupported)?;
        let (crc, next) = rest.split_first_chunk::<4>().ok_or(Unsupported)?;
        if crc32fast::hash(chunk) != u32::from_be_bytes(*crc) {
            return Err(Unsupported);
        }
        let (kind, payload) = chunk.split_at(4);
        if kind[0] & 32 != 0 {
            budget.charge(len + 12)?;
        }
        match kind {
            b"tEXt" | b"iTXt" | b"zTXt" | b"iCCP" => profile(kind, payload, &mut budget)?,
            b"IEND" if len == 0 && next.is_empty() => return Ok(budget.used),
            b"IEND" => return Err(Unsupported),
            _ => {}
        }
        chunks = next;
    }
}
