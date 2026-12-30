//! Narrow container profiles keep validation independent of model decoders.

use image::{ImageDecoder, codecs::webp::WebPDecoder};
use std::io::Cursor;
use tachikoma_core::media::MediaError::{self, Unsupported};
use tachikoma_core::{media::Layout, models::ModalityPart};
use zune_jpeg::{
    JpegDecoder,
    zune_core::{bytestream::ZCursor, options::DecoderOptions},
};

type Result<T> = std::result::Result<T, MediaError>;

pub fn mime(value: &str) -> Result<&'static str> {
    [
        "image/png",
        "image/jpeg",
        "image/webp",
        "audio/wav",
        "video/x-yuv4mpeg",
    ]
    .into_iter()
    .find(|allowed| *allowed == value)
    .ok_or(Unsupported)
}

fn pixels(width: usize, height: usize) -> Result<usize> {
    if width == 0 || height == 0 {
        return Err(Unsupported);
    }
    MediaError::check("dimension", width.max(height), 8192)?;
    MediaError::check("pixels", width * height, 8_388_608)?;
    Ok(width * height)
}

/// Validate the palette before allocating a frame. The PNG decoder rejects
/// duplicate PLTE chunks but can silently discard invalid ancillary tRNS
/// chunks, so account for each declared transparency chunk as well.
fn indexed_palette_len(data: &[u8], info: &png::Info<'_>) -> Result<usize> {
    let palette = info.palette.as_deref().ok_or(Unsupported)?;
    let entries = palette.len() / 3;
    let capacity = 1usize << info.bit_depth as usize;
    if !palette.len().is_multiple_of(3) || !(1..=capacity).contains(&entries) {
        return Err(Unsupported);
    }

    let mut transparency = info.trns.as_deref();
    let mut chunks = &data[8..]; // read_info already consumed the signature.
    while !chunks.is_empty() {
        let (length, rest) = chunks.split_first_chunk::<4>().ok_or(Unsupported)?;
        let len = u32::from_be_bytes(*length) as usize;
        if rest.starts_with(b"tRNS") && (len > entries || transparency.take().is_none()) {
            return Err(Unsupported);
        }
        // Skip the chunk type, payload and CRC without copying the payload.
        chunks = rest
            .get(len.checked_add(8).ok_or(Unsupported)?..)
            .ok_or(Unsupported)?;
    }
    Ok(entries)
}

/// Identity decoding preserves indices and reconstructs Adam7 rows. Samples
/// are packed most significant first, with unused low bits on each row.
fn check_indices(frame: &png::OutputInfo, data: &[u8], entries: usize) -> Result<()> {
    let bits = frame.bit_depth as usize;
    let mask = (1usize << bits) - 1;
    if entries > mask {
        return Ok(());
    }
    for row in data.chunks_exact(frame.line_size) {
        for x in 0..frame.width as usize {
            let bit = x * bits;
            let shift = 8 - bits - bit % 8;
            let index = (row[bit / 8] >> shift) as usize & mask;
            if index >= entries {
                return Err(Unsupported);
            }
        }
    }
    Ok(())
}

/// Consume ancillary chunks after IDAT as well as the frame. Only the
/// decoder can distinguish a real IEND from the same bytes in metadata.
fn png(data: &[u8]) -> Result<Layout> {
    let mut source = Cursor::new(data);
    let mut options = png::DecodeOptions::default();
    options.set_ignore_adler32(false);
    options.set_skip_ancillary_crc_failures(false);
    let mut decoder = png::Decoder::new_with_options(&mut source, options);
    decoder.set_limits(png::Limits { bytes: 64 << 20 });
    decoder.set_transformations(png::Transformations::IDENTITY);
    let mut reader = decoder.read_info().map_err(|_| Unsupported)?;
    let info = reader.info();
    if info.animation_control.is_some() {
        return Err(Unsupported);
    }
    let layout = Layout::Image {
        width: info.width,
        height: info.height,
    };
    pixels(info.width as usize, info.height as usize)?;
    let entries = if info.color_type == png::ColorType::Indexed {
        Some(indexed_palette_len(data, info)?)
    } else {
        None
    };
    let mut buffer = vec![0; reader.output_buffer_size().ok_or(Unsupported)?];
    let frame = reader.next_frame(&mut buffer).map_err(|_| Unsupported)?;
    if let Some(entries) = entries {
        check_indices(&frame, &buffer, entries)?;
    }
    reader.finish().map_err(|_| Unsupported)?;
    if source.position() != data.len() as u64 {
        return Err(Unsupported);
    }
    Ok(layout)
}

/// Check geometry before decoding a still image. Raw audio and video allow
/// exact duration/frame accounting without codecs or trusting container hints.
pub fn validate(mime: &str, data: &[u8]) -> Result<Layout> {
    match mime {
        "image/png" if data.ends_with(b"\0\0\0\0IEND\xaeB\x60\x82") => png(data),
        "image/jpeg" if data.ends_with(&[0xff, 0xd9]) => {
            let options = DecoderOptions::default()
                .set_strict_mode(true)
                .set_max_width(65535)
                .set_max_height(65535);
            let mut jpeg = JpegDecoder::new_with_options(ZCursor::new(data), options);
            jpeg.decode_headers().map_err(|_| Unsupported)?;
            let (w, h) = jpeg.dimensions().ok_or(Unsupported)?;
            pixels(w, h)?;
            jpeg.decode().map_err(|_| Unsupported)?;
            if jpeg.inner_reader().position().map_err(|_| Unsupported)? != data.len() as u64 {
                return Err(Unsupported);
            }
            Ok(Layout::Image {
                width: w as u32,
                height: h as u32,
            })
        }
        "image/webp" => {
            // A simple bitstream has one geometry. Extended canvases can
            // disagree with the embedded frame's allocation requirements.
            let payload = riff(data, b"WEBP")?;
            if payload.len() < 8
                || !matches!(&payload[..4], b"VP8 " | b"VP8L")
                || le32(&payload[4..]).next_multiple_of(2) != payload.len() - 8
            {
                return Err(Unsupported);
            }
            let decoder = WebPDecoder::new(Cursor::new(data)).map_err(|_| Unsupported)?;
            let (width, height) = decoder.dimensions();
            pixels(width as usize, height as usize)?;
            let mut buffer = vec![0; decoder.total_bytes() as usize];
            decoder.read_image(&mut buffer).map_err(|_| Unsupported)?;
            Ok(Layout::Image { width, height })
        }
        "audio/wav" => wav(riff(data, b"WAVE")?).map(|(rate, channels, pcm)| Layout::Audio {
            rate,
            channels,
            samples: pcm.len() / 2,
        }),
        "video/x-yuv4mpeg" => video(data).map(|v| Layout::Video {
            width: v.w as u32,
            height: v.h as u32,
            fps: v.fps,
            frames: v.frames.len() / (6 + v.w * v.h * 3 / 2),
        }),
        _ => Err(Unsupported),
    }
}

fn le32(data: &[u8]) -> usize {
    u32::from_le_bytes(data[..4].try_into().unwrap()) as usize
}

fn riff<'a>(data: &'a [u8], kind: &[u8]) -> Result<&'a [u8]> {
    if data.len() < 12
        || &data[..4] != b"RIFF"
        || &data[8..12] != kind
        || le32(&data[4..]) != data.len() - 8
    {
        return Err(Unsupported);
    }
    Ok(&data[12..])
}

/// Accept 16-bit PCM with optional metadata between fmt and the final data chunk.
fn wav(mut data: &[u8]) -> Result<(u32, u8, &[u8])> {
    if data.len() < 24 || &data[..10] != b"fmt \x10\0\0\0\x01\0" {
        return Err(Unsupported);
    }
    let channels = u16::from_le_bytes([data[10], data[11]]);
    let rate = le32(&data[12..]);
    if !(1..=2).contains(&channels) || !(8000..=96000).contains(&rate) {
        return Err(Unsupported);
    }
    let align = channels * 2;
    let per_second = rate * align as usize;
    if le32(&data[16..]) != per_second
        || data[20..22] != align.to_le_bytes()
        || data[22..24] != [16, 0]
    {
        return Err(Unsupported);
    }
    data = &data[24..];
    while data.len() >= 8 {
        let size = le32(&data[4..]);
        if size > data.len() - 8 {
            return Err(Unsupported);
        }
        match &data[..4] {
            b"data"
                if size == data.len() - 8 && size > 0 && size.is_multiple_of(align as usize) =>
            {
                MediaError::check("audio_seconds", size.div_ceil(per_second), 330)?;
                return Ok((rate as u32, channels as u8, &data[8..]));
            }
            b"LIST" | b"JUNK" => {
                data = data
                    .get(8 + size.next_multiple_of(2)..)
                    .ok_or(Unsupported)?
            }
            _ => return Err(Unsupported),
        }
    }
    Err(Unsupported)
}

fn ratio(field: &str) -> Result<(u32, u32)> {
    let (num, den) = field.split_once(':').ok_or(Unsupported)?;
    let decimal = |s: &str| {
        if !s.bytes().all(|b| b.is_ascii_digit()) {
            return Err(Unsupported);
        }
        s.parse().map_err(|_| Unsupported)
    };
    Ok((decimal(num)?, decimal(den)?))
}

/// Progressive 8-bit 4:2:0 frames. Require the actual frame boundaries,
/// including the last byte, instead of inferring a count from frame rate.
struct Video<'a> {
    w: usize,
    h: usize,
    fps: f32,
    full_range: bool,
    frames: &'a [u8],
}

fn video(data: &[u8]) -> Result<Video<'_>> {
    let end = data
        .iter()
        .take(512)
        .position(|&b| b == b'\n')
        .ok_or(Unsupported)?;
    let header = std::str::from_utf8(&data[..end]).map_err(|_| Unsupported)?;
    let mut fields = header
        .strip_prefix("YUV4MPEG2 ")
        .ok_or(Unsupported)?
        .split_ascii_whitespace();
    let mut number = |prefix| {
        fields
            .next()
            .and_then(|s| s.strip_prefix(prefix))
            .and_then(|s| s.parse::<u32>().ok())
            .map(|n| n as usize)
            .ok_or(Unsupported)
    };
    let (w, h) = (number('W')?, number('H')?);
    let area = pixels(w, h)?;
    if !(w | h).is_multiple_of(2) {
        return Err(Unsupported);
    }
    let rate = fields
        .next()
        .and_then(|s| s.strip_prefix('F'))
        .ok_or(Unsupported)?;
    let (num, den) = ratio(rate)?;
    if den == 0 || num < den || num.div_ceil(den) > 120 || fields.next() != Some("Ip") {
        return Err(Unsupported);
    }
    let mut color = false;
    let mut aspect = false;
    let mut full_range = None;
    for field in fields {
        match field {
            "C420jpeg" | "C420" | "C420mpeg2" if !color => color = true,
            s if s.starts_with('A') && !aspect => {
                let (w, h) = ratio(&s[1..])?;
                // A0:0 is the YUV4MPEG2 convention for unknown pixel aspect.
                if (w == 0) != (h == 0) {
                    return Err(Unsupported);
                }
                aspect = true;
            }
            "XCOLORRANGE=FULL" if full_range.is_none() => full_range = Some(true),
            "XCOLORRANGE=LIMITED" if full_range.is_none() => full_range = Some(false),
            s if s.starts_with("XCOLORRANGE=") => return Err(Unsupported),
            s if s.starts_with('X') => (),
            _ => return Err(Unsupported),
        }
    }
    let mut frames = &data[end + 1..];
    if !color || frames.is_empty() {
        return Err(Unsupported);
    }
    let mut count = 0;
    while !frames.is_empty() {
        count += 1;
        MediaError::check("video_frames", count, 120)?;
        frames = frames
            .strip_prefix(b"FRAME\n")
            .and_then(|frame| frame.get(area * 3 / 2..))
            .ok_or(Unsupported)?;
    }
    Ok(Video {
        w,
        h,
        fps: num as f32 / den as f32,
        full_range: full_range.unwrap_or(false),
        frames: &data[end + 1..],
    })
}

/// Keep the model's narrower duration and rate checks in the runtime.
/// A validated original can expand at most twofold to PCM or RGB.
pub fn model_part(mime: &str, data: Vec<u8>) -> Result<ModalityPart> {
    match mime {
        "audio/wav" => {
            let (sample_rate, channels, bytes) = wav(riff(&data, b"WAVE")?)?;
            let pcm = bytes
                .chunks_exact(2)
                .map(|pair| i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.)
                .collect();
            Ok(ModalityPart::Audio {
                sample_rate,
                channels,
                pcm,
            })
        }
        "video/x-yuv4mpeg" => {
            let Video {
                w,
                h,
                fps,
                full_range,
                frames,
            } = video(&data)?;
            let area = w * h;
            // Fixed-point BT.601. Untagged originals retain limited range.
            let (offset, scale, rv, gu, gv, bu) = if full_range {
                (0, 65536, 91881, 22554, 46802, 116130)
            } else {
                (16, 298 << 8, 409 << 8, 100 << 8, 208 << 8, 516 << 8)
            };
            let frames = frames
                .chunks_exact(6 + area * 3 / 2)
                .map(|packet| {
                    let (y, uv) = packet[6..].split_at(area);
                    let (u, v) = uv.split_at(area / 4);
                    let mut rgb = Vec::with_capacity(area * 3);
                    // One chroma pair per 2x2 luma block.
                    for (i, &value) in y.iter().enumerate() {
                        let chroma = i / w / 2 * (w / 2) + i % w / 2;
                        let luma = scale * (i32::from(value) - offset);
                        let cb = i32::from(u[chroma]) - 128;
                        let cr = i32::from(v[chroma]) - 128;
                        for delta in [rv * cr, -gu * cb - gv * cr, bu * cb] {
                            rgb.push(((luma + delta + 32768) >> 16).clamp(0, 255) as u8);
                        }
                    }
                    rgb
                })
                .collect();
            Ok(ModalityPart::VideoFrames {
                width: w as u32,
                height: h as u32,
                fps,
                frames,
            })
        }
        _ => {
            validate(mime, &data)?;
            Ok(ModalityPart::Image {
                mime_type: mime.into(),
                bytes: data.into_boxed_slice().into_vec(),
            })
        }
    }
}

/// Mirror the runtime's PNG ancillary and inflated text/profile ceiling
/// (tachikoma_images.py). The PNG validator already checked framing and CRCs.
pub fn png_metadata(data: &[u8], used: &mut usize) -> Result<()> {
    use std::io::Read;
    const MAX: usize = 1 << 20;
    let mut chunks = &data[8..];
    while !chunks.is_empty() {
        let len = u32::from_be_bytes(chunks[..4].try_into().unwrap()) as usize;
        let kind = &chunks[4..8];
        let payload = &chunks[8..8 + len];
        chunks = &chunks[12 + len..];
        if kind[0] & 32 != 0 {
            *used += len + 12;
            MediaError::check("png_metadata", *used, MAX)?;
        }
        if !matches!(kind, b"iTXt" | b"zTXt" | b"iCCP") {
            continue;
        }
        let after_nul = |bytes: &[u8]| {
            bytes
                .iter()
                .position(|&b| b == 0)
                .map(|i| i + 1)
                .ok_or(Unsupported)
        };
        let body = &payload[after_nul(payload)?..];
        let compressed = if kind == b"iTXt" {
            let [flag, 0, fields @ ..] = body else {
                return Err(Unsupported);
            };
            let fields = &fields[after_nul(fields)?..];
            let text = &fields[after_nul(fields)?..];
            match flag {
                0 => continue,
                1 => text,
                _ => return Err(Unsupported),
            }
        } else {
            body.strip_prefix(&[0]).ok_or(Unsupported)?
        };
        let mut decoder = flate2::bufread::ZlibDecoder::new(compressed);
        *used += std::io::copy(
            &mut decoder.by_ref().take((MAX + 1 - *used) as u64),
            &mut std::io::sink(),
        )
        .map_err(|_| Unsupported)? as usize;
        MediaError::check("png_metadata", *used, MAX)?;
        if decoder.total_in() != compressed.len() as u64 {
            return Err(Unsupported);
        }
    }
    Ok(())
}
