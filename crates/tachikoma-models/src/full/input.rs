//! Bound captured request data before admission. Pixel headers and PCM values
//! are checked on the worker before decoding or allocating model tensors.

use tachikoma_core::models::{
    MAX_BATCH_ITEMS, MAX_TEXT_BYTES, ModalityInput, ModalityPart, ModelError, SummarizationBatch,
};

pub(super) const REQUEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_PARTS: usize = 64;

fn require(condition: bool, message: &str) -> Result<(), ModelError> {
    if condition {
        Ok(())
    } else {
        Err(ModelError::Invalid(message.into()))
    }
}

/// Select the first frame in each populated second of the source timeline.
pub(super) fn video_indices(frames: usize, fps: f32) -> impl Iterator<Item = usize> {
    let second = move |i: usize| (i as f32 / fps) as usize;
    (0..frames).filter(move |&i| i == 0 || second(i) != second(i - 1))
}

#[derive(Default)]
pub(super) struct Budget {
    bytes: usize,
    text: usize,
    metadata: usize,
    parts: usize,
    frames: usize,
    audio: Vec<(u128, u128)>,
}

impl Budget {
    fn charge_audio(&mut self, frames: usize, rate: usize) -> Result<(), ModelError> {
        // Feature extraction pads all clips to the longest in the request.
        require(self.audio.len() < 8, "audio budget exceeded")?;
        self.audio.push((frames as u128, rate as u128));

        // Add fractional seconds in exact common ticks. Keeping whole seconds
        // separate bounds the fractional sum by 8 * 48000^8, which fits u128.
        let ticks_per_second: u128 = self.audio.iter().map(|&(_, rate)| rate).product();
        let mut seconds = 0;
        let mut ticks = 0;
        for &(frames, rate) in &self.audio {
            seconds += frames / rate;
            ticks += (frames % rate) * (ticks_per_second / rate);
        }
        require(
            seconds + ticks.div_ceil(ticks_per_second) <= 60,
            "audio budget exceeded",
        )
    }

    // Half the 1 MiB overhead allowance is for container allocations. The
    // remainder covers bounded text, sampling metadata and up to 32 vectors.
    pub fn container<T>(&mut self, items: &Vec<T>) -> Result<(), ModelError> {
        self.metadata += items.capacity() * size_of::<T>();
        require(
            self.metadata <= 512 * 1024,
            "container allocation budget exceeded",
        )
    }

    pub fn text(&mut self, text: &String) -> Result<(), ModelError> {
        self.charge_text(text.capacity())
    }

    fn charge_text(&mut self, bytes: usize) -> Result<(), ModelError> {
        self.text += bytes;
        require(self.text <= MAX_TEXT_BYTES, "text budget exceeded")
    }

    pub fn media(&mut self, part: &ModalityPart) -> Result<(), ModelError> {
        match part {
            ModalityPart::Text(_) => return Err(ModelError::Invalid("media required".into())),
            ModalityPart::Image { mime_type, bytes } => {
                require(
                    matches!(
                        mime_type.as_str(),
                        "image/png" | "image/jpeg" | "image/webp"
                    ) && !bytes.is_empty(),
                    "invalid image",
                )?;
                self.bytes += bytes.capacity() + mime_type.capacity();
            }
            ModalityPart::Audio {
                sample_rate,
                channels,
                pcm,
            } => {
                let rate = *sample_rate as usize;
                let channels = *channels as usize;
                require(
                    (16000..=48000).contains(&rate)
                        && (1..=2).contains(&channels)
                        && pcm.len().is_multiple_of(channels)
                        && (rate.div_ceil(100)..=rate * 30).contains(&(pcm.len() / channels)),
                    "expected 10ms to 30s of mono/stereo PCM at 16–48 kHz",
                )?;
                self.charge_audio(pcm.len() / channels, rate)?;
                self.bytes += pcm.capacity() * size_of::<f32>();
            }
            ModalityPart::VideoFrames {
                width,
                height,
                fps,
                frames,
            } => {
                require(
                    (8..=8192).contains(width)
                        && (8..=8192).contains(height)
                        && (0.1..=120.).contains(fps)
                        && !frames.is_empty()
                        && frames.len() <= 256,
                    "invalid RGB video dimensions, rate or frame count",
                )?;
                self.container(frames)?;
                self.frames += video_indices(frames.len(), *fps).count();
                require(self.frames <= 32, "sampled video frame budget exceeded")?;
                for frame in frames {
                    require(
                        frame.len() == (*width * *height * 3) as usize,
                        "invalid RGB frame length",
                    )?;
                    self.bytes += frame.capacity();
                }
            }
        }
        require(self.bytes <= REQUEST_BYTES, "media byte budget exceeded")
    }

    pub fn document(&mut self, input: &ModalityInput) -> Result<(), ModelError> {
        if let Some(title) = &input.title {
            self.text(title)?;
        }
        self.container(&input.parts)?;
        self.parts += input.parts.len();
        require(
            !input.parts.is_empty() && self.parts <= MAX_PARTS,
            "invalid input part count",
        )?;
        for part in &input.parts {
            if let ModalityPart::Text(text) = part {
                self.text(text)?;
                require(!text.trim().is_empty(), "empty text")?;
            } else {
                self.media(part)?;
            }
        }
        Ok(())
    }

    pub fn summary(&mut self, batch: &SummarizationBatch) -> Result<(), ModelError> {
        require(
            !batch.entries.is_empty() && batch.entries.len() <= MAX_BATCH_ITEMS,
            "invalid entry count",
        )?;
        self.container(&batch.entries)?;
        self.text(&batch.namespace)?;
        self.text(&batch.session_id)?;
        for (i, (entry, attachments)) in batch.entries.iter().enumerate() {
            require(
                !batch.entries[..i]
                    .iter()
                    .any(|(other, _)| other.entry_id == entry.entry_id),
                "duplicate source ID",
            )?;
            self.charge_text(entry.summary_text_bytes())?;
            self.container(&entry.tags)?;
            self.container(attachments)?;
            require(entry.tags.len() <= 64, "too many entry tags")?;
            self.parts += attachments.len();
            require(self.parts <= MAX_PARTS, "too many attachments")?;
            for attachment in attachments {
                self.media(attachment)?;
            }
        }
        Ok(())
    }
}

/// Frame the entire pure-text input once. Mixed text stays in its original position.
pub(super) fn framed(input: ModalityInput, query: bool) -> Vec<ModalityPart> {
    if input
        .parts
        .iter()
        .any(|p| !matches!(p, ModalityPart::Text(_)))
    {
        return input.parts;
    }
    let mut text = if query {
        "task: search result | query: ".into()
    } else {
        let title = input
            .title
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .unwrap_or("none");
        format!("title: {title} | text: ")
    };
    for (i, part) in input.parts.into_iter().enumerate() {
        if let ModalityPart::Text(fragment) = part {
            if i > 0 {
                text.push('\n');
            }
            text.push_str(&fragment);
        }
    }
    vec![ModalityPart::Text(text)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn admit_audio(clips: &[(usize, u32, u8)]) -> Result<(), ModelError> {
        let mut budget = Budget::default();
        for &(frames, sample_rate, channels) in clips {
            budget.media(&ModalityPart::Audio {
                sample_rate,
                channels,
                pcm: vec![0.; frames * usize::from(channels)],
            })?;
        }
        Ok(())
    }

    #[test]
    fn audio_duration_counts_frames_before_rounding_the_total() {
        // The first and second clips straddle an exact millisecond boundary.
        for (second, allowed) in [(319_998, true), (319_999, true), (320_000, false)] {
            let clips = [
                (320_001, 16_000, 1),
                (second, 16_000, 1),
                (320_000, 16_000, 1),
            ];
            assert_eq!(admit_audio(&clips).is_ok(), allowed);
        }
        // One extra 16 kHz frame offsets exactly three 48 kHz stereo frames.
        for (last, allowed) in [(959_996, true), (959_997, true), (959_998, false)] {
            let clips = [
                (320_001, 16_000, 1),
                (882_000, 44_100, 2),
                (last, 48_000, 2),
            ];
            assert_eq!(admit_audio(&clips).is_ok(), allowed);
        }
    }

    #[test]
    fn audio_clip_limits_still_apply_at_the_duration_boundary() {
        assert!(admit_audio(&[(360_000, 48_000, 1); 8]).is_ok());
        assert!(admit_audio(&[(160, 16_000, 1); 9]).is_err());
        assert!(admit_audio(&[(159, 16_000, 2)]).is_err());
        assert!(admit_audio(&[(480_000, 16_000, 2); 2]).is_ok());
        assert!(admit_audio(&[(480_001, 16_000, 2)]).is_err());
    }
}
