//! Bound captured request data before admission. Pixel headers and PCM values
//! are checked on the worker before decoding or allocating model tensors.

use tachikoma_core::models::{
    MAX_BATCH_ITEMS, MAX_TEXT_BYTES, ModalityInput, ModalityPart, ModelError, SummarizationBatch,
};

use tachikoma_core::media::MediaBudget;
pub(super) use tachikoma_core::media::{REQUEST_BYTES, video_indices};
const MAX_PARTS: usize = 64;

fn require(condition: bool, message: &str) -> Result<(), ModelError> {
    if condition {
        Ok(())
    } else {
        Err(ModelError::Invalid(message.into()))
    }
}

#[derive(Default)]
pub(super) struct Budget {
    media: MediaBudget,
    text: usize,
    metadata: usize,
    parts: usize,
}

impl Budget {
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
        let invalid = |err| ModelError::Invalid(format!("Invalid model media: {err:?}"));
        let bytes = match part {
            ModalityPart::Text(_) => return Err(ModelError::Invalid("media required".into())),
            ModalityPart::Image { mime_type, bytes } => {
                require(
                    matches!(
                        mime_type.as_str(),
                        "image/png" | "image/jpeg" | "image/webp"
                    ) && !bytes.is_empty(),
                    "invalid image",
                )?;
                bytes.capacity() + mime_type.capacity()
            }
            ModalityPart::Audio {
                sample_rate,
                channels,
                pcm,
            } => {
                self.media
                    .audio(pcm.len(), *sample_rate, *channels)
                    .map_err(invalid)?;
                pcm.capacity() * size_of::<f32>()
            }
            ModalityPart::VideoFrames {
                width,
                height,
                fps,
                frames,
            } => {
                self.media
                    .video(*width, *height, *fps, frames.len())
                    .map_err(invalid)?;
                self.container(frames)?;
                for frame in frames.iter() {
                    require(
                        frame.len() == (*width * *height * 3) as usize,
                        "invalid RGB frame length",
                    )?;
                }
                frames.iter().map(Vec::capacity).sum()
            }
        };
        self.media.bytes(bytes).map_err(invalid)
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
                pcm: vec![0.; frames * usize::from(channels)].into(),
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
