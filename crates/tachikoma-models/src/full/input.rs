//! Bound captured request data before admission. Pixel headers and PCM values
//! are checked on the worker before decoding or allocating model tensors.

use tachikoma_core::models::{ModalityInput, ModalityPart, ModelError, SummarizationBatch};

pub(super) const REQUEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_PARTS: usize = 64;

fn require(condition: bool, message: &str) -> Result<(), ModelError> {
    if condition {
        Ok(())
    } else {
        Err(ModelError::Invalid(message.into()))
    }
}

/// One sample per second at most. Admission uses the iterator's exact
/// length, while the worker evaluates the indices once for the Python call.
pub(super) fn video_indices(frames: usize, fps: f32) -> impl ExactSizeIterator<Item = usize> {
    let step = f64::from(fps.max(1.));
    let count = (frames as f64 / step).ceil() as usize;
    (0..count).map(move |i| (i as f64 * step) as usize)
}

#[derive(Default)]
pub(super) struct Budget {
    bytes: usize,
    text: usize,
    metadata: usize,
    parts: usize,
    frames: usize,
    audio_ms: usize,
    clips: usize,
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
        self.text += text.capacity();
        require(self.text <= 32768, "text budget exceeded")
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
                self.audio_ms += (pcm.len() * 1000).div_ceil(rate * channels);
                // Feature extraction pads all clips to the longest in the request.
                self.clips += 1;
                require(
                    self.audio_ms <= 60000 && self.clips <= 8,
                    "audio budget exceeded",
                )?;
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
                self.frames += video_indices(frames.len(), *fps).len();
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
            !batch.entries.is_empty() && batch.entries.len() <= 32,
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
            for text in [&entry.topic, &entry.key, &entry.agent_id, &entry.content] {
                self.text(text)?;
            }
            self.container(&entry.tags)?;
            self.container(attachments)?;
            require(entry.tags.len() <= 64, "too many entry tags")?;
            for tag in &entry.tags {
                self.text(tag)?;
            }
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
