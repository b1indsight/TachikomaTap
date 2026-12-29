//! Structural text splitting. All budgets count Unicode scalar values.
use anyhow::{Result, ensure};
use tachikoma_core::{Passage, Save, words};

#[derive(Clone, Copy)]
pub struct Chunking {
    parent: usize,
    child: usize,
    overlap: usize,
}

impl Default for Chunking {
    fn default() -> Self {
        Self {
            parent: 4096,
            child: 768,
            overlap: 64,
        }
    }
}

impl Chunking {
    /// Maximum overlap is included in the child budget and never crosses a parent boundary.
    pub fn new(parent: usize, child: usize, overlap: usize) -> Result<Self> {
        ensure!(
            parent > child && child > overlap,
            "Require parent > child > overlap"
        );
        Ok(Self {
            parent,
            child,
            overlap,
        })
    }

    pub(super) fn split(self, request: &Save) -> Result<Vec<Passage>> {
        ensure!(!request.content.trim().is_empty(), "Empty document");
        let mut passages = Vec::new();
        let mut parent_order = 0;
        for (offset, section, heading) in sections(request) {
            let mut rest = section;
            while !rest.is_empty() {
                let (parent, tail) = rest.split_at(boundary(rest, self.parent, 0));
                let mut cursor = 0;
                while cursor < parent.len() {
                    let (start, overlap) = self.prefix(parent, cursor);
                    let end = cursor + boundary(&parent[cursor..], self.child - overlap, 0);
                    let text = &parent[start..end];
                    let mut tokens = words(&heading);
                    tokens.extend(words(text));
                    let start_byte = offset + section.len() - rest.len() + start;
                    passages.push(Passage {
                        parent_order,
                        parent_title: heading.clone(),
                        joiner: String::new(),
                        start_byte,
                        end_byte: start_byte + text.len(),
                        content: text.into(),
                        heading_path: heading.clone(),
                        overlap_prefix_len: overlap,
                        tokens,
                        metadata: Default::default(),
                        vector: None,
                    });
                    cursor = end;
                }
                parent_order += 1;
                rest = tail;
            }
        }
        Ok(passages)
    }

    /// Shrink the repeated suffix if it would force a hard cut in a word
    /// that fits in a fresh child. Bound lookahead even on long unbroken runs.
    fn prefix(self, parent: &str, cursor: usize) -> (usize, usize) {
        let word = parent[cursor..]
            .chars()
            .take(self.child + 1)
            .take_while(|c| c.is_alphanumeric())
            .count();
        let budget = if word <= self.child {
            self.overlap.min(self.child - word)
        } else {
            self.overlap
        };
        let mut start = cursor;
        let mut overlap = 0;
        for (i, _) in parent[..cursor].char_indices().rev().take(budget) {
            start = i;
            overlap += 1;
        }
        (start, overlap)
    }
}

/// Keep ATX headings in the source and carry their ancestor path into each child.
fn sections(request: &Save) -> Vec<(usize, &str, String)> {
    let mut result = Vec::new();
    let mut path = vec![(0, request.title.as_str())];
    let mut start = 0;
    let mut offset = 0;
    let mut fence = None;
    let title = |path: &[(usize, &str)]| {
        path.iter()
            .map(|(_, name)| *name)
            .collect::<Vec<_>>()
            .join(" / ")
    };
    for line in request.content.split_inclusive('\n') {
        let trimmed = line.trim();
        let marker = fence_marker(line);
        if let Some((delimiter, width)) = fence {
            if marker.is_some_and(|(c, n, tail)| c == delimiter && n >= width && tail.is_empty()) {
                fence = None;
            }
            offset += line.len();
            continue;
        }
        if let Some((c, n, tail)) = marker
            && (c != '`' || !tail.contains('`'))
        {
            fence = Some((c, n));
        }
        let name = trimmed.trim_start_matches('#');
        let level = trimmed.len() - name.len();
        if (1..=6).contains(&level) && name.starts_with(char::is_whitespace) {
            if !request.content[start..offset].trim().is_empty() {
                result.push((start, &request.content[start..offset], title(&path)));
                start = offset;
            }
            path.retain(|(depth, _)| *depth < level);
            path.push((level, name.trim()));
        }
        offset += line.len();
    }
    result.push((start, &request.content[start..], title(&path)));
    result
}

/// A closing fence must match the opening character and be at least as wide.
fn fence_marker(line: &str) -> Option<(char, usize, &str)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let marker = trimmed.chars().next()?;
    if !matches!(marker, '`' | '~') {
        return None;
    }
    let tail = trimmed.trim_start_matches(marker);
    let width = trimmed.len() - tail.len();
    (width >= 3).then_some((marker, width, tail.trim()))
}

/// Descend from paragraphs through list/line, sentence and word breaks to a hard cut.
fn boundary(text: &str, budget: usize, level: usize) -> usize {
    let Some((end, _)) = text.char_indices().nth(budget) else {
        return text.len();
    };
    let prefix = &text[..end];
    let cut = match level {
        0 => prefix.rfind("\n\n").map(|i| i + 2),
        1 => prefix.rfind('\n').map(|i| i + 1),
        2 => prefix
            .rmatch_indices(['.', '!', '?', '。', '！', '？'])
            .next()
            .map(|(i, c)| i + c.len()),
        3 => prefix
            .rmatch_indices(|c: char| !c.is_alphanumeric())
            .next()
            .map(|(i, c)| i + c.len()),
        _ => return end,
    };
    cut.filter(|&i| level == 3 || !prefix[..i].trim().is_empty())
        .unwrap_or_else(|| boundary(text, budget, level + 1))
}
