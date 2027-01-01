//! Structural splitting uses Unicode scalars. Allocation limits use bytes.
use anyhow::{Result, ensure};
use std::rc::Rc;
use tachikoma_core::{Passage, Save, continues_word, passage_tokens};

const MAX_TITLE: usize = 1024;
const MAX_PATH: usize = 4096;
const MAX_PREPARED: usize = 64 * 1024 * 1024;
const CHILD_OVERHEAD: usize = 4096;
const TOKEN_BYTES_PER_INPUT_BYTE: usize = 32;

/// Preflight both layouts before copying child text, tokenizing or embedding.
/// Reserve space for gaps, then charge each repeated heading and body byte
/// for a possible token descriptor and normalized text, plus a vector per hit.
pub(super) struct Budget {
    remaining: usize,
    check_text: bool,
}

impl Budget {
    pub fn new(request: &Save) -> Result<Self> {
        ensure!(
            request.title.len() <= MAX_TITLE,
            "Title exceeds 1024-byte budget"
        );
        ensure!(
            request.content.len() <= MAX_PREPARED,
            "Passage allocation budget exceeded"
        );
        Ok(Self {
            remaining: MAX_PREPARED - request.content.len(),
            check_text: false,
        })
    }

    pub fn for_runtime(request: &Save) -> Result<Self> {
        Ok(Self {
            check_text: true,
            ..Self::new(request)?
        })
    }

    pub fn media(&mut self, title: &str, caption_bytes: usize) -> Result<()> {
        self.allocate(title, title, caption_bytes)
    }

    pub fn charge(&mut self, heading: &str, parent: &str, bytes: usize) -> Result<()> {
        ensure!(
            heading.len() <= MAX_PATH,
            "Heading path exceeds 4096-byte budget"
        );
        if self.check_text {
            let cost = super::inference::passage_bytes(heading, bytes);
            ensure!(
                cost <= tachikoma_core::models::MAX_TEXT_BYTES,
                "Heading and body exceed model text byte limit"
            );
        }
        self.allocate(heading, parent, bytes)
    }

    fn allocate(&mut self, heading: &str, parent: &str, bytes: usize) -> Result<()> {
        let cost =
            CHILD_OVERHEAD + parent.len() + TOKEN_BYTES_PER_INPUT_BYTE * (heading.len() + bytes);
        self.remaining = self
            .remaining
            .checked_sub(cost)
            .ok_or_else(|| anyhow::anyhow!("Passage allocation budget exceeded"))?;
        Ok(())
    }
}

/// Only offsets and one shared heading per section are needed during preflight.
struct Child {
    joiner_start: usize,
    start: usize,
    end: usize,
    suffix_end: usize,
    overlap: usize,
    parent_order: usize,
    heading: Rc<str>,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "retrieval-eval", derive(serde::Serialize))]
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

    pub(super) fn split(self, request: &Save, budget: &mut Budget) -> Result<Vec<Passage>> {
        Ok(materialize(&request.content, self.layout(request, budget)?))
    }

    pub(super) fn preflight(self, request: &Save, budget: &mut Budget) -> Result<()> {
        self.layout(request, budget).map(drop)
    }

    fn layout(self, request: &Save, budget: &mut Budget) -> Result<Vec<Child>> {
        ensure!(!request.content.trim().is_empty(), "Empty document");
        let mut children = Vec::new();
        let mut parent_order = 0;
        sections(request, |mut offset, mut rest, heading| {
            while !rest.is_empty() {
                let (parent, tail) = rest.split_at(boundary(rest, self.parent, 0));
                let first = children.len();
                let mut cursor = 0;
                let mut previous = 0;
                while cursor < parent.len() {
                    let (start, overlap) = if previous == cursor {
                        self.prefix(parent, cursor)
                    } else {
                        (cursor, 0)
                    };
                    let end = cursor + boundary(&parent[cursor..], self.child - overlap, 0);
                    // Whitespace alone carries no evidence, even if an overlap
                    // or the heading would otherwise make it searchable.
                    if !parent[cursor..end].trim().is_empty() {
                        budget.charge(&heading, &heading, end - start)?;
                        children.push(Child {
                            joiner_start: offset + previous.min(start),
                            start: offset + start,
                            end: offset + end,
                            suffix_end: offset + end,
                            overlap,
                            parent_order,
                            heading: heading.clone(),
                        });
                        previous = end;
                    }
                    cursor = end;
                }
                // Only attach gaps inside this parent. Entirely blank parents
                // contribute neither searchable children nor context.
                if let Some(last) = children[first..].last_mut() {
                    last.suffix_end = offset + parent.len();
                    parent_order += 1;
                }
                offset += parent.len();
                rest = tail;
            }
            Ok(())
        })?;
        Ok(children)
    }

    /// Shrink the repeated suffix if it would force a hard cut in a word
    /// that fits in a fresh child. Bound lookahead even on long unbroken runs.
    fn prefix(self, parent: &str, cursor: usize) -> (usize, usize) {
        let word = parent[cursor..]
            .chars()
            .take(self.child + 1)
            .take_while(|&c| continues_word(c))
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

/// Keep gaps outside searchable text. Overlapping slices already contain
/// the repeated prefix, so they never need a separator.
fn materialize(content: &str, children: Vec<Child>) -> Vec<Passage> {
    let mut passages = Vec::with_capacity(children.len());
    for child in children {
        let text = &content[child.start..child.end];
        passages.push(Passage {
            original: None,
            parent_order: child.parent_order,
            parent_title: child.heading.to_string(),
            joiner: content[child.joiner_start..child.start].into(),
            suffix: content[child.end..child.suffix_end].into(),
            start_byte: child.start,
            end_byte: child.end,
            content: text.into(),
            heading_path: child.heading.to_string(),
            overlap_prefix_len: child.overlap,
            tokens: passage_tokens(&child.heading, text),
            metadata: Default::default(),
            vector: None,
        });
    }
    passages
}

/// Visit sections one at a time, so even a deep repeated path is checked
/// before retaining any child layout for that section.
fn sections(
    request: &Save,
    mut visit: impl FnMut(usize, &str, Rc<str>) -> Result<()>,
) -> Result<()> {
    let mut path = vec![(0, request.title.as_str())];
    let mut start = 0;
    let mut offset = 0;
    let mut fence = None;
    let title = |path: &[(usize, &str)]| -> Result<Rc<str>> {
        let bytes = path.iter().map(|(_, name)| name.len()).sum::<usize>() + 3 * (path.len() - 1);
        ensure!(bytes <= MAX_PATH, "Heading path exceeds 4096-byte budget");
        Ok(path
            .iter()
            .map(|(_, name)| *name)
            .collect::<Vec<_>>()
            .join(" / ")
            .into())
    };
    for line in request.content.split_inclusive('\n') {
        let trimmed = line.trim_start_matches(' ');
        let structural = line.len() - trimmed.len() <= 3;
        let marker = if structural {
            fence_marker(trimmed)
        } else {
            None
        };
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
        let trimmed = trimmed.trim_end();
        let name = trimmed.trim_start_matches('#');
        let level = trimmed.len() - name.len();
        if structural && (1..=6).contains(&level) && name.starts_with(char::is_whitespace) {
            if !request.content[start..offset].trim().is_empty() {
                visit(start, &request.content[start..offset], title(&path)?)?;
                start = offset;
            }
            ensure!(
                name.trim().len() <= MAX_TITLE,
                "Markdown heading exceeds 1024-byte budget"
            );
            path.retain(|(depth, _)| *depth < level);
            path.push((level, name.trim()));
        }
        offset += line.len();
    }
    visit(start, &request.content[start..], title(&path)?)
}

/// A closing fence must match the opening character and be at least as wide.
fn fence_marker(trimmed: &str) -> Option<(char, usize, &str)> {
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
            .rmatch_indices(|c| !continues_word(c))
            .next()
            .map(|(i, c)| i + c.len()),
        _ => return end,
    };
    cut.filter(|&i| level == 3 || !prefix[..i].trim().is_empty())
        .unwrap_or_else(|| boundary(text, budget, level + 1))
}
