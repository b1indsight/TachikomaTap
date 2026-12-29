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
    /// Overlap is included in the child budget and never crosses a parent boundary.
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
                let mut start = 0;
                let mut overlap = 0;
                while cursor < parent.len() {
                    let end = cursor + boundary(&parent[cursor..], self.child - overlap, 0);
                    let text = &parent[start..end];
                    let mut tokens = words(&heading);
                    tokens.extend(words(text));
                    let start_byte = offset + section.len() - rest.len() + start;
                    passages.push(Passage {
                        parent_order,
                        start_byte,
                        end_byte: start_byte + text.len(),
                        content: text.into(),
                        heading_path: heading.clone(),
                        overlap_prefix_len: overlap,
                        tokens,
                        metadata: Default::default(),
                        vector: None,
                    });
                    start = end;
                    overlap = 0;
                    for (i, _) in parent[..end].char_indices().rev().take(self.overlap) {
                        start = i;
                        overlap += 1;
                    }
                    cursor = end;
                }
                parent_order += 1;
                rest = tail;
            }
        }
        Ok(passages)
    }
}

/// Keep ATX headings in the source and carry their ancestor path into each child.
fn sections(request: &Save) -> Vec<(usize, &str, String)> {
    let mut result = Vec::new();
    let mut path = vec![(0, request.title.as_str())];
    let mut start = 0;
    let mut offset = 0;
    let title = |path: &[(usize, &str)]| {
        path.iter()
            .map(|(_, name)| *name)
            .collect::<Vec<_>>()
            .join(" / ")
    };
    for line in request.content.split_inclusive('\n') {
        let trimmed = line.trim();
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
            .rmatch_indices(char::is_whitespace)
            .next()
            .map(|(i, c)| i + c.len()),
        _ => return end,
    };
    cut.filter(|&i| !prefix[..i].trim().is_empty())
        .unwrap_or_else(|| boundary(text, budget, level + 1))
}
