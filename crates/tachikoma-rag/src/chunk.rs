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
    node: Option<usize>,
    start: usize,
    end: usize,
    suffix_end: usize,
    overlap: usize,
    parent_order: usize,
    parent_heading: Rc<str>,
    heading: Rc<str>,
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "retrieval-eval", derive(serde::Serialize))]
pub struct Chunking {
    parent: usize,
    child: usize,
    overlap: usize,
    #[cfg(feature = "retrieval-eval")]
    #[serde(skip)]
    outline: bool,
}

impl Default for Chunking {
    fn default() -> Self {
        Self {
            parent: 4096,
            child: 768,
            overlap: 64,
            #[cfg(feature = "retrieval-eval")]
            outline: false,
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
            #[cfg(feature = "retrieval-eval")]
            outline: false,
        })
    }

    /// Opt in only for evaluation saves with one span per outline node.
    /// Adjacent nodes sharing a branch_line share a parent, never a vector.
    #[cfg(feature = "retrieval-eval")]
    pub fn with_outline_spans(mut self) -> Self {
        self.outline = true;
        self
    }

    pub(super) fn automatic(self, request: &Save) -> bool {
        #[cfg(feature = "retrieval-eval")]
        if self.outline {
            return true;
        }
        request.spans.is_empty()
    }

    pub(super) fn split(self, request: &Save, budget: &mut Budget) -> Result<Vec<Passage>> {
        let children = self.layout(request, budget)?;
        Ok(materialize(request, children))
    }

    pub(super) fn preflight(self, request: &Save, budget: &mut Budget) -> Result<()> {
        self.layout(request, budget).map(drop)
    }

    fn layout(self, request: &Save, budget: &mut Budget) -> Result<Vec<Child>> {
        ensure!(!request.content.trim().is_empty(), "Empty document");
        let mut children: Vec<Child> = Vec::new();
        let mut split_section = |mut offset: usize,
                                 mut rest: &str,
                                 heading: Rc<str>,
                                 node: Option<usize>,
                                 continued: bool| {
            // The first node supplies the shared context heading. Each
            // descendant still gets its own path for BM25 and embedding.
            let parent_heading = if continued {
                children
                    .last()
                    .expect("previous outline node")
                    .parent_heading
                    .clone()
            } else {
                heading.clone()
            };
            let metadata_bytes = match node {
                Some(i) => serde_json::to_vec(&request.spans[i].metadata)?.len(),
                None => 0,
            };
            while !rest.is_empty() {
                let (parent, tail) = rest.split_at(boundary(rest, self.parent, 0));
                let first = children.len();
                let parent_order = children
                    .last()
                    .map_or(0, |last| last.parent_order + usize::from(!continued));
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
                        budget.charge(&heading, &parent_heading, end - start)?;
                        budget.remaining = budget
                            .remaining
                            .checked_sub(metadata_bytes)
                            .ok_or_else(|| anyhow::anyhow!("Passage allocation budget exceeded"))?;
                        children.push(Child {
                            joiner_start: if continued && first == children.len() {
                                offset - 1
                            } else {
                                offset + previous.min(start)
                            },
                            node,
                            start: offset + start,
                            end: offset + end,
                            suffix_end: offset + end,
                            overlap,
                            parent_order,
                            parent_heading: parent_heading.clone(),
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
                }
                offset += parent.len();
                rest = tail;
            }
            Ok(())
        };
        #[cfg(feature = "retrieval-eval")]
        if self.outline {
            outline_sections(request, self.parent, split_section)?;
            return Ok(children);
        }
        sections(request, |offset, body, heading| {
            split_section(offset, body, heading, None, false)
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
fn materialize(request: &Save, children: Vec<Child>) -> Vec<Passage> {
    let content = &request.content;
    let mut passages = Vec::with_capacity(children.len());
    for child in children {
        let text = &content[child.start..child.end];
        passages.push(Passage {
            original: None,
            parent_order: child.parent_order,
            parent_title: child.parent_heading.to_string(),
            joiner: content[child.joiner_start..child.start].into(),
            suffix: content[child.end..child.suffix_end].into(),
            start_byte: child.start,
            end_byte: child.end,
            content: text.into(),
            heading_path: child.heading.to_string(),
            overlap_prefix_len: child.overlap,
            tokens: passage_tokens(&child.heading, text),
            metadata: child
                .node
                .map(|i| request.spans[i].metadata.clone())
                .unwrap_or_default(),
            vector: None,
        });
    }
    passages
}

/// Input ends are UTF-8 offsets. Each node starts a fresh overlap window.
/// A node that exceeds the parent budget must be a branch of its own.
#[cfg(feature = "retrieval-eval")]
fn outline_sections(
    request: &Save,
    limit: usize,
    mut visit: impl FnMut(usize, &str, Rc<str>, Option<usize>, bool) -> Result<()>,
) -> Result<()> {
    let mut start = 0;
    let mut branch = None;
    let mut length = 0;
    for (i, span) in request.spans.iter().enumerate() {
        let text = request
            .content
            .get(start..span.end)
            .ok_or_else(|| anyhow::anyhow!("Invalid outline boundary"))?;
        ensure!(
            !text.trim().is_empty() && span.overlap_prefix_len == 0,
            "Invalid outline node"
        );
        ensure!(
            span.end == request.content.len() || request.content.as_bytes()[span.end] == b'\n',
            "Missing node separator"
        );
        let line = span
            .metadata
            .get("branch_line")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| anyhow::anyhow!("Missing branch line"))?;
        let continued = branch == Some(line);
        if continued {
            length += 1 + text.chars().count();
            ensure!(length <= limit, "Oversized outline branch");
        } else {
            branch = Some(line);
            length = text.chars().count();
        }
        let heading = span.heading_path.as_deref().unwrap_or(&request.title);
        ensure!(!heading.trim().is_empty(), "Missing outline heading");
        visit(start, text, Rc::from(heading), Some(i), continued)?;
        start = span.end + 1;
    }
    ensure!(start == request.content.len() + 1, "Incomplete outline");
    Ok(())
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

#[cfg(all(test, feature = "retrieval-eval"))]
#[test]
fn outline_overlap_is_local_and_context_preserves_node_separators() -> Result<()> {
    let mut request: Save = serde_json::from_value(serde_json::json!({
        "namespace": "manual", "source_id": "guide", "agent_id": "reader",
        "title": "Notes", "content": "根\n甲乙丙丁戊己\n尾",
        "spans": [
            {"end": 3, "metadata": {"branch_line": 1}},
            {"end": 22, "heading_path": "Notes / 根", "metadata": {"branch_line": 1, "line": 2}},
            {"end": 26, "metadata": {"branch_line": 3}}
        ]
    }))?;
    let config = Chunking::new(8, 4, 1)?;
    assert!(!config.automatic(&request));
    let tree = config.with_outline_spans();
    let children = tree.split(&request, &mut Budget::new(&request)?)?;
    let layout: Vec<_> = children
        .iter()
        .map(|child| {
            (
                child.parent_order,
                child.joiner.as_str(),
                child.content.as_str(),
                child.overlap_prefix_len,
            )
        })
        .collect();
    assert_eq!(
        layout,
        [
            (0, "", "根", 0),
            (0, "\n", "甲乙丙丁", 0),
            (0, "", "丁戊己", 1),
            (1, "", "尾", 0)
        ]
    );
    assert_eq!(children[2].metadata["line"], 2);
    assert_eq!(children[2].heading_path, "Notes / 根");
    assert_eq!(children[2].parent_title, "Notes");
    request.spans[2]
        .metadata
        .insert("branch_line".into(), 1.into());
    assert!(
        tree.preflight(&request, &mut Budget::new(&request)?)
            .is_err()
    );
    Ok(())
}
