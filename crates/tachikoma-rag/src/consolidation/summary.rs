//! Derive citations from the captured revisions, never from generated text.
use anyhow::{Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fmt::Write;
use tachikoma_core::{
    Save,
    consolidation::Snapshot,
    media::ModelMedia,
    models::{ModelRuntime, SummarizationBatch},
};

pub(super) fn provenance(snapshot: &Snapshot) -> (String, Value) {
    let entries: Vec<_> = snapshot
        .entries
        .iter()
        .map(|e| {
            json!({
                "entry_id":e.entry_id,"version":e.version,"topic":e.topic,"key":e.key,
                "agent_id":e.agent_id,"attachments":e.attachments
            })
        })
        .collect();
    let sources =
        json!({"namespace":snapshot.namespace,"session_id":snapshot.session_id,"entries":entries});
    let digest = Sha256::digest(sources.to_string().as_bytes());
    let mut source = String::from("blackboard:summary:");
    for byte in digest {
        write!(source, "{byte:02x}").unwrap();
    }
    (source, sources)
}

/// Group text up to the runtime limit. Resolve media one entry at a time so
/// the peak decoded allocation depends on one note, not the session size.
pub(super) async fn distill(
    snapshot: &Snapshot,
    source: &str,
    sources: &Value,
    models: &dyn ModelRuntime,
    media: &dyn ModelMedia,
) -> Result<Save> {
    let mut request = Save {
        namespace: snapshot.namespace.clone(),
        source_id: source.into(),
        agent_id: "consolidation".into(),
        title: String::new(),
        content: String::new(),
        tags: vec![],
        spans: vec![],
        valid_from: None,
        valid_until: None,
        metadata: serde_json::Map::from_iter([("sources".into(), sources.clone())]),
    };
    let mut remaining = snapshot.entries.as_slice();
    while !remaining.is_empty() {
        // Never mix an attachment-bearing revision with another entry.
        let namespace = snapshot.namespace.clone();
        let session_id = snapshot.session_id.clone();
        let first = &remaining[0];
        let costs = std::iter::once(first).chain(
            remaining[1..]
                .iter()
                .take_while(|e| first.attachments.is_empty() && e.attachments.is_empty()),
        );
        let count = crate::inference::batch_size(
            namespace.capacity() + session_id.capacity(),
            costs.map(|e| e.summary_text_bytes()),
        )?;
        let (group, tail) = remaining.split_at(count);
        remaining = tail;
        let mut entries = Vec::with_capacity(count);
        for entry in group {
            ensure!(
                entry.version != 0 && entry.version == entry.session_cursor,
                "Invalid source version"
            );
            let mut parts = Vec::with_capacity(entry.attachments.len());
            for attachment in &entry.attachments {
                let part = media
                    .resolve(&snapshot.namespace, attachment)
                    .await
                    .map_err(|error| {
                        anyhow::anyhow!("Cannot resolve summary attachment: {error:?}")
                    })?;
                parts.push(part);
            }
            entries.push((entry.clone(), parts));
        }
        let summary = models
            .summarize_blackboard(SummarizationBatch {
                namespace,
                session_id,
                entries,
            })
            .await?;
        ensure!(
            summary
                .source_entry_ids
                .iter()
                .copied()
                .eq(group.iter().map(|e| e.entry_id)),
            "Summary source mismatch"
        );
        ensure!(
            !summary.title.trim().is_empty()
                && !summary.summary_markdown.trim().is_empty()
                && !summary.tags.iter().any(|t| t.trim().is_empty()),
            "Invalid summary"
        );
        if request.title.is_empty() {
            request.title = summary.title;
        } else {
            request.content.push_str("\n\n## ");
            request.content.push_str(&summary.title);
            request.content.push_str("\n\n");
        }
        request.content.push_str(&summary.summary_markdown);
        request.tags.extend(summary.tags);
    }
    request.tags.sort();
    request.tags.dedup();
    Ok(request)
}
