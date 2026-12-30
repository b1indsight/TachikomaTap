//! Derive citations from the captured revisions, never from generated text.
use anyhow::{Result, ensure};
use tachikoma_core::{
    Save,
    consolidation::SummarySource,
    media::ModelMedia,
    models::{ModelError, ModelRuntime, SummarizationBatch},
};

/// Group text up to the runtime limit. Resolve media one entry at a time so
/// the peak decoded allocation depends on one note, not the session size.
pub(super) async fn distill(
    source: &SummarySource<'_>,
    models: &dyn ModelRuntime,
    media: &dyn ModelMedia,
) -> Result<Save> {
    let snapshot = source.snapshot();
    let mut request = Save {
        attachments: vec![],
        namespace: snapshot.namespace.clone(),
        source_id: source.id().into(),
        agent_id: "consolidation".into(),
        title: String::new(),
        content: String::new(),
        tags: vec![],
        spans: vec![],
        valid_from: None,
        valid_until: None,
        metadata: Default::default(),
    };
    // Charge the compact scope strings actually submitted to the model.
    // The board may have reserved additional space in its own copy.
    let namespace = snapshot.namespace.clone();
    let session_id = snapshot.session_id.clone();
    let mut remaining = snapshot.entries.as_slice();
    while !remaining.is_empty() {
        // Never mix an attachment-bearing revision with another entry.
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
        // A typed context error comes from the real formatted processor.
        // Only text groups can split. Media is resolved once for its note.
        let mut pending = vec![group];
        while let Some(group) = pending.pop() {
            let mut entries = Vec::with_capacity(group.len());
            for entry in group {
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
            let summary = match models
                .summarize_blackboard(SummarizationBatch {
                    namespace: namespace.clone(),
                    session_id: session_id.clone(),
                    entries,
                })
                .await
            {
                Err(ModelError::ContextLimit(_)) if group.len() > 1 => {
                    let (left, right) = group.split_at(group.len() / 2);
                    pending.push(right);
                    pending.push(left);
                    continue;
                }
                result => result?,
            };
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
    }
    request.tags.sort();
    request.tags.dedup();
    Ok(request)
}
