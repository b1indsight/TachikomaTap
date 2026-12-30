//! Reject malformed inputs before any blob, job or inference side effects.
use super::MemoryError::{self, InvalidInput};
use serde_json::{Map, Value};
use tachikoma_core::{Query, Save};

/// PostgreSQL rejects U+0000 in JSONB keys as well as string values.
fn invalid_metadata(object: &Map<String, Value>) -> bool {
    fn invalid(value: &Value) -> bool {
        match value {
            Value::String(text) => text.contains('\0'),
            Value::Array(items) => items.iter().any(invalid),
            Value::Object(object) => invalid_metadata(object),
            _ => false,
        }
    }
    object
        .iter()
        .any(|(key, value)| key.contains('\0') || invalid(value))
}

pub(super) fn query(request: &Query) -> Result<(), MemoryError> {
    if request.namespace.trim().is_empty() || request.top_k == 0 {
        return Err(InvalidInput("Provide namespace and a positive top_k"));
    }
    if std::iter::once(&request.namespace)
        .chain(&request.session_id)
        .chain(&request.query)
        .chain(&request.filters.source_id)
        .chain(&request.filters.tags)
        .any(|s| s.contains('\0'))
        || invalid_metadata(&request.filters.metadata)
    {
        return Err(InvalidInput("Query fields cannot contain U+0000"));
    }
    Ok(())
}

pub(super) fn document(request: &Save) -> Result<(), MemoryError> {
    let fields = [
        &request.namespace,
        &request.source_id,
        &request.agent_id,
        &request.title,
        &request.content,
    ];
    if fields.iter().any(|s| s.trim().is_empty()) {
        return Err(InvalidInput("Document fields must be nonempty"));
    }
    if fields
        .into_iter()
        .chain(&request.tags)
        .any(|s| s.contains('\0'))
        || invalid_metadata(&request.metadata)
        || request.spans.iter().any(|span| {
            span.heading_path.as_ref().is_some_and(|s| s.contains('\0'))
                || invalid_metadata(&span.metadata)
        })
    {
        return Err(InvalidInput("Document fields cannot contain U+0000"));
    }
    // For attachment saves reject a known expired default before publication.
    // SQL still checks deadlines that expire during processing. Text-only
    // saves keep their existing default-start check at commit.
    let invalid_interval = match (request.valid_from, request.valid_until) {
        (Some(start), Some(end)) => start >= end,
        (None, Some(end)) if !request.attachments.is_empty() => end <= chrono::Utc::now(),
        _ => false,
    };
    if request.tags.iter().any(|tag| tag.trim().is_empty()) || invalid_interval {
        return Err(InvalidInput("Invalid tags or validity interval"));
    }
    Ok(())
}
