//! Reject malformed inputs before any blob, job or inference side effects.
use super::MemoryError::{self, InvalidInput};
use serde_json::{Map, Value};
use tachikoma_core::{Filters, Query, Save, Scope};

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
    // Only the in-memory lexical route can use a scope that PostgreSQL
    // cannot represent. Query text and filters retain their own checks.
    let local = matches!(request.scope, Scope::ShortTerm)
        && request.lexical_only()
        && request.query_modality == "text"
        && request.query_attachments.is_empty()
        && !request.enable_query_captioning
        && request.filters == Filters::default();
    let invalid_scope = request.namespace.contains('\0')
        || request
            .session_id
            .as_ref()
            .is_some_and(|id| id.contains('\0'));
    if (!local && invalid_scope)
        || request
            .query
            .iter()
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
    if request.tags.iter().any(|tag| tag.trim().is_empty()) {
        return Err(InvalidInput("Invalid tags"));
    }
    Ok(())
}
