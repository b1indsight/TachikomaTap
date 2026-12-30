//! Volatile blackboard claims for a background consolidation worker.

use crate::Entry;

/// Manual capture selector. Omitted topics include all live pending entries.
#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Flush {
    pub namespace: String,
    pub session_id: String,
    pub topics: Option<Vec<String>>,
}

/// Automatic polls select one due session. A flush bypasses trigger thresholds.
#[derive(Clone, Copy)]
pub enum Capture<'a> {
    Automatic,
    Flush {
        namespace: &'a str,
        session_id: &'a str,
        /// None selects all topics. An empty slice selects none.
        topics: Option<&'a [String]>,
    },
}

/// Why the board offered this snapshot.
#[derive(Debug, PartialEq, Eq, Clone, Copy)]
pub enum Trigger {
    Count,
    Tokens,
    Idle,
    PreExpiry,
    Flush,
    Retry,
}

/// One session's reserved live revisions in ascending cursor order.
pub struct Snapshot {
    pub namespace: String,
    pub session_id: String,
    pub trigger: Trigger,
    pub entries: Vec<Entry>,
}

/// A scoped identity borrowed from one immutable capture. The trigger is
/// deliberately excluded so explicit recovery targets the same document.
pub struct SummarySource<'a> {
    snapshot: &'a Snapshot,
    id: String,
    citations: serde_json::Value,
}

impl Snapshot {
    pub fn source(&self) -> Result<SummarySource<'_>, RejectedSource> {
        use serde_json::json;
        use sha2::{Digest, Sha256};
        use std::fmt::Write;
        let mut seen = std::collections::HashSet::new();
        let mut cursor = 0;
        let mut entries = Vec::with_capacity(self.entries.len());
        if self.namespace.trim().is_empty()
            || self.session_id.trim().is_empty()
            || self.entries.is_empty()
        {
            return Err(RejectedSource("Empty summary scope or batch"));
        }
        for e in &self.entries {
            if e.version <= cursor
                || e.version != e.session_cursor
                || e.entry_id.is_nil()
                || !seen.insert(e.entry_id)
            {
                return Err(RejectedSource("Invalid or unordered summary revision"));
            }
            cursor = e.version;
            entries.push(json!({
                "entry_id":e.entry_id,"version":e.version,"topic":e.topic,"key":e.key,
                "agent_id":e.agent_id,"attachments":e.attachments
            }));
        }
        // Bind even fields omitted from citations (body, tags, expiry) without
        // persisting the volatile payload. Equal counters after restart alone
        // never identify a revision.
        let digest = |input: &[u8]| {
            let mut hex = String::with_capacity(64);
            for byte in Sha256::digest(input) {
                write!(hex, "{byte:02x}").unwrap();
            }
            hex
        };
        let revisions = digest(&serde_json::to_vec(&self.entries).unwrap());
        let citations = json!({"namespace":self.namespace,"session_id":self.session_id,"entries":entries,"revision_digest":revisions});
        let id = format!(
            "blackboard:summary:{}",
            digest(&serde_json::to_vec(&citations).unwrap())
        );
        Ok(SummarySource {
            snapshot: self,
            id,
            citations,
        })
    }
}

impl SummarySource<'_> {
    pub fn snapshot(&self) -> &Snapshot {
        self.snapshot
    }
    pub fn id(&self) -> &str {
        &self.id
    }
    pub fn citations(&self) -> &serde_json::Value {
        &self.citations
    }
}

/// The store cannot reserve this exact source. Retrying unchanged revisions
/// automatically would repeat the same data error without creating a job.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct RejectedSource(pub &'static str);

/// Hold this claim across inference and persistence. Dropping it releases
/// surviving revisions for retry, including on task cancellation.
pub trait SummaryBatch: Send + Sync {
    fn snapshot(&self) -> &Snapshot;

    /// Consume the claim after durable success. Never covers newer revisions.
    fn acknowledge(self: Box<Self>);

    /// Return work for automatic retry, for example after a failed queue handoff.
    fn release(self: Box<Self>);

    /// End a failed job after exhausting its retry budget. Only a new explicit
    /// flush can claim these revisions again. Edits remain eligible automatically.
    fn fail_permanently(self: Box<Self>);
}

#[derive(Debug, PartialEq, Eq)]
pub enum CaptureError {
    /// Consolidation was not enabled on this board.
    Disabled,
    /// Retry when an outstanding batch finishes. Nothing was reserved.
    AtCapacity,
}

/// Poll on wake and on a timer. Stop draining on empty or at capacity.
pub trait ConsolidationSource: Send + Sync {
    /// Atomically select and reserve eligible versions. None means no match.
    fn capture(&self, request: Capture<'_>) -> Result<Option<Box<dyn SummaryBatch>>, CaptureError>;
}
