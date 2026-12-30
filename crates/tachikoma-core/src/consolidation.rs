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
