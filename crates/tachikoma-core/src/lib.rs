//! Contracts shared by the MCP, memory and persistence layers.

pub mod models;
use async_trait::async_trait;
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::HashMap;
use uuid::Uuid;

pub mod consolidation;

/// Replace a live note at the expected version. Zero creates a new note.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Put {
    pub namespace: String,
    pub session_id: String,
    pub topic: String,
    pub key: String,
    pub agent_id: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub expected_version: u64,
    pub ttl_seconds: u32,
}

/// Continue a poll using the same filters and the previous page's next_cursor.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyncRequest {
    pub namespace: String,
    pub session_id: String,
    pub since_cursor: u64,
    pub topic: Option<String>,
    /// All requested tags must be present.
    #[serde(default)]
    pub tags: Vec<String>,
    pub limit: Option<std::num::NonZeroUsize>,
}

/// Remove a live note, optionally checking its current version first.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Delete {
    pub namespace: String,
    pub session_id: String,
    pub topic: String,
    pub key: String,
    pub expected_version: Option<u64>,
}

/// Missing notes leave the session cursor unchanged.
#[derive(Debug, Serialize)]
pub struct DeleteResult {
    pub deleted: bool,
    pub session_cursor: u64,
}

/// Rejected writes never advance a cursor or evict a live note.
#[derive(Debug, PartialEq, Eq)]
pub enum BlackboardError {
    Conflict { expected: u64, actual: u64 },
    InvalidTtl { max_seconds: u32 },
    EntryTooLarge,
    SessionCapacity,
}

/// The latest live revision of a note in the requested session.
#[derive(Clone, Debug, Serialize)]
pub struct Entry {
    pub entry_id: Uuid,
    pub topic: String,
    pub key: String,
    pub agent_id: String,
    pub content: String,
    pub tags: Vec<String>,
    /// Use this write cursor for CAS. A key may skip versions between updates.
    pub version: u64,
    pub session_cursor: u64,
    pub expires_at: DateTime<Utc>,
}

/// A partial page stops at its last entry. A final page covers the full session cursor.
#[derive(Serialize)]
pub struct SyncPage {
    pub entries: Vec<Entry>,
    pub next_cursor: u64,
    pub has_more: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Span {
    /// Exclusive UTF-8 byte offset. Consecutive spans are separated by a newline.
    pub end: usize,
    /// Full path for indexing this child. Defaults to the document title.
    pub heading_path: Option<String>,
    /// Unicode characters repeated from the end of the preceding span.
    #[serde(default)]
    pub overlap_prefix_len: usize,
    pub metadata: Map<String, Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Save {
    #[serde(default)]
    pub spans: Vec<Span>,
    pub namespace: String,
    pub source_id: String,
    pub title: String,
    pub agent_id: String,
    pub content: String,
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Scope {
    ShortTerm,
    LongTerm,
    Both,
}

#[derive(Deserialize, JsonSchema, Default, PartialEq, Clone)]
#[serde(deny_unknown_fields)]
pub struct Filters {
    #[serde(default)]
    pub metadata: Map<String, Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Query {
    pub namespace: String,
    pub session_id: Option<String>,
    pub scope: Scope,
    pub mode: String,
    #[serde(default = "text_modality")]
    pub query_modality: String,
    pub query: Option<String>,
    #[serde(default)]
    pub filters: Filters,
    pub top_k: usize,
    #[serde(default)]
    pub rerank: bool,
}

impl Query {
    /// Plain BM25 keeps the demo's raw-score ordering across both tiers.
    pub fn lexical_only(&self) -> bool {
        self.mode == "lexical_bm25" && !self.rerank
    }
}

fn text_modality() -> String {
    "text".into()
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    ShortTerm,
    LongTerm,
}

// Generate the stored fields separately so serialization can add the
// computed parent ID without maintaining another copy of the field list.
#[derive(Serialize)]
#[serde(remote = "Self")]
pub struct Block {
    /// Pin parent reads to the save that produced this hit. Live notes have no parent.
    #[serde(skip)]
    pub parent_revision: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heading_path: Option<String>,
    pub passage_id: String,
    pub position: usize,
    pub metadata: Value,
    pub tier: Tier,
    pub doc_id: Uuid,
    pub source: String,
    pub content: String,
    pub score: f64,
}

impl Block {
    /// The document is currently the only durable parent. Live notes have none.
    pub fn parent_id(&self) -> Option<Uuid> {
        matches!(self.tier, Tier::LongTerm).then_some(self.doc_id)
    }
}

impl Serialize for Block {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Hit<'a> {
            #[serde(flatten, with = "Block")]
            block: &'a Block,
            #[serde(skip_serializing_if = "Option::is_none")]
            parent_id: Option<Uuid>,
        }

        Hit {
            block: self,
            parent_id: self.parent_id(),
        }
        .serialize(serializer)
    }
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JobRequest {
    pub job_id: Uuid,
}

#[derive(Serialize)]
pub struct Job {
    pub job_id: Uuid,
    pub document_id: Uuid,
    pub status: String,
    pub passage_ids: Vec<String>,
    pub embedding_count: i32,
    pub attempt_count: i32,
    pub error: Option<String>,
}

/// Atomic, process-local mutations and reads scoped to a namespace and session.
pub trait BlackboardStore: Send + Sync {
    fn put(&self, request: Put) -> Result<Entry, BlackboardError>;
    fn delete(&self, request: Delete) -> Result<DeleteResult, BlackboardError>;
    fn sync(&self, request: SyncRequest) -> SyncPage;
    fn search(&self, namespace: &str, session: &str, terms: &[String]) -> Vec<Block>;
}

/// A prepared child. Its position in the parent defines its stable identity.
#[derive(Serialize, Debug)]
pub struct Passage {
    pub content: String,
    pub heading_path: String,
    pub overlap_prefix_len: usize,
    pub metadata: Map<String, Value>,
    pub tokens: Vec<String>,
    pub vector: Option<Vec<f32>>,
}

/// Complete, ordered text for one selected parent revision.
pub struct Parent {
    pub title: String,
    pub content: String,
}

pub trait Embedder: Send + Sync {
    fn model_id(&self) -> &'static str;
    /// Embed each (heading path, raw passage) pair in input order.
    fn documents(&self, passages: Vec<(&str, &str)>) -> anyhow::Result<Vec<Vec<f32>>>;
    fn query(&self, text: &str) -> anyhow::Result<Vec<f32>>;
}

pub trait Reranker: Send + Sync {
    /// Return one score per candidate in the original order.
    fn rerank(&self, text: &str, candidates: Vec<&str>) -> anyhow::Result<Vec<f64>>;
}

pub trait TextModels: Embedder + Reranker {}

/// Validated long-term routes. Only the lexical route invokes the scorer.
pub enum Search<'a> {
    Metadata,
    Bm25(&'a [String]),
    Vector(&'a [f32], &'a str),
}

/// One worker consumes reserved jobs. A successful write publishes the passage
/// and its terminal job state atomically.
#[async_trait]
pub trait LongTermStore: Send + Sync {
    async fn enqueue(&self, request: &Save) -> anyhow::Result<Job>;
    async fn begin(&self, id: Uuid) -> anyhow::Result<()>;
    async fn commit(
        &self,
        id: Uuid,
        request: Save,
        passages: Vec<Passage>,
        model: Option<&str>,
    ) -> anyhow::Result<()>;
    async fn fail(&self, id: Uuid, reason: &str) -> anyhow::Result<()>;
    async fn status(&self, id: Uuid) -> anyhow::Result<Job>;
    /// Return the selected parents keyed by committed save ID, skipping stale revisions.
    async fn parents(
        &self,
        namespace: &str,
        revisions: &[Uuid],
    ) -> anyhow::Result<HashMap<Uuid, Parent>>;
    async fn search(
        &self,
        namespace: &str,
        filters: &Filters,
        search: Search<'_>,
        limit: usize,
    ) -> anyhow::Result<Vec<Block>>;
}

/// Use the same word boundaries at ingest time and on both query paths.
pub fn words(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|word| !word.is_empty())
        .map(str::to_lowercase)
        .collect()
}
