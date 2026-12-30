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
pub mod media;

/// Replace a live note at the expected version. Zero creates a new note.
#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields, bound(deserialize = "A: Deserialize<'de>"))]
pub struct Put<A = media::Attachment> {
    #[serde(default)]
    pub attachments: Vec<A>,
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
    Media(media::MediaError),
    SessionCapacity,
}

/// The latest live revision of a note in the requested session.
#[derive(Clone, Debug, Serialize)]
pub struct Entry {
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<media::Attachment>,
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
    pub attachments: Vec<media::AttachmentInput>,
    #[serde(default)]
    pub spans: Vec<Span>,
    #[serde(default)]
    pub tags: Vec<String>,
    pub valid_from: Option<DateTime<Utc>>,
    pub valid_until: Option<DateTime<Utc>>,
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
    pub document_id: Option<Uuid>,
    pub source_id: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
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
    #[serde(default)]
    pub query_attachments: Vec<media::AttachmentInput>,
    #[serde(default)]
    pub enable_query_captioning: bool,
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
pub struct Block {
    /// Pin parent reads to the save that produced this hit. Live notes have no parent.
    #[serde(skip)]
    pub parent_revision: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<Uuid>,
    #[serde(flatten)]
    pub provenance: Option<Provenance>,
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

/// Document attributes kept separate from caller-controlled passage metadata.
#[derive(Serialize)]
pub struct Provenance {
    pub modality: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub asset_id: Option<Uuid>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub media_caption: Option<String>,
    #[serde(skip)]
    pub attachment: Option<media::Reference>,
    pub source_kind: String,
    pub parent_order: i32,
    pub start_byte: Option<i64>,
    pub end_byte: Option<i64>,
    pub overlap_prefix_len: i32,
    pub agent_id: String,
    pub tags: Vec<String>,
    pub valid_from: DateTime<Utc>,
    pub valid_until: Option<DateTime<Utc>>,
    pub recorded_at: DateTime<Utc>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct MemoryDelete {
    pub namespace: String,
    pub source_id: Option<String>,
    pub document_id: Option<Uuid>,
}

#[derive(Serialize)]
pub struct Deleted {
    pub deleted_documents: u64,
    pub deleted_chunks: u64,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct JobRequest {
    pub job_id: Uuid,
}

#[derive(Serialize)]
pub struct Job {
    pub job_kind: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sources: Option<Value>,
    pub retry_at: Option<DateTime<Utc>>,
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
    /// A separate media child uses its caption as content and has no text offsets.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub original: Option<media::Original>,
    /// Zero-based parent ordinal. Explicit spans share the document parent.
    pub parent_order: usize,
    /// Heading to display when expanding this parent.
    pub parent_title: String,
    /// Separator before the non-overlapping text when joining this child.
    pub joiner: String,
    /// Unindexed whitespace after the last child, retained for parent expansion.
    pub suffix: String,
    /// Half-open byte range in the original UTF-8 input, including overlap.
    pub start_byte: usize,
    pub end_byte: usize,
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

/// Compare the expected ordinal as well as the durable job ID on every write.
#[derive(Debug, Clone, Copy)]
pub struct Attempt {
    pub job_id: Uuid,
    pub number: i32,
}

impl Attempt {
    pub fn first(job_id: Uuid) -> Self {
        Self { job_id, number: 1 }
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum Start {
    Started,
    /// PostgreSQL's clock still has time left on the previous backoff.
    Wait(std::time::Duration),
    /// Nothing was claimed. Never fail another running attempt on this path.
    Inactive,
}

/// Only a confirmed transition allows the worker to skip reconciliation.
pub enum FailureUpdate {
    Failed,
    Unchanged,
}

/// One worker consumes reserved jobs. A successful write publishes the passage
/// and its terminal job state atomically.
#[async_trait]
pub trait LongTermStore: Send + Sync {
    /// Compare at write precision using the recording backend's default start.
    /// Replacement must still validate the interval at commit.
    async fn valid_interval(
        &self,
        start: Option<DateTime<Utc>>,
        end: DateTime<Utc>,
    ) -> anyhow::Result<bool>;

    /// Resolves only when this owner can never again read or advance its jobs.
    /// Transient write errors and unknown commit outcomes do not signal loss.
    async fn owner_lost(&self) {
        std::future::pending().await
    }

    async fn enqueue(&self, request: &Save) -> anyhow::Result<Job>;
    /// Reserve a scoped summary and record its immutable source revisions.
    async fn enqueue_summary(
        &self,
        source: &consolidation::SummarySource<'_>,
    ) -> anyhow::Result<Uuid>;
    /// Schedule a new attempt only while the current attempt is running.
    async fn retry(
        &self,
        attempt: Attempt,
        reason: &str,
        delay: std::time::Duration,
    ) -> anyhow::Result<()>;
    async fn begin(&self, attempt: Attempt) -> anyhow::Result<Start>;
    async fn commit(
        &self,
        attempt: Attempt,
        request: Save,
        passages: Vec<Passage>,
        model: Option<&str>,
    ) -> anyhow::Result<()>;
    async fn fail(&self, attempt: Attempt, reason: &str) -> anyhow::Result<FailureUpdate>;
    async fn status(&self, id: Uuid) -> anyhow::Result<Job>;
    /// Cancel pending writes and delete exactly one scoped source or document.
    async fn delete(&self, request: MemoryDelete) -> anyhow::Result<Deleted>;
    /// Return selected parents by ID, skipping stale (parent ID, revision) pairs.
    async fn parents(
        &self,
        namespace: &str,
        keys: &[(Uuid, Uuid)],
    ) -> anyhow::Result<HashMap<Uuid, Parent>>;
    async fn search(
        &self,
        namespace: &str,
        filters: &Filters,
        search: Search<'_>,
        limit: usize,
    ) -> anyhow::Result<Vec<Block>>;
}

fn is_cjk(c: char) -> bool {
    matches!(c, '\u{3400}'..='\u{9fff}' | '\u{f900}'..='\u{faff}'
        | '\u{20000}'..='\u{323af}' | '\u{3040}'..='\u{30ff}' | '\u{ac00}'..='\u{d7af}')
}

/// Characters that can continue a multi-character search term. CJK scalars
/// are independent terms and also provide safe cuts for the RAG splitter.
pub fn continues_word(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk(c)
}

/// Use the same word boundaries at ingest time and on both query paths.
pub fn words(text: &str) -> Vec<String> {
    let mut terms = Vec::new();
    let mut start = 0;
    for (end, c) in text.char_indices().chain([(text.len(), ' ')]) {
        if continues_word(c) {
            continue;
        }
        if start < end {
            // Lowercase before slicing so context-sensitive mappings such as
            // Greek final sigma see the complete word. Each byte becomes two
            // hex digits in PostgreSQL, whose lexemes must fit in 2 KiB.
            let lower = text[start..end].to_lowercase();
            if lower.len() <= 1000 {
                terms.push(lower);
            } else {
                let mut rest = lower.as_str();
                while !rest.is_empty() {
                    let (term, tail) = rest.split_at(rest.floor_char_boundary(1000));
                    terms.push(term.to_owned());
                    rest = tail;
                }
            }
        }
        if is_cjk(c) {
            terms.push(c.to_string());
        }
        start = end + c.len_utf8();
    }
    terms
}

/// Index headings and bodies as distinct runs, retaining term frequencies.
pub fn passage_tokens(heading: &str, content: &str) -> Vec<String> {
    let mut tokens = words(heading);
    tokens.extend(words(content));
    tokens
}
