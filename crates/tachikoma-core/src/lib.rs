//! Contracts shared by the text demo's MCP, memory and persistence layers.

use async_trait::async_trait;
use chrono::{DateTime, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Put {
    pub namespace: String,
    pub session_id: String,
    pub topic: String,
    pub key: String,
    pub agent_id: String,
    pub content: String,
    pub expected_version: u64,
    pub ttl_seconds: u32,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SyncRequest {
    pub namespace: String,
    pub session_id: String,
    pub since_cursor: u64,
    pub limit: Option<std::num::NonZeroUsize>,
}

#[derive(Clone, Serialize)]
pub struct Entry {
    pub entry_id: Uuid,
    pub topic: String,
    pub key: String,
    pub agent_id: String,
    pub content: String,
    pub version: u64,
    pub session_cursor: u64,
    pub expires_at: DateTime<Utc>,
}

#[derive(Serialize)]
pub struct SyncPage {
    pub entries: Vec<Entry>,
    pub next_cursor: u64,
    pub has_more: bool,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct Save {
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

#[derive(Deserialize, JsonSchema, Default)]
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
    pub query_modality: String,
    pub query: Option<String>,
    #[serde(default)]
    pub filters: Filters,
    pub top_k: usize,
    pub rerank: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Tier {
    ShortTerm,
    LongTerm,
}

#[derive(Serialize)]
pub struct Block {
    pub tier: Tier,
    pub doc_id: Uuid,
    pub source: String,
    pub content: String,
    pub score: f64,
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
    pub attempt_count: i32,
    pub error: Option<String>,
}

/// A failed conditional write returns the actual version without moving the cursor.
pub trait BlackboardStore: Send + Sync {
    fn put(&self, request: Put) -> Result<Entry, u64>;
    fn sync(&self, request: SyncRequest) -> SyncPage;
    fn search(&self, namespace: &str, session: &str, terms: &[String]) -> Vec<Block>;
}

/// Validated long-term routes. Only the lexical route invokes the scorer.
pub enum Search<'a> {
    Metadata,
    Bm25(&'a [String]),
}

/// One worker consumes reserved jobs. A successful write publishes the passage
/// and its terminal job state atomically.
#[async_trait]
pub trait LongTermStore: Send + Sync {
    async fn enqueue(&self, request: &Save) -> anyhow::Result<Job>;
    async fn ingest(&self, job_id: Uuid, request: Save) -> anyhow::Result<()>;
    async fn status(&self, id: Uuid) -> anyhow::Result<Job>;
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
