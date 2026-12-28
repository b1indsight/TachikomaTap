//! Bounded text ingestion and agent-directed retrieval.

use std::{fmt::Write, sync::Arc};
use tachikoma_core::{
    BlackboardStore, Block, Job, LongTermStore, Query, Save, Scope, Search, Tier, words,
};
use tokio::{sync::mpsc, task::JoinHandle};
use uuid::Uuid;

pub enum MemoryError {
    InvalidRoute(&'static str),
    Saturated,
    Store(anyhow::Error),
}

pub struct Memory {
    board: Arc<dyn BlackboardStore>,
    store: Arc<dyn LongTermStore>,
    queue: mpsc::Sender<(Uuid, Save)>,
}

impl Memory {
    /// The worker drains accepted jobs when the last server handle is dropped.
    pub fn start(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
    ) -> (Self, JoinHandle<()>) {
        let (queue, mut jobs) = mpsc::channel::<(Uuid, Save)>(16);
        let writer = store.clone();
        let worker = tokio::spawn(async move {
            while let Some((id, request)) = jobs.recv().await {
                if let Err(error) = writer.ingest(id, request).await {
                    eprintln!("Ingestion {id} failed: {error:#}");
                }
            }
        });
        (
            Self {
                board,
                store,
                queue,
            },
            worker,
        )
    }

    /// Reserve capacity before creating a durable job to avoid orphaning rejected requests.
    pub async fn save(&self, request: Save) -> Result<Job, MemoryError> {
        let permit = self
            .queue
            .try_reserve()
            .map_err(|_| MemoryError::Saturated)?;
        let job = self
            .store
            .enqueue(&request)
            .await
            .map_err(MemoryError::Store)?;
        permit.send((job.job_id, request));
        Ok(job)
    }

    pub async fn status(&self, id: Uuid) -> Result<Job, MemoryError> {
        self.store.status(id).await.map_err(MemoryError::Store)
    }

    /// Validate routing before searching either tier, then put the best hit last.
    pub async fn query(&self, query: Query) -> Result<Vec<Block>, MemoryError> {
        use MemoryError::InvalidRoute;
        if query.rerank || query.query_modality != "text" {
            return Err(InvalidRoute("Use text with rerank=false"));
        }
        let mut terms;
        let mut blocks = Vec::new();
        let search = match query.mode.as_str() {
            "metadata_exact" => {
                if !matches!(query.scope, Scope::LongTerm) || query.filters.metadata.is_empty() {
                    return Err(InvalidRoute(
                        "metadata_exact requires long_term scope and metadata filters",
                    ));
                }
                Search::Metadata
            }
            "lexical_bm25" => {
                terms = words(query.query.as_deref().unwrap_or_default());
                if terms.is_empty() {
                    return Err(InvalidRoute("Provide a text query with at least one word"));
                }
                terms.sort_unstable();
                terms.dedup();
                if !matches!(query.scope, Scope::LongTerm) {
                    let session = query
                        .session_id
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .ok_or(InvalidRoute("Live notes require session_id"))?;
                    if !query.filters.metadata.is_empty() {
                        return Err(InvalidRoute("Metadata filters require long_term scope"));
                    }
                    blocks = self.board.search(&query.namespace, session, &terms);
                }
                Search::Bm25(&terms)
            }
            _ => return Err(InvalidRoute("Use lexical_bm25 or metadata_exact")),
        };
        if !matches!(query.scope, Scope::ShortTerm) {
            blocks.extend(
                self.store
                    .search(&query.namespace, &query.filters, search, query.top_k)
                    .await
                    .map_err(MemoryError::Store)?,
            );
        }
        blocks.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.source.cmp(&b.source))
        });
        blocks.truncate(query.top_k);
        blocks.reverse();
        Ok(blocks)
    }
}

fn escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Preserve the response order and keep user text inside its source delimiters.
pub fn format_context(blocks: &[Block]) -> String {
    let mut context = String::new();
    for block in blocks {
        let tier = match block.tier {
            Tier::ShortTerm => "short_term",
            Tier::LongTerm => "long_term",
        };
        writeln!(
            context,
            r#"<memory_block tier="{tier}" doc_id="{}" score="{}" source="{}">{}</memory_block>"#,
            block.doc_id,
            block.score,
            escape(&block.source),
            escape(&block.content)
        )
        .unwrap();
    }
    context
}
