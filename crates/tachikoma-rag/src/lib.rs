//! Bounded text ingestion and agent-directed retrieval.

mod chunk;
pub use chunk::Chunking;
mod inference;
mod ingest;
mod jobs;
use inference::Inference;
mod consolidation;
pub use consolidation::{ConsolidationWorker, FlushReceipt};
mod retrieve;
use futures_util::FutureExt;
pub use retrieve::Response;
use std::{collections::HashSet, fmt::Write, panic::AssertUnwindSafe, sync::Arc};
use tachikoma_core::{
    BlackboardStore, Block, Deleted, Filters, Job, LongTermStore, MemoryDelete, Query, Save, Scope,
    Search, TextModels, words,
};
use tokio::{sync::mpsc, task::JoinHandle};
use uuid::Uuid;

pub enum MemoryError {
    InvalidInput(&'static str),
    InvalidRoute(&'static str),
    Saturated,
    Inference(anyhow::Error),
    Store(anyhow::Error),
}

pub struct Memory {
    board: Arc<dyn BlackboardStore>,
    store: Arc<dyn LongTermStore>,
    models: Option<Inference>,
    queue: mpsc::Sender<(Uuid, Save)>,
}

impl Memory {
    /// The worker drains accepted jobs when the last server handle is dropped.
    pub fn start(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Option<Arc<dyn TextModels>>,
    ) -> (Self, JoinHandle<()>) {
        Self::with_chunking(board, store, models, Chunking::default())
    }

    /// Apply the same validated implicit chunk settings to all queued writes.
    pub fn with_chunking(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Option<Arc<dyn TextModels>>,
        chunking: Chunking,
    ) -> (Self, JoinHandle<()>) {
        Self::start_writer(board, store, models.map(Inference::Text), chunking)
    }

    /// Share the scheduler used by consolidation with interactive and direct calls.
    pub fn with_runtime(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Arc<dyn tachikoma_core::models::ModelRuntime>,
        chunking: Chunking,
    ) -> (Self, JoinHandle<()>) {
        Self::start_writer(board, store, Some(Inference::Runtime(models)), chunking)
    }

    fn start_writer(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Option<Inference>,
        chunking: Chunking,
    ) -> (Self, JoinHandle<()>) {
        let (queue, mut jobs) = mpsc::channel::<(Uuid, Save)>(16);
        let writer = store.clone();
        let encoder = models.clone();
        let worker = tokio::spawn(async move {
            while let Some((id, request)) = jobs.recv().await {
                let result = AssertUnwindSafe(async {
                    writer.begin(id).await?;
                    ingest::ingest(
                        writer.as_ref(),
                        encoder.as_ref(),
                        id,
                        request,
                        chunking,
                        tachikoma_core::models::DocumentSource::DirectSave,
                    )
                    .await
                })
                .catch_unwind()
                .await
                .unwrap_or_else(|_| Err(anyhow::anyhow!("Direct ingestion panicked")));
                if let Err(error) = result {
                    jobs::settle(writer.as_ref(), id, &error).await;
                }
            }
        });
        (
            Self {
                board,
                store,
                queue,
                models,
            },
            worker,
        )
    }

    /// Reserve capacity before creating a durable job to avoid orphaning rejected requests.
    pub async fn save(&self, request: Save) -> Result<Job, MemoryError> {
        if request.tags.iter().any(|tag| tag.trim().is_empty())
            || request
                .valid_from
                .zip(request.valid_until)
                .is_some_and(|(from, until)| from >= until)
        {
            return Err(MemoryError::InvalidInput(
                "Invalid tags or validity interval",
            ));
        }
        let permit = self
            .queue
            .clone()
            .try_reserve_owned()
            .map_err(|_| MemoryError::Saturated)?;
        // Finish the durable reservation and handoff together even when the
        // requesting HTTP client disconnects while PostgreSQL is responding.
        let store = self.store.clone();
        tokio::spawn(async move {
            let job = store.enqueue(&request).await.map_err(MemoryError::Store)?;
            permit.send((job.job_id, request));
            Ok(job)
        })
        .await
        .map_err(|e| MemoryError::Store(e.into()))?
    }

    /// Fail closed on missing, ambiguous or empty deletion selectors.
    pub async fn delete(&self, request: MemoryDelete) -> Result<Deleted, MemoryError> {
        if request.namespace.trim().is_empty()
            || request.document_id.is_some() == request.source_id.is_some()
            || request
                .source_id
                .as_ref()
                .is_some_and(|s| s.trim().is_empty())
        {
            return Err(MemoryError::InvalidInput(
                "Provide namespace and exactly one document_id or source_id",
            ));
        }
        self.store.delete(request).await.map_err(MemoryError::Store)
    }

    pub async fn status(&self, id: Uuid) -> Result<Job, MemoryError> {
        self.store.status(id).await.map_err(MemoryError::Store)
    }

    /// Validate routing before searching either tier, then put the best hit last.
    pub async fn query(&self, query: Query) -> Result<Response, MemoryError> {
        use MemoryError::{InvalidRoute, Store};
        if query.query_modality != "text" || query.top_k == 0 {
            return Err(InvalidRoute("Expected text and positive top_k"));
        }
        let long = matches!(query.scope, Scope::LongTerm);
        let mut response = Response::default();
        let mut notes = None;
        if query.mode == "metadata_exact" {
            if !long || query.rerank || query.filters == Filters::default() {
                return Err(InvalidRoute(
                    "Use long_term metadata filters without reranking",
                ));
            }
            response.blocks = self
                .store
                .search(
                    &query.namespace,
                    &query.filters,
                    Search::Metadata,
                    query.top_k,
                )
                .await
                .map_err(Store)?;
        } else {
            let mut terms = words(query.query.as_deref().unwrap_or_default());
            if terms.is_empty()
                || !matches!(query.mode.as_str(), "lexical_bm25" | "vector" | "hybrid")
            {
                return Err(InvalidRoute("Provide text and a supported retrieval mode"));
            }
            terms.sort_unstable();
            terms.dedup();
            let session = || {
                query
                    .session_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or(InvalidRoute("Live notes require session_id"))
            };
            let durable =
                retrieve::ranked(self.store.as_ref(), self.models.clone(), &query, &terms);
            match query.scope {
                Scope::ShortTerm => {
                    if !query.lexical_only() || query.filters != Filters::default() {
                        return Err(InvalidRoute(
                            "Live-only queries require lexical_bm25 without reranking or metadata filters",
                        ));
                    }
                    response.blocks = self.board.search(&query.namespace, session()?, &terms);
                }
                Scope::LongTerm => response = durable.await?,
                Scope::Both => {
                    let id = session()?;
                    let live = async { Ok(self.board.search(&query.namespace, id, &terms)) };
                    let (ranked, live) = tokio::try_join!(biased; durable, live)?;
                    response = ranked;
                    notes = Some(live);
                }
            }
        }
        response.select(&query, notes);
        response.formatted_context =
            format_context(self.store.as_ref(), &query.namespace, &response.blocks)
                .await
                .map_err(Store)?;
        Ok(response)
    }
}

fn escape(value: &str) -> String {
    value
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

/// Select each parent's best citation without collapsing the scored child list.
async fn format_context(
    store: &dyn LongTermStore,
    namespace: &str,
    blocks: &[Block],
) -> anyhow::Result<String> {
    let mut seen = HashSet::new();
    let selected: Vec<_> = blocks
        .iter()
        .rev()
        .filter(|b| {
            b.parent_id
                .zip(b.parent_revision)
                .is_none_or(|key| seen.insert(key))
        })
        .collect();
    let parents = if seen.is_empty() {
        Default::default()
    } else {
        let revisions: Vec<_> = seen.into_iter().collect();
        store.parents(namespace, &revisions).await?
    };
    let mut context = String::new();
    for block in selected.into_iter().rev() {
        let (tier, parent_attributes, body) = match block.parent_id {
            None => ("short_term", String::new(), &block.content),
            Some(parent_id) => {
                let parent = parents
                    .get(&parent_id)
                    .ok_or_else(|| anyhow::anyhow!("Parent replaced during query"))?;
                (
                    "long_term",
                    format!(
                        r#" parent_id="{parent_id}" heading="{}""#,
                        escape(&parent.title)
                    ),
                    &parent.content,
                )
            }
        };
        writeln!(
            context,
            r#"<memory_block tier="{tier}" doc_id="{}" passage_id="{}" score="{}"{parent_attributes} source="{}">{}</memory_block>"#,
            block.doc_id, escape(&block.passage_id),
            block.score,
            escape(&block.source),
            escape(body)
        )
        .unwrap();
    }
    Ok(context)
}
