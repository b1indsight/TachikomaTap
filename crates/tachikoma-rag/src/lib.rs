//! Bounded multimodal ingestion and agent-directed retrieval.

mod chunk;
pub use chunk::Chunking;
mod direct;
mod inference;
mod ingest;
mod jobs;
use inference::Inference;
use tachikoma_core::media::{MAX_ATTACHMENTS, MediaError};
use tachikoma_core::models::BlockingCalls;
mod consolidation;
pub use consolidation::{ConsolidationWorker, FlushReceipt};
mod media;
mod retrieve;
mod validation;
#[cfg(feature = "retrieval-eval")]
pub use retrieve::HybridTrial;
pub use retrieve::{EvidenceStatus, Response};
use std::{collections::HashSet, fmt::Write, sync::Arc};
use tachikoma_core::{
    BlackboardStore, Block, Deleted, Filters, Job, LongTermStore, MemoryDelete, Query,
    QueryRequest, Save, Scope, Search, TextModels, words,
};
use tokio::task::JoinHandle;
use uuid::Uuid;

pub enum MemoryError {
    Media(MediaError),
    InvalidInput(&'static str),
    InvalidRoute(&'static str),
    Saturated,
    Inference(anyhow::Error),
    Store(anyhow::Error),
}

impl MemoryError {
    fn admission<T>(error: tokio::sync::mpsc::error::TrySendError<T>) -> Self {
        use tokio::sync::mpsc::error::TrySendError;
        match error {
            TrySendError::Full(_) => Self::Saturated,
            TrySendError::Closed(_) => Self::Store(anyhow::anyhow!("Ingestion worker closed")),
        }
    }
}

pub struct Memory {
    /// Offline experiments only. The service always uses the original policy.
    #[cfg(feature = "retrieval-eval")]
    pub hybrid_trial: HybridTrial,
    board: Arc<dyn BlackboardStore>,
    store: Arc<dyn LongTermStore>,
    models: Option<Inference>,
    queue: direct::Queue,
    chunking: Chunking,
    blocking: BlockingCalls,
}

impl Memory {
    /// Stop submissions and join the writer before awaiting `drained()`.
    /// Covers document preparation, publication and inference dispatched via
    /// this instance. Native adapters must implement `ModelRuntime::tracked`
    /// if work can survive cancellation of its future.
    pub fn blocking_calls(&self) -> Option<BlockingCalls> {
        self.models.as_ref().map(|_| self.blocking.clone())
    }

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
        let blocking = BlockingCalls::default();
        let models = models.map(|model| Inference::text(model, blocking.clone()));
        Self::start_writer(board, store, models, chunking, blocking)
    }

    /// Share the scheduler used by consolidation with interactive and direct calls.
    pub fn with_runtime(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Arc<dyn tachikoma_core::models::ModelRuntime>,
        media: Arc<dyn tachikoma_core::media::ModelMedia>,
        chunking: Chunking,
    ) -> (Self, JoinHandle<()>) {
        let blocking = BlockingCalls::default();
        let models = models.tracked(blocking.clone()).unwrap_or(models);
        Self::start_writer(
            board,
            store,
            Some(Inference::Runtime(models, Some(media))),
            chunking,
            blocking,
        )
    }

    fn start_writer(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Option<Inference>,
        chunking: Chunking,
        blocking: BlockingCalls,
    ) -> (Self, JoinHandle<()>) {
        let (queue, worker) = direct::Queue::start(store.clone(), models.clone(), chunking);
        (
            Self {
                #[cfg(feature = "retrieval-eval")]
                hybrid_trial: HybridTrial::default(),
                board,
                store,
                queue,
                blocking,
                chunking,
                models,
            },
            worker,
        )
    }

    /// Hold one writer slot from admission through durable reservation.
    pub async fn save(&self, request: Save) -> Result<Job, MemoryError> {
        validation::document(&request)?;
        let admission = self.queue.admit()?;
        let (admission, request, media) = if request.attachments.is_empty() {
            (admission, request, None)
        } else {
            let Some(Inference::Runtime(_, Some(media))) = self.models.as_ref() else {
                return Err(MemoryError::InvalidInput(
                    "Attachments require a full local runtime",
                ));
            };
            // Layout charges the title per attachment before the adapter runs.
            MediaError::check("attachments", request.attachments.len(), MAX_ATTACHMENTS)
                .map_err(MemoryError::Media)?;
            let config = self.chunking;
            let (admission, request) = admission
                .blocking(&self.blocking, move || {
                    ingest::preflight(&request, config).map_err(|error| {
                        // Expose only literal layout diagnostics, never input or adapter data.
                        MemoryError::InvalidInput(
                            error
                                .downcast_ref::<&'static str>()
                                .copied()
                                .unwrap_or("Invalid document layout"),
                        )
                    })?;
                    Ok(request)
                })
                .await?;
            (admission, request, Some(media.clone()))
        };

        // The database clock can differ from this process's. Preserve the
        // text-only default-start contract, which checks at commit.
        if let Some(end) = request.valid_until
            && (media.is_some() || request.valid_from.is_some())
            && !self
                .store
                .valid_interval(request.valid_from, end)
                .await
                .map_err(MemoryError::Store)?
        {
            return Err(MemoryError::InvalidInput("Invalid validity interval"));
        }

        // Keep scarce media workers available to accepted jobs while layout
        // and the database clock check run. Only the writer slot spans both.
        let mut document = ingest::Document {
            request,
            originals: vec![],
        };
        let (admission, document) = match media {
            Some(media) => {
                admission
                    .blocking(&self.blocking, move || {
                        let inputs = std::mem::take(&mut document.request.attachments);
                        document.originals = media
                            .validate_documents(&document.request.namespace, inputs)
                            .and_then(|batch| batch.publish_documents())
                            .map_err(MemoryError::Media)?;
                        Ok(document)
                    })
                    .await?
            }
            None => (admission, document),
        };
        admission.submit(document).await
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
        let request = QueryRequest {
            query,
            min_rerank_score: None,
        };
        Ok(self.query_with_evidence(request).await?.0)
    }

    /// Optionally require a minimum score on reranked long-term hybrid text.
    /// Only accepted evidence enters context. None keeps ordinary search
    /// and its degraded fallbacks, without an evidence decision.
    pub async fn query_with_evidence(
        &self,
        request: QueryRequest,
    ) -> Result<(Response, Option<EvidenceStatus>), MemoryError> {
        use MemoryError::{InvalidRoute, Store};
        let QueryRequest {
            mut query,
            min_rerank_score,
        } = request;
        validation::query(&query)?;
        if let Some(minimum) = min_rerank_score {
            if !minimum.is_finite() {
                return Err(MemoryError::InvalidInput("min_rerank_score must be finite"));
            }
            if query.query_modality != "text"
                || !matches!(query.scope, Scope::LongTerm)
                || query.mode != "hybrid"
                || !query.rerank
            {
                return Err(InvalidRoute(
                    "min_rerank_score requires long_term hybrid text with reranking",
                ));
            }
        }
        let parts = if query.query_modality == "text" {
            if !query.query_attachments.is_empty() || query.enable_query_captioning {
                return Err(InvalidRoute(
                    "Text queries cannot use media inputs or captioning",
                ));
            }
            vec![]
        } else {
            if matches!(query.scope, Scope::Both)
                && query
                    .session_id
                    .as_ref()
                    .is_none_or(|s| s.trim().is_empty())
            {
                return Err(InvalidRoute("Live notes require session_id"));
            }
            media::prepare(self.models.as_ref(), &mut query).await?
        };
        let pure = !parts.is_empty() && query.query.is_none();
        if pure {
            // There is no lexical evidence in either tier, even in hybrid mode.
            query.mode = "vector".into();
            query.rerank = false;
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
            // A stopword-only query can still supply text to the vector model.
            let text = query.query.as_deref().unwrap_or_default();
            if (!pure && !text.chars().any(char::is_alphanumeric))
                || !matches!(query.mode.as_str(), "lexical_bm25" | "vector" | "hybrid")
            {
                return Err(InvalidRoute("Provide text and a supported retrieval mode"));
            }
            let mut terms = words(text);
            terms.sort_unstable();
            terms.dedup();
            let session = || {
                query
                    .session_id
                    .as_deref()
                    .filter(|s| !s.trim().is_empty())
                    .ok_or(InvalidRoute("Live notes require session_id"))
            };
            let durable = retrieve::ranked(
                self.store.as_ref(),
                self.models.clone(),
                &query,
                &terms,
                parts,
                #[cfg(feature = "retrieval-eval")]
                self.hybrid_trial,
            );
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
                Scope::Both if pure => response = durable.await?,
                Scope::Both => {
                    let id = session()?;
                    let live = async { Ok(self.board.search(&query.namespace, id, &terms)) };
                    let (ranked, live) = tokio::try_join!(biased; durable, live)?;
                    response = ranked;
                    notes = Some(live);
                }
            }
        }
        if pure {
            response.rerank_skipped_reason = Some("non_text_query_without_text_surrogate");
            if query.enable_query_captioning {
                response
                    .degradation_reasons
                    .push("query_caption_unavailable");
            }
        }
        let evidence = min_rerank_score.map(|minimum| response.filter_evidence(minimum));
        response.select(&query, notes);
        response.formatted_context =
            format_context(self.store.as_ref(), &query.namespace, &response.blocks)
                .await
                .map_err(Store)?;
        Ok((response, evidence))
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
        let media_attributes = block
            .provenance
            .as_ref()
            .and_then(|p| {
                Some(format!(
                    r#" modality="{}" asset_id="{}""#,
                    p.modality, p.asset_id?
                ))
            })
            .unwrap_or_default();
        writeln!(
            context,
            r#"<memory_block tier="{tier}" doc_id="{}" passage_id="{}" score="{}"{parent_attributes}{media_attributes} source="{}">{}</memory_block>"#,
            block.doc_id, escape(&block.passage_id),
            block.score,
            escape(&block.source),
            escape(body)
        )
        .unwrap();
    }
    Ok(context)
}
