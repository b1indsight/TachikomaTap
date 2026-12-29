//! Bounded text ingestion and agent-directed retrieval.

mod ingest;
mod retrieve;
pub use retrieve::Response;
use std::{collections::HashSet, fmt::Write, sync::Arc};
use tachikoma_core::{
    BlackboardStore, Block, Job, LongTermStore, Query, Save, Scope, Search, TextModels, Tier, words,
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
    models: Option<Arc<dyn TextModels>>,
    queue: mpsc::Sender<(Uuid, Save)>,
}

impl Memory {
    /// The worker drains accepted jobs when the last server handle is dropped.
    pub fn start(
        board: Arc<dyn BlackboardStore>,
        store: Arc<dyn LongTermStore>,
        models: Option<Arc<dyn TextModels>>,
    ) -> (Self, JoinHandle<()>) {
        let (queue, mut jobs) = mpsc::channel::<(Uuid, Save)>(16);
        let writer = store.clone();
        let encoder = models.clone();
        let worker = tokio::spawn(async move {
            while let Some((id, request)) = jobs.recv().await {
                if let Err(error) =
                    ingest::ingest(writer.as_ref(), encoder.clone(), id, request).await
                {
                    if let Err(write_error) = writer.fail(id, &format!("{error:#}")).await {
                        eprintln!("Cannot mark {id} failed: {write_error:#}");
                    }
                    eprintln!("Ingestion {id} failed: {error:#}");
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
    pub async fn query(&self, query: Query) -> Result<Response, MemoryError> {
        use MemoryError::{InvalidRoute, Store};
        if query.query_modality != "text" || query.top_k == 0 {
            return Err(InvalidRoute("Expected text and positive top_k"));
        }
        let long = matches!(query.scope, Scope::LongTerm);
        let mut response = Response::default();
        if query.mode == "metadata_exact" {
            if !long || query.rerank || query.filters.metadata.is_empty() {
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
            if query.mode != "lexical_bm25"
                || query.rerank
                || (self.models.is_some() && long && query.top_k <= 50)
            {
                if !long || query.top_k > 50 {
                    return Err(InvalidRoute(
                        "Use long_term and top_k <= 50 for model retrieval",
                    ));
                }
                let models = self
                    .models
                    .clone()
                    .ok_or(InvalidRoute("Start with local models enabled"))?;
                response = retrieve::ranked(self.store.as_ref(), models, &query, &terms)
                    .await
                    .map_err(Store)?;
            } else {
                if !long {
                    let session = query
                        .session_id
                        .as_deref()
                        .filter(|s| !s.trim().is_empty())
                        .ok_or(InvalidRoute("Live notes require session_id"))?;
                    if !query.filters.metadata.is_empty() {
                        return Err(InvalidRoute("Metadata filters require long_term scope"));
                    }
                    response.blocks = self.board.search(&query.namespace, session, &terms);
                }
                if !matches!(query.scope, Scope::ShortTerm) {
                    response.blocks.extend(
                        self.store
                            .search(
                                &query.namespace,
                                &query.filters,
                                Search::Bm25(&terms),
                                query.top_k,
                            )
                            .await
                            .map_err(Store)?,
                    );
                }
            }
        }
        let blocks = &mut response.blocks;
        blocks.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.passage_id.cmp(&b.passage_id))
        });
        blocks.truncate(query.top_k);
        blocks.reverse();
        response.formatted_context = format_context(self.store.as_ref(), &query.namespace, blocks)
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
    // A replacement between the two search routes must invalidate the old
    // revision even when the newer hit for the same document scored higher.
    let mut seen = HashSet::new();
    let selected: Vec<_> = blocks
        .iter()
        .rev()
        .filter(|b| {
            b.parent_revision
                .is_none_or(|revision| seen.insert(revision))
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
        let (tier, heading, body) = match block.tier {
            Tier::ShortTerm => ("short_term", String::new(), &block.content),
            Tier::LongTerm => {
                let parent = block
                    .parent_revision
                    .and_then(|id| parents.get(&id))
                    .ok_or_else(|| anyhow::anyhow!("Parent replaced during query"))?;
                (
                    "long_term",
                    format!(r#" heading="{}""#, escape(&parent.title)),
                    &parent.content,
                )
            }
        };
        writeln!(
            context,
            r#"<memory_block tier="{tier}" doc_id="{}" passage_id="{}" score="{}"{heading} source="{}">{}</memory_block>"#,
            block.doc_id, escape(&block.passage_id),
            block.score,
            escape(&block.source),
            escape(body)
        )
        .unwrap();
    }
    Ok(context)
}
