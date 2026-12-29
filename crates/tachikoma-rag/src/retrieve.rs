use super::MemoryError;
use anyhow::{Result, ensure};
use serde::Serialize;
use std::{collections::BTreeMap, sync::Arc};
use tachikoma_core::{Block, LongTermStore, Query, Search, TextModels, Tier};

const POOL: usize = 50;

#[derive(Default, Serialize)]
pub struct Trace {
    lexical_rank: Option<usize>,
    lexical_score: Option<f64>,
    vector_rank: Option<usize>,
    vector_score: Option<f64>,
    fusion_score: Option<f64>,
    rerank_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier_score: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tier_rank: Option<usize>,
}

#[derive(Default)]
pub struct Response {
    pub blocks: Vec<Block>,
    /// Parent context is assembled only after ranking the individual child blocks.
    pub formatted_context: String,
    pub trace: BTreeMap<String, Trace>,
    /// First failure is the primary reason exposed to legacy MCP clients.
    pub degradation_reasons: Vec<&'static str>,
}

// Match the BM25 cutoff in bm25.sql even when a larger model pool is
// available. A passage ID's decimal suffix does not sort numerically.
fn lexical_tie_key(hit: &Block) -> (&str, usize) {
    match hit.tier {
        Tier::LongTerm => (&hit.source, hit.position),
        Tier::ShortTerm => (&hit.passage_id, 0),
    }
}

fn best_first(blocks: &mut [Block]) {
    blocks.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.passage_id.cmp(&b.passage_id))
    });
}

impl Response {
    /// Apply one global cutoff before parent expansion. Plain BM25 pools
    /// raw scores. Model queries keep notes separate until rank merging.
    pub(super) fn select(&mut self, query: &Query, notes: Option<Vec<Block>>) {
        let limit = query.top_k;
        let model_notes = if query.lexical_only() {
            self.blocks.extend(notes.into_iter().flatten());
            self.blocks.sort_by(|a, b| {
                b.score
                    .total_cmp(&a.score)
                    .then_with(|| lexical_tie_key(a).cmp(&lexical_tie_key(b)))
            });
            None
        } else {
            best_first(&mut self.blocks);
            notes
        };
        if let Some(mut notes) = model_notes {
            best_first(&mut notes);
            let mut durable = std::mem::take(&mut self.blocks).into_iter();
            let mut live = notes.into_iter();
            'rounds: for rank in 1..=durable.len().max(live.len()) {
                for mut hit in [durable.next(), live.next()].into_iter().flatten() {
                    if self.blocks.len() == limit {
                        break 'rounds;
                    }
                    let trace = self.trace.entry(hit.passage_id.clone()).or_default();
                    trace.tier_score = Some(hit.score);
                    trace.tier_rank = Some(rank);
                    hit.score = 1.0 / (61 + self.blocks.len()) as f64;
                    self.blocks.push(hit);
                }
            }
        } else {
            self.blocks.truncate(limit);
        }
        self.blocks.reverse();
    }
}

/// Preserve evidence from both routes even when the final cutoff excludes a candidate.
fn fuse(lexical: Vec<Block>, dense: Vec<Block>, hybrid: bool) -> Result<Response> {
    // A replacement can reuse passage IDs, or change the set of positions.
    // Check every document before deduplication and either cutoff.
    let mut revisions = BTreeMap::new();
    let mut result = Response::default();
    let mut unique = BTreeMap::new();
    for (is_dense, hits) in [(false, lexical), (true, dense)] {
        for (i, hit) in hits.into_iter().enumerate() {
            if let Some(previous) = revisions.insert(hit.doc_id, hit.parent_revision) {
                ensure!(
                    previous == hit.parent_revision,
                    "Document replaced during query"
                );
            }
            let trace = result.trace.entry(hit.passage_id.clone()).or_default();
            let rank = i + 1;
            if is_dense {
                trace.vector_rank = Some(rank);
                trace.vector_score = Some(hit.score);
            } else {
                trace.lexical_rank = Some(rank);
                trace.lexical_score = Some(hit.score);
            }
            let block = unique.entry(hit.passage_id.clone()).or_insert(hit);
            if hybrid {
                let score = trace.fusion_score.get_or_insert(0.0);
                *score += 1.0 / (60 + rank) as f64;
                block.score = *score;
            }
        }
    }
    result.blocks = unique.into_values().collect();
    best_first(&mut result.blocks);
    result.blocks.truncate(POOL);
    Ok(result)
}

/// Keep encoder, worker and output validation errors on the inference path.
async fn embed(models: Arc<dyn TextModels>, text: String) -> Result<Vec<f32>> {
    let vector = tokio::task::spawn_blocking(move || models.query(&text)).await??;
    super::ingest::validate(&vector)?;
    Ok(vector)
}

/// Retrieve the entire durable candidate pool before listwise ranking.
pub(super) async fn ranked(
    store: &dyn LongTermStore,
    models: Option<Arc<dyn TextModels>>,
    query: &Query,
    terms: &[String],
) -> Result<Response, MemoryError> {
    use MemoryError::{Inference, InvalidRoute, Store};
    if query.lexical_only() && (models.is_none() || query.top_k > POOL) {
        let blocks = store
            .search(
                &query.namespace,
                &query.filters,
                Search::Bm25(terms),
                query.top_k,
            )
            .await
            .map_err(Store)?;
        return Ok(Response {
            blocks,
            ..Response::default()
        });
    }
    if query.top_k > POOL {
        return Err(InvalidRoute("Use top_k <= 50 for model retrieval"));
    }
    let models = models.ok_or(InvalidRoute("Start with local models enabled"))?;
    let text = query.query.clone().unwrap_or_default();
    let lexical = if query.mode != "vector" {
        store
            .search(&query.namespace, &query.filters, Search::Bm25(terms), POOL)
            .await
            .map_err(Store)?
    } else {
        vec![]
    };
    let mut result = if query.mode == "lexical_bm25" {
        fuse(lexical, vec![], false).map_err(Store)?
    } else {
        match embed(models.clone(), text.clone()).await {
            Ok(vector) => {
                let dense = store
                    .search(
                        &query.namespace,
                        &query.filters,
                        Search::Vector(&vector, models.model_id()),
                        POOL,
                    )
                    .await
                    .map_err(Store)?;
                fuse(lexical, dense, query.mode == "hybrid").map_err(Store)?
            }
            Err(error) if query.mode == "hybrid" => {
                eprintln!("Query embedding unavailable: {error:#}");
                let mut result = fuse(lexical, vec![], false).map_err(Store)?;
                result.degradation_reasons.push("embedding_unavailable");
                result
            }
            Err(error) => return Err(Inference(error)),
        }
    };
    if query.rerank && !result.blocks.is_empty() {
        rerank(&mut result, models, text).await;
    }
    Ok(result)
}

/// Only replace the previous scores if the entire listwise pass is valid.
async fn rerank(result: &mut Response, models: Arc<dyn TextModels>, text: String) {
    let candidates: Vec<_> = result
        .blocks
        .iter()
        .map(|hit| hit.content.clone())
        .collect();
    let scores = tokio::task::spawn_blocking(move || {
        models.rerank(&text, candidates.iter().map(String::as_str).collect())
    })
    .await;
    match scores {
        Ok(Ok(scores))
            if scores.len() == result.blocks.len() && scores.iter().all(|v| v.is_finite()) =>
        {
            for (hit, score) in result.blocks.iter_mut().zip(scores) {
                hit.score = score;
                result.trace.get_mut(&hit.passage_id).unwrap().rerank_score = Some(score);
            }
        }
        failure => {
            eprintln!("Reranker unavailable or invalid scores: {failure:?}");
            result.degradation_reasons.push("reranker_unavailable");
        }
    }
}
