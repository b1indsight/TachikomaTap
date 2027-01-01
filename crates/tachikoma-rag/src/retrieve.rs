use super::{Inference, MemoryError};
use anyhow::{Result, ensure};
use serde::Serialize;
use std::collections::BTreeMap;
use tachikoma_core::{Block, LongTermStore, Query, Search, Tier, models::ModalityPart};

pub(super) const POOL: usize = 50;

/// Change one variable at a time without changing the fusion or listwise budget.
#[cfg(feature = "retrieval-eval")]
#[derive(Clone, Copy, Default, PartialEq, serde::Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum HybridTrial {
    #[default]
    Control,
    Depth100,
    Depth200,
    Heading,
}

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

/// Retrieval support for an explicit minimum rerank score.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    Accepted,
    Insufficient,
    Unavailable,
}

#[derive(Default)]
pub struct Response {
    pub blocks: Vec<Block>,
    pub rerank_skipped_reason: Option<&'static str>,
    /// Parent context is assembled only after ranking the individual child blocks.
    pub formatted_context: String,
    pub trace: BTreeMap<String, Trace>,
    /// First failure is the primary reason exposed to legacy MCP clients.
    pub degradation_reasons: Vec<&'static str>,
}

// Match the BM25 cutoff in bm25.sql even when a larger model pool is
// available. A passage ID's decimal suffix does not sort numerically.
fn tie_key(hit: &Block) -> (&str, usize) {
    match hit.tier {
        Tier::LongTerm => (&hit.source, hit.position),
        Tier::ShortTerm => (&hit.passage_id, 0),
    }
}

fn best_first(blocks: &mut [Block]) {
    blocks.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| tie_key(a).cmp(&tie_key(b)))
    });
}

impl Response {
    /// Keep the trace for diagnostics, but never score a fallback ranking
    /// against a minimum defined on the reranker's scale.
    pub(super) fn filter_evidence(&mut self, minimum: f64) -> EvidenceStatus {
        if !self.degradation_reasons.is_empty() {
            self.blocks.clear();
            return EvidenceStatus::Unavailable;
        }
        self.blocks.retain(|hit| hit.score >= minimum);
        if self.blocks.is_empty() {
            EvidenceStatus::Insufficient
        } else {
            EvidenceStatus::Accepted
        }
    }

    /// Apply one global cutoff before parent expansion. Plain BM25 pools
    /// raw scores. Model queries keep notes separate until rank merging.
    pub(super) fn select(&mut self, query: &Query, notes: Option<Vec<Block>>) {
        let limit = query.top_k;
        let model_notes = if query.lexical_only() {
            self.blocks.extend(notes.into_iter().flatten());
            None
        } else {
            notes
        };
        best_first(&mut self.blocks);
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
async fn embed(models: Inference, text: String, parts: Vec<ModalityPart>) -> Result<Vec<f32>> {
    let vector = models.query(text, parts).await?;
    super::inference::validate(&vector)?;
    Ok(vector)
}

/// Retrieve the entire durable candidate pool before listwise ranking.
pub(super) async fn ranked(
    store: &dyn LongTermStore,
    models: Option<Inference>,
    query: &Query,
    terms: &[String],
    parts: Vec<ModalityPart>,
    #[cfg(feature = "retrieval-eval")] trial: HybridTrial,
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
    let depth = POOL;
    #[cfg(feature = "retrieval-eval")]
    let (depth, heading) = match (query.mode.as_str(), query.query_modality.as_str(), trial) {
        ("hybrid", "text", HybridTrial::Depth100) => (100, false),
        ("hybrid", "text", HybridTrial::Depth200) => (200, false),
        ("hybrid", "text", HybridTrial::Heading) => (depth, true),
        _ => (depth, false),
    };
    let lexical = async {
        if query.mode == "vector" {
            return Ok(vec![]);
        }
        store
            .search(&query.namespace, &query.filters, Search::Bm25(terms), depth)
            .await
            .map_err(Store)
    };
    // Only overlap independent work. The store releases its connection
    // after BM25, and vector SQL starts after both futures finish.
    let (native, lexical) = if parts.is_empty() {
        (None, lexical.await?)
    } else {
        // A store error cancels the encoder. An encoder error still allows
        // hybrid fallback, so preserve its result until BM25 completes.
        let encode = async { Ok(Some(embed(models.clone(), String::new(), parts).await)) };
        tokio::try_join!(biased; encode, lexical)?
    };
    let mut result = if query.mode == "lexical_bm25" {
        fuse(lexical, vec![], false).map_err(Store)?
    } else {
        let embedding = match native {
            Some(result) => result,
            None => embed(models.clone(), text.clone(), vec![]).await,
        };
        match embedding {
            Ok(vector) => {
                let dense = store
                    .search(
                        &query.namespace,
                        &query.filters,
                        Search::Vector(&vector, models.model_id()),
                        depth,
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
        rerank(
            &mut result,
            models,
            text,
            #[cfg(feature = "retrieval-eval")]
            heading,
        )
        .await;
    }
    Ok(result)
}

/// Only replace the previous scores if the entire listwise pass is valid.
async fn rerank(
    result: &mut Response,
    models: Inference,
    text: String,
    #[cfg(feature = "retrieval-eval")] heading: bool,
) {
    let candidates: Vec<_> = result
        .blocks
        .iter()
        .map(|hit| hit.content.as_str())
        .collect();
    // Keep the complete child first. Only the model sees the bounded path.
    #[cfg(feature = "retrieval-eval")]
    let contextual;
    #[cfg(feature = "retrieval-eval")]
    let candidates = if heading {
        contextual = result
            .blocks
            .iter()
            .map(|hit| match hit.heading_path.as_deref() {
                Some(path) if !path.trim().is_empty() => format!("{}\n{path:.160}", hit.content),
                _ => hit.content.clone(),
            })
            .collect::<Vec<_>>();
        contextual.iter().map(String::as_str).collect()
    } else {
        candidates
    };
    let scores = models.rerank(text, candidates).await;
    match scores {
        Ok(scores)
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
