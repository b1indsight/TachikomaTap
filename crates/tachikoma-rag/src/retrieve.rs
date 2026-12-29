use anyhow::Result;
use serde::Serialize;
use std::{collections::BTreeMap, sync::Arc};
use tachikoma_core::{Block, LongTermStore, Query, Search, TextModels};

const POOL: usize = 50;

#[derive(Default, Serialize)]
pub struct Trace {
    lexical_rank: Option<usize>,
    lexical_score: Option<f64>,
    vector_rank: Option<usize>,
    vector_score: Option<f64>,
    fusion_score: Option<f64>,
    rerank_score: Option<f64>,
}

#[derive(Default)]
pub struct Response {
    pub blocks: Vec<Block>,
    /// Parent context is assembled only after ranking the individual child blocks.
    pub formatted_context: String,
    pub trace: BTreeMap<String, Trace>,
    pub degraded: bool,
}

/// Preserve evidence from both routes even when the final cutoff excludes a candidate.
fn fuse(lexical: Vec<Block>, dense: Vec<Block>, hybrid: bool) -> Response {
    let mut result = Response::default();
    let mut unique = BTreeMap::new();
    for (is_dense, hits) in [(false, lexical), (true, dense)] {
        for (i, hit) in hits.into_iter().enumerate() {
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
    result.blocks.sort_by(|a, b| b.score.total_cmp(&a.score));
    result.blocks.truncate(POOL);
    result
}

/// Retrieve the entire candidate pool before applying a learned listwise ranking.
pub async fn ranked(
    store: &dyn LongTermStore,
    models: Arc<dyn TextModels>,
    query: &Query,
    terms: &[String],
) -> Result<Response> {
    let text = query.query.clone().unwrap_or_default();
    let lexical = if query.mode != "vector" {
        store
            .search(&query.namespace, &query.filters, Search::Bm25(terms), POOL)
            .await?
    } else {
        vec![]
    };
    let dense = if query.mode != "lexical_bm25" {
        let encoder = models.clone();
        let input = text.clone();
        let vector = tokio::task::spawn_blocking(move || encoder.query(&input)).await??;
        super::ingest::validate(&vector)?;
        store
            .search(
                &query.namespace,
                &query.filters,
                Search::Vector(&vector, models.model_id()),
                POOL,
            )
            .await?
    } else {
        vec![]
    };
    let mut result = fuse(lexical, dense, query.mode == "hybrid");
    if query.rerank && !result.blocks.is_empty() {
        let candidates: Vec<_> = result
            .blocks
            .iter()
            .map(|hit| hit.content.clone())
            .collect();
        let scores = tokio::task::spawn_blocking(move || {
            models.rerank(&text, candidates.iter().map(String::as_str).collect())
        })
        .await?;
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
                result.degraded = true;
            }
        }
    }
    Ok(result)
}
