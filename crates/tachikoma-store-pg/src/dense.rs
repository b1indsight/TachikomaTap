//! Exact inner products over the last eligible set of PostgreSQL vectors.

use anyhow::{Result, ensure};
use tachikoma_core::Filters;
use tokio_postgres::{Client, types::Json};
use uuid::Uuid;

pub(super) struct Snapshot {
    namespace: String,
    filters: Filters,
    model: String,
    rows: Vec<(Uuid, i32, Vec<f32>)>,
}

impl Snapshot {
    pub fn matches(&self, namespace: &str, filters: &Filters, model: &str) -> bool {
        self.namespace == namespace && &self.filters == filters && self.model == model
    }

    pub async fn load(
        client: &Client,
        namespace: &str,
        filters: &Filters,
        model: &str,
    ) -> Result<Self> {
        let values = client
            .query(
                &format!(
                    "SELECT document_id, position, model, embedding
             FROM documents d JOIN passages USING(document_id)
             WHERE {} ORDER BY source_id COLLATE \"C\", position",
                    super::search::FILTER
                ),
                &[
                    &namespace,
                    &Json(&filters.metadata),
                    &filters.tags,
                    &filters.document_id,
                    &filters.source_id,
                ],
            )
            .await?;
        let mut rows = Vec::with_capacity(values.len());
        for row in values {
            ensure!(
                row.get::<_, Option<&str>>("model") == Some(model),
                "Embedding model mismatch"
            );
            rows.push((row.get(0), row.get(1), row.get(3)));
        }
        Ok(Self {
            namespace: namespace.into(),
            filters: filters.clone(),
            model: model.into(),
            rows,
        })
    }

    /// Return parallel arrays for PostgreSQL unnest in best-first order.
    pub fn top(&self, query: &[f32], limit: usize) -> (Vec<Uuid>, Vec<i32>, Vec<f64>) {
        let mut hits: Vec<_> = self
            .rows
            .iter()
            .map(|(id, pos, vector)| {
                let score: f32 = vector.iter().zip(query).map(|(a, b)| a * b).sum();
                (score, *id, *pos)
            })
            .collect();
        hits.sort_by(|a, b| b.0.total_cmp(&a.0));
        let (mut ids, mut positions, mut scores) = (Vec::new(), Vec::new(), Vec::new());
        for (score, id, pos) in hits.into_iter().take(limit) {
            ids.push(id);
            positions.push(pos);
            scores.push(f64::from(score));
        }
        (ids, positions, scores)
    }
}
