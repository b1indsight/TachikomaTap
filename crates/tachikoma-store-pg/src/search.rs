//! Both modes apply the same document predicates before the candidate cutoff.
use super::{State, dense};
use anyhow::{Result, ensure};
use tachikoma_core::{Filters, Search};
use tokio_postgres::{
    Row,
    types::{Json, ToSql},
};

const FILTER: &str = "namespace=$1 AND d.metadata @> $2 AND tags @> $3
    AND ($4::uuid IS NULL OR document_id=$4) AND ($5::text IS NULL OR source_id=$5)";
const COLUMNS: &str = "document_id, revision, source_id, source_kind, position, parent_id, heading_path,
    parent_order, start_byte, end_byte, overlap_prefix_len,
    modality, asset_id, media_caption,
    CASE WHEN p.asset_id IS NOT NULL THEN
        (SELECT jsonb_build_object('mime_type',a.mime_type,'uri',a.storage_uri,'bytes',a.byte_size)
         FROM media_assets a WHERE a.asset_id=p.asset_id AND a.namespace=d.namespace)
    END AS attachment,
    content, d.metadata || p.metadata AS provenance, agent_id, tags, valid_from, valid_until, recorded_at";

/// Retain cutoff ties before imposing bytewise source and numeric position order.
/// A bare distance operator in the inner ORDER BY admits both native index scans.
fn native(distance: &str) -> String {
    format!(
        r#"SELECT *, -distance::float8 AS score FROM (
        SELECT {COLUMNS}, {distance} AS distance
        FROM passages p JOIN documents d USING(document_id)
        WHERE {FILTER} ORDER BY distance FETCH FIRST $6 ROWS WITH TIES
    ) hits ORDER BY distance, source_id COLLATE "C", position LIMIT $6"#
    )
}

impl State {
    pub(super) async fn candidates(
        &mut self,
        namespace: &str,
        filters: &Filters,
        search: Search<'_>,
        limit: usize,
    ) -> Result<Vec<Row>> {
        let limit = i64::try_from(limit)?;
        if limit == 0 {
            return Ok(Vec::new());
        }
        let metadata = Json(&filters.metadata);
        let mut args: Vec<&(dyn ToSql + Sync)> = vec![
            &namespace,
            &metadata,
            &filters.tags,
            &filters.document_id,
            &filters.source_id,
            &limit,
        ];
        let rows = match search {
            Search::Metadata => {
                self.client
                    .query(
                        &format!(
                            r#"SELECT {COLUMNS}, 1.0::float8 AS score
                FROM documents d JOIN passages p USING(document_id) WHERE {FILTER}
                ORDER BY source_id COLLATE "C", position LIMIT $6"#
                        ),
                        &args,
                    )
                    .await?
            }
            Search::Bm25([]) => return Ok(Vec::new()),
            Search::Bm25(terms) => {
                let sql = if self.checkpoint.is_some() {
                    native("lexical_tokens <@> to_bm25query(lexemes($7), 'passages_bm25')")
                } else {
                    format!(include_str!("bm25.sql"), columns = COLUMNS, filter = FILTER)
                };
                args.push(&terms);
                let mut rows = self.client.query(&sql, &args).await?;
                // Standalone native scoring can return zero for nonmatches.
                rows.retain(|r| r.get::<_, f64>("score") > 0.);
                rows
            }
            Search::Vector(query, model) => {
                if let Some(saved) = &self.checkpoint {
                    ensure!(model == saved, "Embedding model mismatch");
                    args.push(&query);
                    // An approximate scan may miss rows after filtering or return
                    // an arbitrary subset of an equal-distance group. Discard
                    // that pool on short reads or ties at the cutoff.
                    let probe = limit
                        .checked_add(1)
                        .ok_or_else(|| anyhow::anyhow!("Limit too large"))?;
                    args[5] = &probe;
                    let mut pool = self
                        .client
                        .query(&native("dense <#> $7::real[]::vector(768)"), &args)
                        .await?;
                    if pool.len() == probe as usize
                        && pool[limit as usize].get::<_, f64>("score")
                            != pool[limit as usize - 1].get::<_, f64>("score")
                    {
                        pool.pop();
                        pool
                    } else {
                        args[5] = &limit;
                        // Arithmetic prevents a second approximate index scan.
                        self.client
                            .query(&native("(dense <#> $7::real[]::vector(768)) + 0"), &args)
                            .await?
                    }
                } else {
                    if self
                        .vectors
                        .as_ref()
                        .is_none_or(|s| !s.matches(namespace, filters, model))
                    {
                        // The snapshot covers every eligible row, independent of top_k.
                        let rows = self
                            .client
                            .query(
                                &format!(
                                    r#"SELECT document_id,position,model,embedding
                               FROM documents d JOIN passages USING(document_id)
                               WHERE {FILTER} ORDER BY source_id COLLATE "C", position"#
                                ),
                                &args[..5],
                            )
                            .await?;
                        self.vectors =
                            Some(dense::Snapshot::from_rows(rows, namespace, filters, model)?);
                    }
                    let (ids, positions, scores) =
                        self.vectors.as_ref().unwrap().top(query, limit as usize);
                    self.client.query(&format!("SELECT {COLUMNS}, score
                        FROM unnest($1::uuid[], $2::int[], $3::float8[]) WITH ORDINALITY AS hits(document_id,position,score,i)
                        JOIN passages p USING(document_id,position) JOIN documents d USING(document_id) ORDER BY i"),
                        &[&ids,&positions,&scores]).await?
                }
            }
        };
        Ok(rows)
    }
}
