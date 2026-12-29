//! Single-daemon PostgreSQL backend for the text demo.

use anyhow::Result;
use async_trait::async_trait;
use std::collections::HashMap;
use tachikoma_core::{Block, Filters, Job, LongTermStore, Parent, Passage, Save, Search, Tier};
use tokio::sync::Mutex;
use tokio_postgres::{Client, NoTls, Row, types::Json};
use uuid::Uuid;

mod dense;

pub struct PgStore(Mutex<State>);

struct State {
    client: Client,
    // Only this daemon writes the private schema. Keep at most one filtered
    // snapshot to avoid transferring the full embedding matrix per query.
    vectors: Option<dense::Snapshot>,
}

impl PgStore {
    /// Initialize an isolated schema in the demo's private database.
    pub async fn connect(database: &str) -> Result<Self> {
        let (client, connection) = tokio_postgres::connect(database, NoTls).await?;
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                eprintln!("PostgreSQL connection failed: {error}");
            }
        });
        client.batch_execute(include_str!("schema.sql")).await?;
        Ok(Self(Mutex::new(State {
            client,
            vectors: None,
        })))
    }
}

fn job(row: Row) -> Job {
    Job {
        job_id: row.get("job_id"),
        document_id: row.get("document_id"),
        status: row.get("status"),
        attempt_count: row.get("attempt_count"),
        error: row.get("error"),
        passage_ids: row.get("passage_ids"),
        embedding_count: row.get("embedding_count"),
    }
}

fn block(row: Row) -> Block {
    let source: String = row.get("source_id");
    let position = row.get::<_, i32>("position") as usize;
    Block {
        parent_revision: Some(row.get("revision")),
        parent_id: Some(row.get("document_id")),
        heading_path: Some(row.get("heading_path")),
        tier: Tier::LongTerm,
        doc_id: row.get("document_id"),
        passage_id: format!("{source}:{position}"),
        position,
        source,
        metadata: row.get("provenance"),
        content: row.get("content"),
        score: row.get("score"),
    }
}

#[async_trait]
impl LongTermStore for PgStore {
    async fn enqueue(&self, request: &Save) -> Result<Job> {
        let row = self
            .0
            .lock()
            .await
            .client
            .query_one(
                "WITH reserved AS (
                INSERT INTO documents (namespace, source_id) VALUES ($1, $2)
                ON CONFLICT (namespace, source_id) DO UPDATE SET source_id = excluded.source_id
                RETURNING document_id
            )
            INSERT INTO jobs (document_id) SELECT document_id FROM reserved RETURNING *",
                &[&request.namespace, &request.source_id],
            )
            .await?;
        Ok(job(row))
    }

    async fn begin(&self, id: Uuid) -> Result<()> {
        self.0
            .lock()
            .await
            .client
            .execute(
                "UPDATE jobs SET status = 'running', attempt_count = 1 WHERE job_id = $1",
                &[&id],
            )
            .await?;
        Ok(())
    }

    async fn fail(&self, id: Uuid, reason: &str) -> Result<()> {
        self.0
            .lock()
            .await
            .client
            .execute(
                "UPDATE jobs SET status = 'failed', error = $2 WHERE job_id = $1",
                &[&id, &reason],
            )
            .await?;
        Ok(())
    }

    async fn commit(
        &self,
        id: Uuid,
        request: Save,
        passages: Vec<Passage>,
        model: Option<&str>,
    ) -> Result<()> {
        let mut state = self.0.lock().await;
        // Invalidate before awaiting COMMIT, even if the caller is cancelled.
        state.vectors = None;
        let tx = state.client.transaction().await?;
        let row = tx
            .query_one(
                "UPDATE documents SET title = $2, agent_id = $3, metadata = $4, revision = $1
             WHERE document_id = (SELECT document_id FROM jobs WHERE job_id = $1)
             RETURNING document_id",
                &[
                    &id,
                    &request.title,
                    &request.agent_id,
                    &Json(request.metadata),
                ],
            )
            .await?;
        let parent: Uuid = row.get(0);
        tx.execute("DELETE FROM passages WHERE document_id = $1", &[&parent])
            .await?;
        tx.execute(
            "INSERT INTO passages (document_id, position, heading_path, overlap_prefix_len,
                                   content, metadata, tokens, embedding, model)
             SELECT $1, i, heading_path, overlap_prefix_len, content, metadata, tokens, vector, $3
             FROM ROWS FROM(jsonb_to_recordset($2) AS
                (heading_path text, overlap_prefix_len integer, content text, metadata jsonb,
                 tokens text[], vector real[]))
             WITH ORDINALITY AS batch(heading_path, overlap_prefix_len, content, metadata, tokens, vector, i)",
            &[&parent, &Json(passages), &model]).await?;
        tx.execute(
            "UPDATE jobs SET status = 'succeeded',
                passage_ids = (SELECT array_agg($2::text || ':' || position ORDER BY position)
                               FROM passages WHERE document_id = $3),
                embedding_count = (SELECT count(embedding) FROM passages WHERE document_id = $3)
             WHERE job_id = $1",
            &[&id, &request.source_id, &parent],
        )
        .await?;
        tx.commit().await?;
        Ok(())
    }

    async fn status(&self, id: Uuid) -> Result<Job> {
        Ok(job(self
            .0
            .lock()
            .await
            .client
            .query_one("SELECT * FROM jobs WHERE job_id = $1", &[&id])
            .await?))
    }

    async fn parents(&self, namespace: &str, revisions: &[Uuid]) -> Result<HashMap<Uuid, Parent>> {
        // Adjacent children with a shared prefix continue the previous text directly.
        // PostgreSQL substring offsets are one-based Unicode character positions.
        let rows = self
            .0
            .lock()
            .await
            .client
            .query(
                "SELECT revision, title,
                    string_agg(substr(content, overlap_prefix_len + 1),
                               CASE WHEN overlap_prefix_len = 0 THEN chr(10) ELSE '' END
                               ORDER BY position) AS body
             FROM documents JOIN passages USING (document_id)
             WHERE namespace = $1 AND revision = ANY($2)
             GROUP BY revision, title",
                &[&namespace, &revisions],
            )
            .await?;
        Ok(rows
            .into_iter()
            .map(|row| {
                (
                    row.get("revision"),
                    Parent {
                        title: row.get("title"),
                        content: row.get("body"),
                    },
                )
            })
            .collect())
    }

    async fn search(
        &self,
        namespace: &str,
        filters: &Filters,
        search: Search<'_>,
        limit: usize,
    ) -> Result<Vec<Block>> {
        let mut state = self.0.lock().await;
        let State { client, vectors } = &mut *state;
        let metadata = Json(&filters.metadata);
        let limit = i64::try_from(limit)?;
        let rows = match search {
            Search::Metadata => client.query(
                "SELECT document_id, revision, source_id, position, heading_path, content, d.metadata || p.metadata AS provenance,
                 1.0::float8 AS score FROM documents d JOIN passages p USING(document_id)
                 WHERE namespace = $1 AND d.metadata @> $2 ORDER BY source_id, position LIMIT $3",
                &[&namespace, &metadata, &limit],
            ).await?,
            Search::Bm25(terms) => client.query(include_str!("bm25.sql"),
                &[&namespace, &metadata, &terms, &limit]).await?,
            Search::Vector(query, model) => {
                if vectors.as_ref().is_none_or(|s| !s.matches(namespace,filters,model)) {
                    *vectors = Some(dense::Snapshot::load(client,namespace,filters,model).await?);
                }
                let (ids, positions, scores) = vectors.as_ref().unwrap().top(query,limit as usize);
                client.query(
                    "SELECT document_id, revision, source_id, position, heading_path, content, d.metadata || p.metadata AS provenance, score
                     FROM unnest($1::uuid[], $2::int[], $3::float8[]) WITH ORDINALITY AS hits(document_id, position, score, i)
                     JOIN passages p USING(document_id, position) JOIN documents d USING(document_id) ORDER BY i",
                    &[&ids,&positions,&scores]).await?
            }
        };
        Ok(rows.into_iter().map(block).collect())
    }
}
