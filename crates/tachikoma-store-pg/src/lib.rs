//! Single-daemon PostgreSQL backend for the text demo.

use anyhow::Result;
use async_trait::async_trait;
use tachikoma_core::{Block, Filters, Job, LongTermStore, Save, Search, Tier, words};
use tokio_postgres::{Client, NoTls, Row, types::Json};
use uuid::Uuid;

pub struct PgStore(Client);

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
        Ok(Self(client))
    }
}

fn job(row: Row) -> Job {
    Job {
        job_id: row.get("job_id"),
        document_id: row.get("document_id"),
        status: row.get("status"),
        attempt_count: row.get("attempt_count"),
        error: row.get("error"),
    }
}

#[async_trait]
impl LongTermStore for PgStore {
    async fn enqueue(&self, request: &Save) -> Result<Job> {
        let row = self
            .0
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

    async fn ingest(&self, job_id: Uuid, request: Save) -> Result<()> {
        self.0
            .execute(
                "UPDATE jobs SET status = 'running', attempt_count = 1 WHERE job_id = $1",
                &[&job_id],
            )
            .await?;
        let tokens = words(&request.content);
        let result = self.0.execute(
            "WITH saved AS (
                UPDATE documents SET title = $2, agent_id = $3, content = $4, metadata = $5, tokens = $6
                WHERE document_id = (SELECT document_id FROM jobs WHERE job_id = $1)
                RETURNING document_id
            )
            UPDATE jobs SET status = 'succeeded' FROM saved
            WHERE job_id = $1 AND jobs.document_id = saved.document_id",
            &[&job_id, &request.title, &request.agent_id, &request.content,
                &Json(request.metadata), &tokens],
        ).await;
        if let Err(error) = result {
            self.0
                .execute(
                    "UPDATE jobs SET status = 'failed', error = $2 WHERE job_id = $1",
                    &[&job_id, &error.to_string()],
                )
                .await?;
            return Err(error.into());
        }
        Ok(())
    }

    async fn status(&self, id: Uuid) -> Result<Job> {
        Ok(job(self
            .0
            .query_one("SELECT * FROM jobs WHERE job_id = $1", &[&id])
            .await?))
    }

    async fn search(
        &self,
        namespace: &str,
        filters: &Filters,
        search: Search<'_>,
        limit: usize,
    ) -> Result<Vec<Block>> {
        let limit = i64::try_from(limit)?;
        let metadata = Json(&filters.metadata);
        let rows = match search {
            Search::Metadata => self
                .0
                .query(
                    "SELECT document_id, source_id, content, 1.0::float8 AS score FROM documents
                 WHERE namespace = $1 AND content IS NOT NULL AND metadata @> $2
                 ORDER BY source_id LIMIT $3",
                    &[&namespace, &metadata, &limit],
                )
                .await?,
            Search::Bm25(terms) => {
                self.0
                    .query(
                        include_str!("bm25.sql"),
                        &[&namespace, &metadata, &terms, &limit],
                    )
                    .await?
            }
        };
        Ok(rows
            .into_iter()
            .map(|row| Block {
                tier: Tier::LongTerm,
                doc_id: row.get("document_id"),
                source: row.get("source_id"),
                content: row.get("content"),
                score: row.get("score"),
            })
            .collect())
    }
}
