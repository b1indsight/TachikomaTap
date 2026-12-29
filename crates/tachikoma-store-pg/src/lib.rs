//! Versioned PostgreSQL memory with private exact and indexed production modes.

use anyhow::{Result, ensure};
use async_trait::async_trait;
use std::collections::HashMap;
use tachikoma_core::{
    Block, Deleted, Filters, Job, LongTermStore, MemoryDelete, Parent, Passage, Provenance, Save,
    Search, Tier,
};
use tokio::sync::Mutex;
use tokio_postgres::{Client, NoTls, Row, types::Json};
use uuid::Uuid;

mod dense;
mod migration;
mod search;

pub struct PgStore(Mutex<State>);

struct State {
    client: Client,
    checkpoint: Option<String>,
    // Only this daemon writes the private schema. Keep at most one filtered
    // snapshot to avoid transferring the full embedding matrix per query.
    vectors: Option<dense::Snapshot>,
}

impl PgStore {
    /// Initialize an isolated schema in the demo's private database.
    pub async fn connect(database: &str) -> Result<Self> {
        Self::open(database, None).await
    }

    /// Upgrade a database with vector and pg_textsearch already installed.
    pub async fn production(database: &str, checkpoint: &str) -> Result<Self> {
        Self::open(database, Some(checkpoint)).await
    }

    async fn open(database: &str, model: Option<&str>) -> Result<Self> {
        let (mut client, connection) = tokio_postgres::connect(database, NoTls).await?;
        tokio::spawn(async move {
            if let Err(error) = connection.await {
                eprintln!("PostgreSQL connection failed: {error}");
            }
        });
        migration::initialize(&mut client, model).await?;
        Ok(Self(Mutex::new(State {
            client,
            vectors: None,
            checkpoint: model.map(str::to_owned),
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
        parent_id: Some(row.get("parent_id")),
        provenance: Some(Provenance {
            parent_order: row.get("parent_order"),
            start_byte: row.get("start_byte"),
            end_byte: row.get("end_byte"),
            overlap_prefix_len: row.get("overlap_prefix_len"),
            agent_id: row.get("agent_id"),
            tags: row.get("tags"),
            valid_from: row.get("valid_from"),
            valid_until: row.get("valid_until"),
            recorded_at: row.get("recorded_at"),
        }),
        parent_revision: Some(row.get("revision")),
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
            INSERT INTO jobs (document_id, owner_pid, owner_start)
            SELECT document_id, pid, backend_start FROM reserved, pg_stat_activity
            WHERE pid=pg_backend_pid() RETURNING *",
                &[&request.namespace, &request.source_id],
            )
            .await?;
        Ok(job(row))
    }

    async fn begin(&self, id: Uuid) -> Result<()> {
        let updated = self.0
            .lock()
            .await
            .client
            .execute(
                "UPDATE jobs SET status = 'running', attempt_count = 1 WHERE job_id = $1 AND status='queued'",
                &[&id],
            )
            .await?;
        ensure!(updated == 1, "Job no longer queued");
        Ok(())
    }

    async fn fail(&self, id: Uuid, reason: &str) -> Result<()> {
        self.0
            .lock()
            .await
            .client
            .execute(
                "UPDATE jobs SET status = 'failed', error = $2 WHERE job_id = $1 AND status IN ('queued','running')",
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
        ensure!(!passages.is_empty(), "Empty replacement");
        if let Some(checkpoint) = &state.checkpoint {
            ensure!(
                model == Some(checkpoint.as_str()) && passages.iter().all(|p| p.vector.is_some()),
                "Embedding model mismatch"
            );
        }
        // Invalidate before awaiting COMMIT, even if the caller is cancelled.
        state.vectors = None;
        let tx = state.client.transaction().await?;
        let row = tx
            .query_one(
                "UPDATE documents d SET title=$2, agent_id=$3, metadata=$4, revision=$1,
                    tags=$5, valid_from=coalesce($6, now()), valid_until=$7,
                    recorded_at=now(), generation=j.generation
                 FROM jobs j WHERE j.job_id=$1 AND j.status='running'
                   AND d.document_id=j.document_id AND d.namespace=$8 AND d.source_id=$9
                   AND d.generation < j.generation
                 RETURNING d.document_id",
                &[
                    &id,
                    &request.title,
                    &request.agent_id,
                    &Json(request.metadata),
                    &request.tags,
                    &request.valid_from,
                    &request.valid_until,
                    &request.namespace,
                    &request.source_id,
                ],
            )
            .await?;
        let parent: Uuid = row.get(0);
        tx.execute("DELETE FROM passages WHERE document_id = $1", &[&parent])
            .await?;
        tx.execute(
            include_str!("replace.sql"),
            &[
                &parent,
                &Json(passages),
                &model,
                &(!request.spans.is_empty()),
                &request.title,
            ],
        )
        .await?;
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

    async fn delete(&self, request: MemoryDelete) -> Result<Deleted> {
        ensure!(
            request.document_id.is_some() != request.source_id.is_some(),
            "Expected one selector"
        );
        let mut state = self.0.lock().await;
        state.vectors = None;
        let tx = state.client.transaction().await?;
        // Lock the document before counting children or cancelling jobs. A
        // concurrent replacement must finish first or see a missing document.
        let row = tx
            .query_opt(
                "SELECT document_id, revision FROM documents WHERE namespace=$1
            AND (document_id=$2 OR source_id=$3) FOR UPDATE",
                &[&request.namespace, &request.document_id, &request.source_id],
            )
            .await?;
        let mut counts = Deleted {
            deleted_documents: 0,
            deleted_chunks: 0,
        };
        if let Some(row) = row {
            let id: Uuid = row.get(0);
            counts.deleted_documents = u64::from(row.get::<_, Option<Uuid>>(1).is_some());
            tx.execute(
                "UPDATE jobs SET status='failed', error='document deleted'
                WHERE document_id=$1 AND status IN ('queued','running')",
                &[&id],
            )
            .await?;
            counts.deleted_chunks = tx
                .execute("DELETE FROM passages WHERE document_id=$1", &[&id])
                .await?;
            tx.execute("DELETE FROM documents WHERE document_id=$1", &[&id])
                .await?;
        }
        tx.commit().await?;
        Ok(counts)
    }

    async fn parents(
        &self,
        namespace: &str,
        keys: &[(Uuid, Uuid)],
    ) -> Result<HashMap<Uuid, Parent>> {
        let (ids, revisions): (Vec<_>, Vec<_>) = keys.iter().copied().unzip();
        let rows = self.0.lock().await.client.query(
            "SELECT parent_id, parent_title,
                string_agg(substr(content, overlap_prefix_len + 1), joiner ORDER BY position) AS body
             FROM documents JOIN passages USING (document_id)
             WHERE namespace=$1 AND (parent_id,revision) IN (SELECT * FROM unnest($2::uuid[], $3::uuid[]))
             GROUP BY parent_id, parent_title",
            &[&namespace,&ids,&revisions]).await?;
        Ok(rows
            .into_iter()
            .map(|row| {
                (
                    row.get(0),
                    Parent {
                        title: row.get(1),
                        content: row.get(2),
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
        let rows = state.candidates(namespace, filters, search, limit).await?;
        Ok(rows.into_iter().map(block).collect())
    }
}
