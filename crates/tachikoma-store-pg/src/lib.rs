//! Versioned PostgreSQL memory with private exact and indexed production modes.

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use std::collections::HashMap;
use tachikoma_core::consolidation::{RejectedSource, SummarySource};
use tachikoma_core::{
    Attempt, Block, Deleted, FailureUpdate, Filters, Job, LongTermStore, MemoryDelete, Parent,
    Passage, Provenance, Save, Search, Start, Tier,
};
use tokio::sync::{Mutex, watch};
use tokio_postgres::{Client, NoTls, Row, types::Json};
use uuid::Uuid;

mod assets;
mod dense;
mod migration;
mod search;

pub struct PgStore {
    state: Mutex<State>,
    connection: watch::Sender<()>,
}

struct State {
    client: Client,
    closing: bool,
    checkpoint: Option<String>,
    // Only this daemon writes the private schema. Keep at most one filtered
    // snapshot to avoid transferring the full embedding matrix per query.
    vectors: Option<dense::Snapshot>,
}

impl PgStore {
    /// Cancel unfinished reservations on this daemon's connection only.
    pub async fn cancel_pending(&self) -> Result<()> {
        let mut state = self.state.lock().await;
        state.closing = true;
        // A dropped query future releases the mutex, but the backend can
        // still be waiting on a row. Fence prior commands before cleanup
        // and cancel a stalled statement over a separate protocol socket.
        let client = &state.client;
        let fence = client.batch_execute("SET statement_timeout='1s'");
        match tokio::time::timeout(std::time::Duration::from_millis(150), fence).await {
            Ok(result) => result?,
            Err(_) => {
                client.cancel_token().cancel_query(NoTls).await?;
                client.batch_execute("SET statement_timeout='1s'").await?;
            }
        }
        state.client.execute(
            "UPDATE jobs SET status='failed', error='daemon shutdown', retry_at=NULL
             WHERE owner_pid=pg_backend_pid() AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())
             AND status IN ('queued','running','retry_pending')", &[]).await?;
        Ok(())
    }

    /// Fail this session's unfinished jobs before releasing its store lock.
    /// Allow at most two seconds for cleanup, unlock and driver exit together.
    pub async fn close(self) -> Result<()> {
        tokio::time::timeout(std::time::Duration::from_secs(2), async move {
            // Startup can still see our backend in pg_stat_activity after
            // unlock, so it cannot reliably recover these jobs for us.
            self.cancel_pending().await.context(
                "Shutdown incomplete: pending job cleanup and database unlock unconfirmed",
            )?;
            let client = self.state.into_inner().client;
            let unlock = client
                .batch_execute("SELECT pg_advisory_unlock_all()")
                .await
                .context("Shutdown incomplete: PostgreSQL advisory unlock unconfirmed");
            drop(client);
            self.connection.closed().await;
            unlock
        })
        .await
        .context("Shutdown incomplete: database connection close or unlock unconfirmed")?
    }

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
        // Only the driver owns this receiver. It drops on permanent session
        // loss, independently of the client mutex or any pending SQL.
        let (lifetime, guard) = watch::channel(());
        tokio::spawn(async move {
            let _guard = guard;
            if let Err(error) = connection.await {
                eprintln!("PostgreSQL connection failed: {error}");
            }
        });
        migration::initialize(&mut client, model).await?;
        // A single locked receipt must not monopolize the shared backend.
        // Preserve a shorter operator timeout.
        client
            .batch_execute(
                "SELECT set_config('lock_timeout','1s',false)
            FROM pg_settings WHERE name='lock_timeout' AND (setting::int=0 OR setting::int>1000)",
            )
            .await?;
        Ok(Self {
            connection: lifetime,
            state: Mutex::new(State {
                client,
                closing: false,
                vectors: None,
                checkpoint: model.map(str::to_owned),
            }),
        })
    }
}

fn job(row: Row) -> Job {
    Job {
        job_id: row.get("job_id"),
        job_kind: row.get("job_kind"),
        sources: row.get("sources"),
        retry_at: row.get("retry_at"),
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
            modality: row.get("modality"),
            asset_id: row.get("asset_id"),
            media_caption: row.get("media_caption"),
            attachment: row.get::<_, Option<Json<_>>>("attachment").map(|v| v.0),
            source_kind: row.get("source_kind"),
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
    async fn valid_interval(
        &self,
        start: Option<chrono::DateTime<chrono::Utc>>,
        end: chrono::DateTime<chrono::Utc>,
    ) -> Result<bool> {
        let state = self.state.lock().await;
        ensure!(!state.closing, "Daemon shutting down");
        let row = state
            .client
            .query_one(
                "SELECT coalesce($1::timestamptz, now()) < $2::timestamptz",
                &[&start, &end],
            )
            .await?;
        Ok(row.get(0))
    }

    async fn owner_lost(&self) {
        self.connection.closed().await;
    }

    async fn enqueue(&self, request: &Save) -> Result<Job> {
        let state = self.state.lock().await;
        ensure!(!state.closing, "Daemon shutting down");
        let row = state
            .client
            .query_opt(
                "WITH reserved AS (
                INSERT INTO documents (namespace,source_id) VALUES ($1,$2)
                ON CONFLICT (namespace,source_id) DO UPDATE SET source_id=excluded.source_id
                WHERE documents.source_kind='direct_save' RETURNING document_id
             )
             INSERT INTO jobs (document_id,owner_pid,owner_start)
             SELECT document_id,pid,backend_start FROM reserved,pg_stat_activity
             WHERE pid=pg_backend_pid() RETURNING *",
                &[&request.namespace, &request.source_id],
            )
            .await?;
        Ok(job(row.ok_or(RejectedSource(
            "Source already belongs to a summary",
        ))?))
    }

    async fn enqueue_summary(&self, source: &SummarySource<'_>) -> Result<Uuid> {
        let state = self.state.lock().await;
        ensure!(!state.closing, "Daemon shutting down");
        let row = state
            .client
            .query_opt(
                include_str!("reserve_summary.sql"),
                &[
                    &source.snapshot().namespace,
                    &source.id(),
                    source.citations(),
                ],
            )
            .await;
        match row {
            Ok(Some(row)) => Ok(row.get(0)),
            Ok(None) => {
                Err(RejectedSource("Source already belongs to another kind or snapshot").into())
            }
            // Class 22 includes unrepresentable JSONB and text (e.g. NUL).
            // 54000 includes sources too large for the unique index.
            Err(error)
                if error.code().is_some_and(|state| {
                    state.code().starts_with("22") || state.code() == "54000"
                }) =>
            {
                Err(anyhow::Error::new(error)
                    .context(RejectedSource("PostgreSQL cannot store this source")))
            }
            Err(error) => Err(error.into()),
        }
    }

    async fn retry(
        &self,
        attempt: Attempt,
        reason: &str,
        delay: std::time::Duration,
    ) -> Result<()> {
        let changed = self.state.lock().await.client.execute(
            "UPDATE jobs SET status='retry_pending',error=$3,
                retry_at=clock_timestamp()+$4 * interval '1 second'
             WHERE job_id=$1 AND attempt_count=$2 AND status='running' AND job_kind='blackboard_consolidate'
               AND owner_pid=pg_backend_pid() AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())",
             &[&attempt.job_id,&attempt.number,&reason,&delay.as_secs_f64()]).await?;
        ensure!(changed == 1, "Attempt no longer running");
        Ok(())
    }

    async fn begin(&self, attempt: Attempt) -> Result<Start> {
        let state = self.state.lock().await;
        let args: &[&(dyn tokio_postgres::types::ToSql + Sync)] =
            &[&attempt.job_id, &attempt.number];
        let changed = state.client.execute(
            "UPDATE jobs SET status='running',attempt_count=$2,retry_at=NULL
             WHERE job_id=$1 AND attempt_count=$2-1
               AND owner_pid=pg_backend_pid() AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())
               AND ((status='queued' AND attempt_count=0) OR
                    (status='retry_pending' AND retry_at<=clock_timestamp()))",args).await?;
        if changed == 1 {
            return Ok(Start::Started);
        }
        // Never infer that zero rows means failure. Only this owner may wait
        // for a matching future retry. Use the database clock for that too.
        let pending = state.client.query_opt(
            "SELECT GREATEST(0.001,extract(epoch FROM retry_at-clock_timestamp()))::float8
             FROM jobs WHERE job_id=$1 AND attempt_count=$2-1 AND status='retry_pending'
               AND owner_pid=pg_backend_pid() AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())",args).await?;
        Ok(match pending {
            Some(row) => Start::Wait(std::time::Duration::from_secs_f64(row.get(0))),
            None => Start::Inactive,
        })
    }

    async fn fail(&self, attempt: Attempt, reason: &str) -> Result<FailureUpdate> {
        // A timed-out begin can leave either side of the transition durable.
        // An old attempt can never cancel its successor or its backoff.
        let row = self.state.lock().await.client.query_opt(
            "UPDATE jobs SET status='failed',retry_at=NULL,error=$3
             WHERE job_id=$1 AND owner_pid=pg_backend_pid()
               AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())
               AND ((status='running' AND attempt_count=$2) OR
                    (attempt_count=$2-1 AND (status='queued' OR
                        (status='retry_pending' AND retry_at<=clock_timestamp()))))
             RETURNING status",&[&attempt.job_id,&attempt.number,&reason]).await?;
        Ok(match row {
            Some(row) if row.get::<_, &str>(0) == "failed" => FailureUpdate::Failed,
            _ => FailureUpdate::Unchanged,
        })
    }

    async fn commit(
        &self,
        attempt: Attempt,
        request: Save,
        mut passages: Vec<Passage>,
        model: Option<&str>,
    ) -> Result<()> {
        let id = attempt.job_id;
        let mut state = self.state.lock().await;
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
                "UPDATE documents d SET title=$2, agent_id=$3, metadata=CASE
                    WHEN j.job_kind='blackboard_consolidate'
                    THEN $4::jsonb || jsonb_build_object('sources', j.sources)
                    ELSE $4::jsonb END, revision=$1,
                    tags=$5, valid_from=coalesce($6, now()), valid_until=$7,
                    recorded_at=now(), generation=j.generation
                 FROM jobs j WHERE j.job_id=$1 AND j.status='running' AND j.attempt_count=$10
                   AND j.owner_pid=pg_backend_pid() AND j.owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())
                   AND d.document_id=j.document_id AND d.namespace=$8 AND d.source_id=$9
                   AND d.generation < j.generation
                   AND ((j.job_kind='direct_ingest' AND d.source_kind='direct_save')
                     OR (j.job_kind='blackboard_consolidate' AND d.source_kind='blackboard_summary'
                        AND d.revision IS NULL AND d.metadata->'sources'=j.sources))
                 RETURNING d.document_id, d.source_kind",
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
                    &attempt.number,
                ],
            )
            .await?;
        let parent: Uuid = row.get(0);
        // Search merges document || passage. Only the receipt can supply
        // summary citations, even when another writer completes this job.
        if row.get::<_, &str>(1) == "blackboard_summary" {
            ensure!(
                passages.iter().all(|p| p.original.is_none()),
                "Unexpected summary asset"
            );
            for passage in &mut passages {
                passage.metadata.remove("sources");
            }
        }
        assets::register(&tx, &request.namespace, &passages).await?;
        tx.execute("DELETE FROM passages WHERE document_id = $1", &[&parent])
            .await?;
        tx.execute(
            include_str!("replace.sql"),
            &[&parent, &Json(passages), &model, &request.namespace],
        )
        .await?;
        let updated = tx
            .execute(
                "UPDATE jobs SET status = 'succeeded', error=NULL,
                passage_ids = (SELECT array_agg($2::text || ':' || position ORDER BY position)
                               FROM passages WHERE document_id = $3),
                embedding_count = (SELECT count(embedding) FROM passages WHERE document_id = $3)
             WHERE job_id = $1 AND status='running' AND attempt_count=$4
               AND owner_pid=pg_backend_pid() AND owner_start=(SELECT backend_start FROM pg_stat_activity WHERE pid=pg_backend_pid())",
                &[&id, &request.source_id, &parent,&attempt.number],
            )
            .await?;
        ensure!(updated == 1, "Job cancelled before commit");
        tx.commit().await?;
        Ok(())
    }

    async fn status(&self, id: Uuid) -> Result<Job> {
        Ok(job(self
            .state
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
        let mut state = self.state.lock().await;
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
                "UPDATE jobs SET status='failed', retry_at=NULL, error='document deleted'
                WHERE document_id=$1 AND status IN ('queued','running','retry_pending')",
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
        let rows = self.state.lock().await.client.query(
            "SELECT parent_id, parent_title,
                string_agg(joiner || substr(content, overlap_prefix_len + 1) || suffix, '' ORDER BY position) AS body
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
        let mut state = self.state.lock().await;
        let rows = state.candidates(namespace, filters, search, limit).await?;
        Ok(rows.into_iter().map(block).collect())
    }
}
