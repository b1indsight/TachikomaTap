//! Transactional upgrades of the original demo tables. Extension installation
//! and server configuration belong to the database operator.
use anyhow::{Result, ensure};
use tachikoma_core::words;
use tokio_postgres::Client;

pub(super) async fn initialize(client: &mut Client, model: Option<&str>) -> Result<()> {
    let tx = client.transaction().await?;
    tx.batch_execute("SELECT pg_advisory_xact_lock(78643401)")
        .await?;
    // The exact demo caches vectors locally. It must remain a private writer.
    let lock = if model.is_some() {
        "SELECT pg_try_advisory_lock_shared(78643402)"
    } else {
        "SELECT pg_try_advisory_lock(78643402)"
    };
    ensure!(
        tx.query_one(lock, &[]).await?.get::<_, bool>(0),
        "Database already in use by an incompatible store"
    );
    tx.batch_execute(include_str!("schema.sql")).await?;
    tx.batch_execute(
        "CREATE TABLE IF NOT EXISTS memory_schema (
            singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
            version int NOT NULL,
            checkpoint text UNIQUE
        );
        INSERT INTO memory_schema(version) VALUES(0) ON CONFLICT DO NOTHING;",
    )
    .await?;
    let row = tx
        .query_one("SELECT version, checkpoint FROM memory_schema", &[])
        .await?;
    let version: i32 = row.get(0);
    ensure!(
        (0..=2).contains(&version),
        "Unsupported memory schema version {version}"
    );
    if version == 0 {
        tx.batch_execute(include_str!("v1.sql")).await?;
        // Old rows used Latin word boundaries even for Chinese.
        for row in tx
            .query(
                "SELECT document_id, position, heading_path, content FROM passages
                            WHERE octet_length(content) <> length(content)
                               OR octet_length(heading_path) <> length(heading_path)",
                &[],
            )
            .await?
        {
            let mut terms = words(row.get(2));
            terms.extend(words(row.get(3)));
            tx.execute(
                "UPDATE passages SET tokens=$3 WHERE document_id=$1 AND position=$2",
                &[&row.get::<_, uuid::Uuid>(0), &row.get::<_, i32>(1), &terms],
            )
            .await?;
        }
    }
    if let Some(model) = model {
        tx.batch_execute("SET search_path TO shakespeare_demo, public")
            .await?;
        for name in ["vector", "pg_textsearch"] {
            ensure!(
                tx.query_opt("SELECT 1 FROM pg_extension WHERE extname=$1", &[&name])
                    .await?
                    .is_some(),
                "Production memory requires the {name} extension"
            );
        }
        ensure!(
            !model.trim().is_empty()
                && row
                    .get::<_, Option<&str>>(1)
                    .is_none_or(|saved| saved == model)
                && tx
                    .query_opt(
                        "SELECT 1 FROM passages WHERE model IS DISTINCT FROM $1 LIMIT 1",
                        &[&model]
                    )
                    .await?
                    .is_none(),
            "Embedding model mismatch or missing embeddings, re-embed the corpus before enabling production"
        );
        if version < 2 {
            tx.execute("UPDATE memory_schema SET checkpoint=$1", &[&model])
                .await?;
            tx.batch_execute(include_str!("v2.sql")).await?;
        }
        ensure!(
            tx.query_one(
                "SELECT count(*) FROM pg_index WHERE indrelid='passages'::regclass
            AND indexrelid IN (to_regclass('passages_ip'),to_regclass('passages_bm25'))
            AND indisvalid AND indisready",
                &[]
            )
            .await?
            .get::<_, i64>(0)
                == 2,
            "Production memory requires valid HNSW and BM25 indexes"
        );
        tx.batch_execute("SET hnsw.iterative_scan = strict_order; SET hnsw.ef_search = 100")
            .await?;
    } else {
        ensure!(version < 2, "Use production mode for an indexed database");
    }
    // A second production connection must not fail another worker's queue.
    tx.execute(
        "UPDATE jobs SET status='failed', error='daemon restarted during ingestion'
                WHERE status IN ('queued','running') AND NOT EXISTS (
                  SELECT FROM pg_stat_activity WHERE pid=owner_pid AND backend_start=owner_start)",
        &[],
    )
    .await?;
    tx.commit().await?;
    Ok(())
}
