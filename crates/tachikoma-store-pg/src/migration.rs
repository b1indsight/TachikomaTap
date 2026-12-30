//! Transactional upgrades of the original demo tables. Extension installation
//! and server configuration belong to the database operator.
use anyhow::{Context, Result, ensure};
use tachikoma_core::passage_tokens;
use tokio_postgres::{Client, Transaction, types::Json};
use uuid::Uuid;

pub(super) async fn initialize(client: &mut Client, model: Option<&str>) -> Result<()> {
    let tx = client.transaction().await?;
    // Release relation locks before a caller can repair a rejected schema.
    if let Err(error) = migrate(&tx, model).await {
        tx.rollback()
            .await
            .context("Failed to roll back memory migration")?;
        return Err(error);
    }
    tx.commit().await?;
    Ok(())
}

async fn migrate(tx: &Transaction<'_>, model: Option<&str>) -> Result<()> {
    tx.batch_execute("SELECT pg_advisory_xact_lock(78643401)")
        .await?;
    // The exact demo caches vectors locally. It must remain a private writer.
    let lock = if model.is_some() {
        "SELECT pg_advisory_lock_shared(78643402)"
    } else {
        "SELECT pg_advisory_lock(78643402)"
    };
    // A just-stopped daemon can still be closing its backend. Give it
    // time to release the session lock without hanging on a live writer.
    tx.batch_execute("SET LOCAL lock_timeout = '2s'").await?;
    tx.batch_execute(lock)
        .await
        .context("Cannot acquire memory store session lock")?;
    tx.batch_execute("SET LOCAL lock_timeout TO DEFAULT")
        .await?;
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
        (0..=6).contains(&version),
        "Unsupported memory schema version {version}"
    );
    let checkpoint = row.get::<_, Option<&str>>(1);
    if version < 6 && model.is_some() {
        // A v5 writer would reintroduce caption-only tokens. Exclude it
        // until COMMIT. The migration lock serializes new opens.
        tx.batch_execute("SET LOCAL lock_timeout='2s'; SELECT pg_advisory_xact_lock(78643402)")
            .await
            .context("Disconnect existing writers before upgrading memory to v6")?;
        tx.batch_execute("SET LOCAL lock_timeout TO DEFAULT")
            .await?;
    }
    if let Some(model) = model {
        check_compatibility(tx, checkpoint, model).await?;
    } else {
        ensure!(
            checkpoint.is_none(),
            "Use production mode for an indexed database"
        );
    }
    if version == 0 {
        tx.batch_execute(include_str!("v1.sql")).await?;
    }
    // From v3 the checkpoint distinguishes indexed databases from demos.
    // Older rows need the same whole-word casing as new writes and queries.
    if version < 3 {
        tx.batch_execute(include_str!("v3.sql")).await?;
        retokenize(tx, false).await?;
    }
    if version < 4 {
        tx.batch_execute(include_str!("v4.sql")).await?;
    }
    if version < 5 {
        tx.batch_execute(include_str!("v5.sql")).await?;
    }
    // Older schemas had no media children. Never retokenize existing text
    // twice, or rebuild the same index entries at each startup.
    if version == 5 {
        retokenize(tx, true).await?;
    }
    if version < 6 {
        tx.batch_execute("UPDATE memory_schema SET version=6")
            .await?;
    }
    if let Some(model) = model {
        tx.batch_execute("SET search_path TO shakespeare_demo, public")
            .await?;
        if checkpoint.is_none() {
            tx.execute("UPDATE memory_schema SET checkpoint=$1", &[&model])
                .await?;
            tx.batch_execute(include_str!("v2.sql")).await?;
        }
        check_indexes(tx).await?;
        tx.batch_execute("SET hnsw.iterative_scan = strict_order; SET hnsw.ef_search = 100")
            .await?;
    }
    // A second production connection must not fail another worker's queue.
    tx.execute(
        "UPDATE jobs SET status='failed', retry_at=NULL, error='daemon restarted during ingestion'
                WHERE status IN ('queued','running','retry_pending') AND NOT EXISTS (
                  SELECT FROM pg_stat_activity WHERE pid=owner_pid AND backend_start=owner_start)",
        &[],
    )
    .await?;
    Ok(())
}

/// Reject incompatible production opens before versioned DDL or token updates.
async fn check_compatibility(
    tx: &Transaction<'_>,
    checkpoint: Option<&str>,
    model: &str,
) -> Result<()> {
    ensure!(
        !model.trim().is_empty() && checkpoint.is_none_or(|saved| saved == model),
        "Embedding model mismatch with the memory checkpoint"
    );
    for name in ["vector", "pg_textsearch"] {
        ensure!(
            tx.query_opt("SELECT 1 FROM pg_extension WHERE extname=$1", &[&name])
                .await?
                .is_some(),
            "Production memory requires the {name} extension"
        );
    }
    ensure!(
        tx.query_opt(
            "SELECT 1 FROM passages WHERE model IS DISTINCT FROM $1 LIMIT 1",
            &[&model]
        )
        .await?
        .is_none(),
        "Embedding model mismatch or missing embeddings, re-embed the corpus before enabling production"
    );
    Ok(())
}

/// Walk the immutable primary key once. Rebuild every legacy row with the
/// current tokenizer, including ASCII identifiers beyond the lexeme limit.
async fn retokenize(tx: &Transaction<'_>, media_only: bool) -> Result<()> {
    // asset_id does not exist yet during the v3 text upgrade.
    let filter = if media_only {
        "asset_id IS NOT NULL AND"
    } else {
        ""
    };
    let select = format!(
        "SELECT document_id, position, heading_path, content FROM passages
             WHERE {filter} ($1::uuid IS NULL OR (document_id, position) > ($1, $2))
             ORDER BY document_id, position LIMIT 128"
    );
    let mut document = None::<Uuid>;
    let mut position = 0i32;
    loop {
        let page = tx.query(&select, &[&document, &position]).await?;
        let Some(last) = page.last() else {
            return Ok(());
        };
        document = Some(last.get(0));
        position = last.get(1);
        let mut ids = Vec::<Uuid>::with_capacity(page.len());
        let mut positions = Vec::<i32>::with_capacity(page.len());
        let mut tokens = Vec::with_capacity(page.len());
        for row in page {
            ids.push(row.get(0));
            positions.push(row.get(1));
            tokens.push(Json(passage_tokens(row.get(2), row.get(3))));
        }
        let updated = tx
            .execute(
                "UPDATE passages p SET tokens=ARRAY(SELECT jsonb_array_elements_text(batch.terms))
             FROM unnest($1::uuid[], $2::int[], $3::jsonb[]) AS batch(id, pos, terms)
             WHERE p.document_id=batch.id AND p.position=batch.pos",
                &[&ids, &positions, &tokens],
            )
            .await?;
        ensure!(
            updated == ids.len() as u64,
            "Incomplete passage token migration"
        );
    }
}

/// A same-named index may be partial, cover a different column or use
/// another vector metric. Check the live catalog before accepting queries.
async fn check_indexes(tx: &Transaction<'_>) -> Result<()> {
    for (name, method, column, opclass) in [
        ("passages_ip", "hnsw", "dense", "vector_ip_ops"),
        ("passages_bm25", "bm25", "lexical_tokens", "text_bm25_ops"),
    ] {
        let found = tx
            .query_opt(
                "SELECT 1 FROM pg_index i
             JOIN pg_class c ON c.oid=i.indexrelid
             JOIN pg_am am ON am.oid=c.relam
             JOIN pg_attribute a ON a.attrelid=i.indrelid AND a.attnum=i.indkey[0]
             JOIN pg_opclass op ON op.oid=i.indclass[0] AND op.opcmethod=am.oid
             WHERE i.indrelid='shakespeare_demo.passages'::regclass AND c.relname=$1
               AND am.amname=$2 AND a.attname=$3 AND op.opcname=$4
               AND i.indisvalid AND i.indisready AND i.indislive
               AND i.indnatts=1 AND i.indpred IS NULL AND i.indexprs IS NULL
               AND (am.amname<>'bm25' OR 'text_config=simple'=ANY(c.reloptions))",
                &[&name, &method, &column, &opclass],
            )
            .await?;
        ensure!(
            found.is_some(),
            "Missing or invalid index {name}: expected {method}({column} {opclass})"
        );
    }
    Ok(())
}
