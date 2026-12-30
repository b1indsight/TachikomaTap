//! Competing PostgreSQL backends must agree on identity and attempt ownership.
use super::regressions::connect;
use super::*;
use tachikoma_core::{
    Attempt, Entry, FailureUpdate, LongTermStore, Passage, Save, Start,
    consolidation::{RejectedSource, Snapshot, Trigger},
};
use tachikoma_store_pg::PgStore;

pub(super) fn snapshot() -> Snapshot {
    Snapshot {
        namespace: "shakespeare".into(),
        session_id: "s".into(),
        trigger: Trigger::Flush,
        entries: vec![Entry {
            entry_id: "764716fa-9494-463b-8d2e-b88781c2ade2".parse().unwrap(),
            version: 1,
            session_cursor: 1,
            topic: "db".into(),
            key: "metric".into(),
            agent_id: "a".into(),
            content: "volatile body".into(),
            expires_at: "2030-01-01T00:00:00Z".parse().unwrap(),
            tags: vec![],
            attachments: vec![],
        }],
    }
}

async fn publish(store: &PgStore, attempt: Attempt, id: &str) -> Result<()> {
    let request: Save = serde_json::from_value(json!({"namespace":"shakespeare","source_id":id,
        "agent_id":"a","title":"Stored","content":"metric","metadata":{"sources":"wrong"}}))?;
    let passage = Passage {
        parent_order: 0,
        parent_title: "Stored".into(),
        heading_path: "Stored".into(),
        joiner: String::new(),
        suffix: String::new(),
        start_byte: 0,
        end_byte: 6,
        content: "metric".into(),
        overlap_prefix_len: 0,
        metadata: serde_json::from_value(json!({"sources":"wrong passage","other":"kept"}))?,
        tokens: vec!["metric".into()],
        vector: Some(vector()),
    };
    store
        .commit(attempt, request, vec![passage], Some("fixture"))
        .await
}

fn indexed() -> Result<Cluster> {
    let db = Cluster::configured("-c shared_preload_libraries=pg_textsearch")?;
    db.sql("CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch")?;
    Ok(db)
}

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn owner_and_ordinal_guard_all_transitions() -> Result<()> {
    let db = indexed()?;
    let owner = PgStore::production(&db.database(), "fixture").await?;
    let other = PgStore::production(&db.database(), "fixture").await?;
    let sql = connect(&db.database()).await?;
    let snap = snapshot();
    let source = snap.source()?;
    let id = owner.enqueue_summary(&source).await?;
    let first = Attempt::first(id);
    let second = Attempt {
        job_id: id,
        number: 2,
    };
    assert_eq!(other.begin(first).await?, Start::Inactive);
    assert_eq!(owner.begin(first).await?, Start::Started);
    assert_eq!(owner.begin(first).await?, Start::Inactive);
    assert!(other.retry(first, "wrong", Duration::ZERO).await.is_err());
    assert!(matches!(
        other.fail(first, "wrong").await?,
        FailureUpdate::Unchanged
    ));
    owner.retry(first, "retry", Duration::from_secs(60)).await?;
    let before = serde_json::to_value(owner.status(id).await?)?;
    assert!(matches!(owner.begin(second).await?, Start::Wait(_)));
    assert_eq!(other.begin(second).await?, Start::Inactive);
    assert!(matches!(
        owner.fail(first, "late").await?,
        FailureUpdate::Unchanged
    ));
    assert_eq!(serde_json::to_value(other.status(id).await?)?, before);
    // Make the deadline due in the database, independently of Tokio time.
    sql.execute(
        "UPDATE shakespeare_demo.jobs SET retry_at=clock_timestamp() WHERE job_id=$1",
        &[&id],
    )
    .await?;
    assert_eq!(other.begin(second).await?, Start::Inactive);
    assert_eq!(owner.begin(first).await?, Start::Inactive);
    assert_eq!(other.status(id).await?.attempt_count, 1);
    assert_eq!(owner.begin(second).await?, Start::Started);
    for (writer, attempt) in [(&owner, first), (&other, second)] {
        assert!(publish(writer, attempt, source.id()).await.is_err());
        assert!(writer.retry(attempt, "late", Duration::ZERO).await.is_err());
        assert!(matches!(
            writer.fail(attempt, "late").await?,
            FailureUpdate::Unchanged
        ));
    }
    let running = owner.status(id).await?;
    assert_eq!(
        (running.status.as_str(), running.attempt_count),
        ("running", 2)
    );
    publish(&owner, second, source.id()).await?;
    assert!(matches!(
        owner.fail(second, "late").await?,
        FailureUpdate::Unchanged
    ));
    assert!(publish(&owner, second, source.id()).await.is_err());
    assert_eq!(other.enqueue_summary(&source).await?, id);
    assert_eq!(
        sql.query_one("SELECT count(*) FROM shakespeare_demo.jobs", &[])
            .await?
            .get::<_, i64>(0),
        1
    );
    let receipt = other.status(id).await?;
    assert_eq!(receipt.status, "succeeded");
    assert_eq!(receipt.sources.as_ref(), Some(source.citations()));
    let row = sql
        .query_one(
            "SELECT d.metadata->'sources'=j.sources AND NOT p.metadata ? 'sources'
        AND p.metadata->>'other'='kept' AND j.sources::text NOT LIKE '%volatile body%'
        FROM shakespeare_demo.documents d JOIN shakespeare_demo.jobs j ON d.revision=j.job_id
        JOIN shakespeare_demo.passages p ON p.document_id=d.document_id",
            &[],
        )
        .await?;
    assert!(row.get::<_, bool>(0));
    drop((owner, other));
    db.stop()
}

#[tokio::test]
#[ignore = "requires PostgreSQL 17 with vector and pg_textsearch"]
async fn scoped_identity_conflicts_and_recovery() -> Result<()> {
    let db = indexed()?;
    let owner = PgStore::production(&db.database(), "fixture").await?;
    let other = PgStore::production(&db.database(), "fixture").await?;
    let snap = snapshot();
    let source = snap.source()?;
    let job = owner.enqueue_summary(&source).await?;
    let doc = owner.status(job).await?.document_id;
    let sql = connect(&db.database()).await?;
    // Simulate a colliding durable key by seeding a different binding.
    let mut changed = snapshot();
    changed.entries[0].version = 2;
    changed.entries[0].session_cursor = 2;
    let updated = changed.source()?;
    sql.execute(
        "UPDATE shakespeare_demo.documents SET source_id=$1 WHERE document_id=$2",
        &[&updated.id(), &doc],
    )
    .await?;
    assert!(
        other
            .enqueue_summary(&updated)
            .await
            .unwrap_err()
            .is::<RejectedSource>()
    );
    sql.execute(
        "UPDATE shakespeare_demo.documents SET source_id=$1 WHERE document_id=$2",
        &[&source.id(), &doc],
    )
    .await?;
    assert_eq!(
        owner.status(job).await?.sources.as_ref(),
        Some(source.citations())
    );
    let mut session = snapshot();
    session.session_id = "another".into();
    let mut restarted = snapshot();
    restarted.entries[0].entry_id = "ca4bb0fa-91b5-4145-83ef-ae1a81b67a9d".parse()?;
    let mut forged = snapshot();
    forged.entries[0].content = "different".into();
    let mut documents = std::collections::HashSet::from([doc]);
    for revision in [&changed, &session, &restarted, &forged] {
        let id = other.enqueue_summary(&revision.source()?).await?;
        assert!(documents.insert(other.status(id).await?.document_id));
    }
    let first = Attempt::first(job);
    assert_eq!(owner.begin(first).await?, Start::Started);
    owner.retry(first, "retry", Duration::from_secs(60)).await?;
    drop(owner);
    timeout(Duration::from_secs(2), async {
        while sql
            .query_one(
                "SELECT EXISTS(SELECT FROM shakespeare_demo.jobs j JOIN pg_stat_activity a
             ON j.owner_pid=a.pid AND j.owner_start=a.backend_start WHERE job_id=$1)",
                &[&job],
            )
            .await?
            .get::<_, bool>(0)
        {
            sleep(Duration::from_millis(10)).await;
        }
        Ok::<_, anyhow::Error>(())
    })
    .await??;
    let recovered = PgStore::production(&db.database(), "fixture").await?;
    assert_eq!(recovered.status(job).await?.status, "failed");
    let retry = other.enqueue_summary(&source).await?;
    assert_ne!(retry, job);
    assert_eq!(other.status(retry).await?.document_id, doc);
    assert_eq!(
        sql.query_one(
            "SELECT count(*) FROM shakespeare_demo.jobs WHERE status='queued'",
            &[]
        )
        .await?
        .get::<_, i64>(0),
        5
    );
    drop((recovered, other));
    db.stop()
}

#[tokio::test]
async fn context_splits_preserve_one_job_and_single_overflow_is_terminal() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Models::default());
    let daemon = super::regressions::start(&db.database(), models.clone(), &root).await?;
    let client = Client::connect(&daemon.url).await?;
    let mut ids = vec![];
    for i in 0..4 {
        let mut note = put(&format!("split {i} metric"));
        note["key"] = json!(i.to_string());
        ids.push(client.call("blackboard_put", note).await?["entry_id"].clone());
    }
    let receipt = client.call("blackboard_flush", flush()).await?;
    let job = wait(&client, &receipt, "succeeded").await?;
    assert_eq!(job["attempt_count"], 1);
    assert_eq!(models.calls.load(Ordering::SeqCst), 7);
    let entries = job["sources"]["entries"].as_array().unwrap();
    assert!(entries.iter().map(|e| &e["entry_id"]).eq(ids.iter()));
    let mut note = put("single overflow");
    note["key"] = json!("overflow");
    client.call("blackboard_put", note).await?;
    let receipt = client.call("blackboard_flush", flush()).await?;
    let failed = wait(&client, &receipt, "failed").await?;
    assert_eq!(failed["attempt_count"], 1);
    assert!(
        failed["error"]
            .as_str()
            .unwrap()
            .contains("context exceeded")
    );
    assert_eq!(models.calls.load(Ordering::SeqCst), 8);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}
