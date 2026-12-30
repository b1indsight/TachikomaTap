//! Regressions for resources held across blocking document preparation.
use super::*;
use tachikoma_core::media::{
    Attachment, AttachmentInput, DocumentBatch, MediaError, MediaResolver, MediaStore, ModelBatch,
    ModelMedia, Original, ValidatedBatch,
};
use tokio::time::{Duration, timeout};

// Separate production sessions let PostgreSQL confirm both waiters. All
// three writers contend for the same two workers in a single LocalMedia.
#[tokio::test]
#[ignore = "requires PostgreSQL with vector and pg_textsearch"]
async fn interval_waits_leave_media_free_for_accepted_jobs() -> Result<()> {
    let db = indexed()?;
    let root = tempfile::tempdir()?;
    let media = Arc::new(LocalMedia::open(root.path(), Default::default())?);
    let models = Arc::new(Runtime::default());
    let start = || async {
        Daemon::production_with_runtime(
            &db.database(),
            models.clone(),
            media.clone(),
            Default::default(),
            manual(),
        )
        .await
    };
    let active = start().await?;
    let left = start().await?;
    let right = start().await?;
    let writer = Client::connect(&active.url).await?;
    let second = Client::connect(&left.url).await?;
    let third = Client::connect(&right.url).await?;

    models.pause.store(true, SeqCst);
    let receipt = writer
        .call("memory_save", save(vec![image(), image()]))
        .await?;
    timeout(Duration::from_secs(5), models.started.notified()).await?;

    // Install a controllable recording clock in the two later sessions only.
    db.sql(
        "CREATE FUNCTION shakespeare_demo.set_path() RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    PERFORM set_config('search_path','shakespeare_demo,public,pg_catalog',false);
                    PERFORM set_config('lock_timeout','15s',false);
                    RETURN NEW;
                END $$;
            CREATE TRIGGER install_clock AFTER INSERT ON shakespeare_demo.jobs
                FOR EACH ROW EXECUTE FUNCTION shakespeare_demo.set_path()",
    )?;
    let request = |source: &str, attachments: Vec<Value>| {
        let mut request = save(attachments);
        request["source_id"] = json!(source);
        request
    };
    second.save_document(request("left", vec![])).await?;
    third.save_document(request("right", vec![])).await?;
    db.sql(
        "CREATE FUNCTION shakespeare_demo.now() RETURNS timestamptz LANGUAGE plpgsql AS $$
              BEGIN
                PERFORM pg_advisory_xact_lock_shared(918415);
                RETURN pg_catalog.now();
              END $$",
    )?;
    let (observer, connection) =
        tokio_postgres::connect(&db.database(), tokio_postgres::NoTls).await?;
    tokio::spawn(connection);
    observer
        .batch_execute("SELECT pg_advisory_lock(918415)")
        .await?;
    let bounded = |source: &str| {
        let mut save = request(source, vec![image()]);
        save["valid_until"] = json!("2100-01-01T00:00:00Z");
        save
    };
    let check = async {
        let waiting = "SELECT count(*) = 2 FROM pg_stat_activity
            WHERE wait_event = 'advisory' AND query LIKE 'SELECT coalesce(%'";
        while !observer.query_one(waiting, &[]).await?.get::<_, bool>(0) {
            tokio::task::yield_now().await;
        }
        models.resume.notify_one();
        let job = loop {
            let job = writer
                .call("memory_job_status", json!({"job_id":receipt["job_id"]}))
                .await?;
            if job["status"] != "running" {
                break job;
            }
            tokio::task::yield_now().await;
        };
        assert_eq!(job["status"], "succeeded", "{job}");
        assert_eq!(job["attempt_count"], 1);
        assert_eq!(job["embedding_count"], 3);
        assert_eq!(models.native_documents.load(SeqCst), 2);
        // Both media permits must be available before either SQL call exits.
        let probe = || media.validate("team", vec![serde_json::from_value(image()).unwrap()]);
        let permits = [probe().await?, probe().await?];
        assert!(observer.query_one(waiting, &[]).await?.get::<_, bool>(0));
        drop(permits);
        observer
            .batch_execute("SELECT pg_advisory_unlock(918415)")
            .await?;
        Ok::<_, anyhow::Error>(())
    };
    timeout(Duration::from_secs(10), async {
        tokio::try_join!(
            second.save_document(bounded("left")),
            third.save_document(bounded("right")),
            check
        )
    })
    .await??;
    for client in [writer, second, third] {
        client.close().await?;
    }
    for daemon in [active, left, right] {
        daemon.stop().await?;
    }
    db.stop()
}

// Panic with a real worker permit held, both before and after the validated
// batch crosses the adapter boundary. Other operations use the normal store.
struct PanickingMedia(LocalMedia);
struct PanickingBatch(Box<dyn DocumentBatch>);

impl DocumentBatch for PanickingBatch {
    fn publish_documents(self: Box<Self>) -> Result<Vec<Original>, MediaError> {
        let _held = self.0;
        panic!("private publication detail")
    }
}

#[async_trait::async_trait]
impl MediaStore for PanickingMedia {
    async fn validate(
        &self,
        ns: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ValidatedBatch>, MediaError> {
        self.0.validate(ns, inputs).await
    }
    async fn read(&self, ns: &str, item: &Attachment, max: usize) -> Result<Vec<u8>, MediaError> {
        self.0.read(ns, item, max).await
    }
}

#[async_trait::async_trait]
impl MediaResolver for PanickingMedia {
    async fn resolve(&self, ns: &str, item: &Attachment) -> Result<ModalityPart, MediaError> {
        self.0.resolve(ns, item).await
    }
}

#[async_trait::async_trait]
impl ModelMedia for PanickingMedia {
    fn validate_documents(
        &self,
        ns: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn DocumentBatch>, MediaError> {
        let batch = self.0.validate_documents(ns, inputs)?;
        match ns {
            "validate" => panic!("private validation detail"),
            "publish" => Ok(Box::new(PanickingBatch(batch))),
            _ => Ok(batch),
        }
    }
    async fn validate_model(
        &self,
        ns: &str,
        inputs: Vec<AttachmentInput>,
    ) -> Result<Box<dyn ModelBatch>, MediaError> {
        self.0.validate_model(ns, inputs).await
    }
}

#[tokio::test]
async fn document_panics_never_report_embedding_errors_or_leak_admission() -> Result<()> {
    let db = Cluster::start()?;
    let root = tempfile::tempdir()?;
    let models = Arc::new(Runtime::default());
    let media = Arc::new(PanickingMedia(LocalMedia::open(
        root.path(),
        Default::default(),
    )?));
    let daemon = Daemon::with_runtime(
        &db.database(),
        models.clone(),
        media,
        Default::default(),
        manual(),
    )
    .await?;
    let client = Client::connect(&daemon.url).await?;
    // Exhaust the entire write queue if a panic leaks its admission.
    for ns in ["validate", "publish"].into_iter().cycle().take(16) {
        let mut request = save(vec![image()]);
        request["namespace"] = json!(ns);
        let error = client.rejection("memory_save", request).await?;
        assert_eq!(error, json!({"code":"STORAGE_ERROR"}));
    }
    assert_eq!(root.path().read_dir()?.count(), 0);
    assert_eq!(models.calls.load(SeqCst), 0);
    db.sql("DO $$ BEGIN IF EXISTS (SELECT FROM shakespeare_demo.jobs) THEN RAISE EXCEPTION 'unexpected job'; END IF; END $$")?;
    let job = client.save_document(save(vec![image()])).await?;
    assert_eq!(job["embedding_count"], 2);
    client.close().await?;
    daemon.stop().await?;
    db.stop()
}
