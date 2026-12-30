//! Automatic and manual admission share the board's finite claim budget.

mod summary;
use super::{Chunking, Inference, MemoryError, ingest, jobs};
use anyhow::{Context, Result};
use futures_util::FutureExt;
use serde::Serialize;
use std::panic::AssertUnwindSafe;
use std::{sync::Arc, time::Duration};
use tachikoma_core::{
    LongTermStore,
    consolidation::{
        Capture, CaptureError, ConsolidationSource, Flush, RejectedSource, SummaryBatch,
    },
    media::ModelMedia,
    models::{DocumentSource, ModelRuntime},
};
use tokio::{
    sync::{mpsc, oneshot},
    task::{JoinHandle, JoinSet},
    time::{MissedTickBehavior, interval, sleep, timeout},
};
use uuid::Uuid;

#[derive(Serialize, Default)]
pub struct FlushReceipt {
    pub job_id: Option<Uuid>,
    pub entries_captured: usize,
}

type Reply = oneshot::Sender<Result<FlushReceipt, MemoryError>>;

struct Work {
    batch: Box<dyn SummaryBatch>,
    reply: Option<Reply>,
}

/// Drop the last handle to stop automatic capture and drain accepted work.
#[derive(Clone)]
pub struct ConsolidationWorker {
    board: Arc<dyn ConsolidationSource>,
    queue: mpsc::Sender<Work>,
}

struct Pipeline {
    store: Arc<dyn LongTermStore>,
    models: Arc<dyn ModelRuntime>,
    media: Arc<dyn ModelMedia>,
    chunks: Chunking,
}

impl ConsolidationWorker {
    /// The board limits all outstanding claims including handoffs and sleepers.
    pub fn start(
        board: Arc<dyn ConsolidationSource>,
        mut wakes: mpsc::Receiver<()>,
        store: Arc<dyn LongTermStore>,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn ModelMedia>,
        chunks: Chunking,
    ) -> (Self, JoinHandle<()>) {
        let (queue, mut manual) = mpsc::channel(16);
        let worker = Self {
            board: board.clone(),
            queue,
        };
        let pipeline = Arc::new(Pipeline {
            store,
            models,
            media,
            chunks,
        });
        let task = tokio::spawn(async move {
            let mut jobs = JoinSet::new();
            let mut tick = interval(Duration::from_secs(1));
            tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
            loop {
                tokio::select! {
                    request = manual.recv() => {
                        let Some(work) = request else { break };
                        jobs.spawn(pipeline.clone().run(work));
                        continue;
                    }
                    Some(()) = wakes.recv() => {}
                    _ = tick.tick() => {}
                    Some(result) = jobs.join_next(), if !jobs.is_empty() => {
                        if let Err(error) = result {
                            eprintln!("Consolidation task failed: {error}");
                        }
                        continue;
                    }
                }
                while let Ok(Some(batch)) = board.capture(Capture::Automatic) {
                    jobs.spawn(pipeline.clone().run(Work { batch, reply: None }));
                }
            }
            while let Some(result) = jobs.join_next().await {
                if let Err(error) = result {
                    eprintln!("Consolidation task failed: {error}");
                }
            }
        });
        (worker, task)
    }

    /// Transfer ownership before awaiting PostgreSQL. A disconnect cannot
    /// orphan the receipt or release a snapshot while a write is in flight.
    pub async fn flush(&self, request: Flush) -> Result<FlushReceipt, MemoryError> {
        let permit = self
            .queue
            .try_reserve()
            .map_err(|_| MemoryError::Saturated)?;
        let batch = self
            .board
            .capture(Capture::Flush {
                namespace: &request.namespace,
                session_id: &request.session_id,
                topics: request.topics.as_deref(),
            })
            .map_err(|error| match error {
                CaptureError::Disabled => MemoryError::InvalidInput("Consolidation disabled"),
                CaptureError::AtCapacity => MemoryError::Saturated,
            })?;
        let Some(batch) = batch else {
            return Ok(FlushReceipt::default());
        };
        let (reply, receipt) = oneshot::channel();
        permit.send(Work {
            batch,
            reply: Some(reply),
        });
        receipt.await.map_err(|e| MemoryError::Store(e.into()))?
    }
}

impl Pipeline {
    async fn run(self: Arc<Self>, Work { batch, reply }: Work) {
        let snapshot = batch.snapshot();
        let (source, sources) = summary::provenance(snapshot);
        let job = match self
            .store
            .enqueue_summary(&snapshot.namespace, &source, &sources)
            .await
        {
            Ok(job) => job,
            Err(error) => {
                eprintln!("Cannot reserve consolidation: {error:#}");
                if let Some(rejection) = error.downcast_ref::<RejectedSource>() {
                    batch.fail_permanently();
                    if let Some(reply) = reply {
                        let _ = reply.send(Err(MemoryError::InvalidInput(rejection.0)));
                    }
                    return;
                }
                if let Some(reply) = reply {
                    let _ = reply.send(Err(MemoryError::Store(error)));
                }
                // Release wakes the scanner. Avoid spinning during a database outage.
                sleep(Duration::from_secs(1)).await;
                batch.release();
                return;
            }
        };
        let id = job.job_id;
        if let Some(reply) = reply {
            let _ = reply.send(Ok(FlushReceipt {
                job_id: Some(id),
                entries_captured: snapshot.entries.len(),
            }));
        }
        let delays = [Duration::from_millis(250), Duration::from_millis(500)];
        let mut retries = delays.into_iter();
        let failure = loop {
            if let Err(error) = self.store.begin(id).await {
                break error;
            }
            // A panicking runtime must consume an attempt. Unwinding through
            // the claim would release it for unlimited automatic recapture.
            let result = AssertUnwindSafe(async {
                let request = timeout(
                    super::inference::BACKGROUND_TIMEOUT,
                    summary::distill(
                        snapshot,
                        &source,
                        &sources,
                        self.models.as_ref(),
                        self.media.as_ref(),
                    ),
                )
                .await
                .context("Summary timed out")??;
                let encoder = Inference::Runtime(self.models.clone());
                ingest::ingest(
                    self.store.as_ref(),
                    Some(&encoder),
                    id,
                    request,
                    self.chunks,
                    DocumentSource::Consolidation,
                )
                .await
            })
            .catch_unwind()
            .await
            .unwrap_or_else(|_| Err(anyhow::anyhow!("Consolidation attempt panicked")));
            let Err(error) = result else {
                batch.acknowledge();
                return;
            };
            let Some(delay) = retries
                .next()
                .filter(|_| !error.is::<super::inference::OversizedText>())
            else {
                break error;
            };
            if let Err(error) = self.store.retry(id, &jobs::diagnostic(&error), delay).await {
                break error;
            }
            sleep(delay).await;
        };
        match jobs::settle(self.store.as_ref(), id, &failure).await {
            jobs::Outcome::Committed => batch.acknowledge(),
            jobs::Outcome::Failed => batch.fail_permanently(),
        }
    }
}
