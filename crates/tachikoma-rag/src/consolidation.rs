//! Automatic and manual admission share the board's finite claim budget.

mod summary;
use super::{Chunking, Inference, MemoryError, ingest, jobs};
use anyhow::{Context, Result};
use futures_util::FutureExt;
use serde::Serialize;
use std::panic::AssertUnwindSafe;
use std::{sync::Arc, time::Duration};
use tachikoma_core::{
    Attempt, LongTermStore,
    consolidation::{
        Capture, CaptureError, ConsolidationSource, Flush, RejectedSource, SummaryBatch,
        SummarySource,
    },
    media::{MediaError, MediaResolver},
    models::{DocumentSource, ModelError, ModelRuntime},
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
    manual: Option<(Flush, Reply)>,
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
    media: Arc<dyn MediaResolver>,
    chunks: Chunking,
}

impl ConsolidationWorker {
    /// The board limits all outstanding claims including handoffs and sleepers.
    pub fn start(
        board: Arc<dyn ConsolidationSource>,
        wakes: mpsc::Receiver<()>,
        store: Arc<dyn LongTermStore>,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn MediaResolver>,
        chunks: Chunking,
    ) -> (Self, JoinHandle<()>) {
        Self::start_until(
            board,
            wakes,
            store,
            models,
            media,
            chunks,
            std::future::pending(),
        )
    }

    /// As in start, dropping the last handle drains accepted work. Resolving
    /// force_stop instead cancels it and joins every child before returning.
    pub fn start_until(
        board: Arc<dyn ConsolidationSource>,
        mut wakes: mpsc::Receiver<()>,
        store: Arc<dyn LongTermStore>,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn MediaResolver>,
        chunks: Chunking,
        force_stop: impl Future<Output = ()> + Send + 'static,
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
            let scan = async {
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
                        jobs.spawn(pipeline.clone().run(Work {
                            batch,
                            manual: None,
                        }));
                    }
                }
                while let Some(result) = jobs.join_next().await {
                    if let Err(error) = result {
                        eprintln!("Consolidation task failed: {error}");
                    }
                }
            };
            tokio::select! {
                biased;
                () = force_stop => {}
                _ = pipeline.store.owner_lost() => {}
                () = scan => return,
            }
            // Close both admission paths before waiting on destructors.
            // Released claims remain available to the next owner.
            drop(wakes);
            drop(manual);
            jobs.shutdown().await;
        });
        (worker, task)
    }

    /// Transfer ownership before awaiting PostgreSQL. A disconnect cannot
    /// orphan the receipt or release a snapshot while a write is in flight.
    pub async fn flush(&self, request: Flush) -> Result<FlushReceipt, MemoryError> {
        let permit = self.queue.try_reserve().map_err(MemoryError::admission)?;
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
            manual: Some((request, reply)),
        });
        receipt.await.map_err(|e| MemoryError::Store(e.into()))?
    }
}

impl Pipeline {
    async fn run(self: Arc<Self>, Work { batch, manual }: Work) {
        // A public producer may ignore capture filters. Validate the same
        // borrow used for identity, media reads and publication.
        let snapshot = batch.snapshot();
        let reply = if let Some((request, reply)) = manual {
            if !request.includes(snapshot) {
                batch.release();
                let _ = reply.send(Err(MemoryError::InvalidInput(
                    "Snapshot outside flush scope",
                )));
                return;
            }
            Some(reply)
        } else {
            None
        };
        let reservation = async {
            let source = snapshot.source()?;
            let id = self.store.enqueue_summary(&source).await?;
            Ok::<_, anyhow::Error>((source, id))
        }
        .await;
        let (source, id) = match reservation {
            Ok(reserved) => reserved,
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
        if let Some(reply) = reply {
            let _ = reply.send(Ok(FlushReceipt {
                job_id: Some(id),
                entries_captured: snapshot.entries.len(),
            }));
        }
        let mut attempt = Attempt::first(id);
        loop {
            match self.attempt(attempt, &source).await {
                jobs::Outcome::Committed => return batch.acknowledge(),
                jobs::Outcome::Failed => return batch.fail_permanently(),
                jobs::Outcome::Retry => attempt.number += 1,
            }
        }
    }

    async fn attempt(&self, attempt: Attempt, source: &SummarySource<'_>) -> jobs::Outcome {
        let store = self.store.as_ref();
        match jobs::begin(store, attempt).await {
            Ok(true) => {}
            Ok(false) => return jobs::settle(store, attempt, None).await,
            Err(error) => {
                return jobs::settle(store, attempt, Some(jobs::diagnostic(&error))).await;
            }
        }
        // A panicking runtime must consume an attempt. Unwinding through
        // the claim would release it for unlimited automatic recapture.
        let result = AssertUnwindSafe(async {
            let request = timeout(
                super::inference::BACKGROUND_TIMEOUT,
                summary::distill(source, self.models.as_ref(), self.media.as_ref()),
            )
            .await
            .context("Summary timed out")??;
            let encoder = Inference::Runtime(self.models.clone(), None);
            ingest::ingest(
                self.store.as_ref(),
                Some(&encoder),
                attempt,
                ingest::Document {
                    request,
                    originals: vec![],
                },
                self.chunks,
                DocumentSource::Consolidation,
            )
            .await
        })
        .catch_unwind()
        .await
        .unwrap_or_else(|_| Err(anyhow::anyhow!("Consolidation attempt panicked")));
        let Err(error) = result else {
            return jobs::Outcome::Committed;
        };
        let permanent = error.is::<super::inference::OversizedText>()
            || matches!(
                error.downcast_ref::<MediaError>(),
                Some(
                    MediaError::InvalidInput
                        | MediaError::TooLarge { .. }
                        | MediaError::Unsupported
                )
            )
            || matches!(
                error.downcast_ref::<ModelError>(),
                Some(ModelError::ContextLimit(_) | ModelError::Invalid(_))
            );
        let reason = jobs::diagnostic(&error);
        let backoff = match attempt.number {
            1 => Duration::from_millis(250),
            2 => Duration::from_millis(500),
            _ => return jobs::settle(store, attempt, Some(reason)).await,
        };
        if permanent {
            return jobs::settle(store, attempt, Some(reason)).await;
        }
        if let Err(write) = store.retry(attempt, &reason, backoff).await {
            return jobs::settle(store, attempt, Some(jobs::diagnostic(&write))).await;
        }
        sleep(backoff).await;
        jobs::Outcome::Retry
    }
}
