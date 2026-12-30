//! One owner for direct reservation, ordered ingestion and bounded reconciliation.
use super::{Chunking, Inference, MemoryError, ingest, jobs};
use futures_util::{FutureExt, StreamExt, stream};
use std::{panic::AssertUnwindSafe, sync::Arc};
use tachikoma_core::{
    Attempt, Job, LongTermStore, Save, consolidation::RejectedSource, models::BlockingCalls,
    models::DocumentSource,
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinHandle,
};
use uuid::Uuid;

const CAPACITY: usize = 16;
type Work = (Uuid, ingest::Document);
struct Reservation {
    document: ingest::Document,
    slot: mpsc::OwnedPermit<Work>,
    reply: oneshot::Sender<Result<Job, MemoryError>>,
}

pub(super) struct Queue {
    reservations: mpsc::Sender<Reservation>,
    writes: mpsc::Sender<Work>,
}

impl Queue {
    pub fn start(
        store: Arc<dyn LongTermStore>,
        encoder: Option<Inference>,
        chunking: Chunking,
    ) -> (Self, JoinHandle<()>) {
        let (reservations, mut pending) = mpsc::channel::<Reservation>(CAPACITY);
        let (writes, mut work) = mpsc::channel::<Work>(CAPACITY);
        let (failed, mut failures) = mpsc::channel::<(Attempt, String)>(1);
        let worker = tokio::spawn(async move {
            let reserve = async {
                while let Some(Reservation {
                    document,
                    slot,
                    reply,
                }) = pending.recv().await
                {
                    let result = match store.enqueue(&document.request).await {
                        Ok(job) => {
                            slot.send((job.job_id, document));
                            Ok(job)
                        }
                        Err(error) => Err(match error.downcast_ref::<RejectedSource>() {
                            Some(reason) => MemoryError::InvalidInput(reason.0),
                            None => MemoryError::Store(error),
                        }),
                    };
                    let _ = reply.send(result);
                }
            };
            let write = async {
                while let Some((id, request)) = work.recv().await {
                    let attempt = Attempt::first(id);
                    let result = AssertUnwindSafe(async {
                        if !jobs::begin(store.as_ref(), attempt).await? {
                            return Ok(());
                        }
                        ingest::ingest(
                            store.as_ref(),
                            encoder.as_ref(),
                            attempt,
                            request,
                            chunking,
                            DocumentSource::DirectSave,
                        )
                        .await
                    })
                    .catch_unwind()
                    .await
                    .unwrap_or_else(|_| Err(anyhow::anyhow!("Direct ingestion panicked")));
                    if let Err(error) = result {
                        let _ = failed.send((attempt, jobs::diagnostic(&error))).await;
                    }
                }
                drop(failed);
            };
            let reconcile = async {
                let mut active = stream::FuturesUnordered::new();
                loop {
                    tokio::select! {
                        _ = active.next(), if !active.is_empty() => {},
                        job = failures.recv(), if active.len() < CAPACITY => {
                            let Some((attempt, reason)) = job else { break };
                            active.push(jobs::settle(store.as_ref(), attempt, Some(reason)));
                        }
                    }
                }
                while active.next().await.is_some() {}
            };
            // Dropping this worker drops all three futures, including a
            // reservation whose HTTP caller disappeared before the reply.
            tokio::select! {
                biased;
                _ = store.owner_lost() => {}
                _ = async { tokio::join!(reserve, write, reconcile); } => {}
            }
        });
        (
            Self {
                reservations,
                writes,
            },
            worker,
        )
    }
}

/// Keep the slot and shutdown guard inside the blocking task. Aborting the
/// HTTP future cannot return either while a layout is still being built.
async fn preflight<T: Send + 'static>(
    calls: &BlockingCalls,
    slot: mpsc::OwnedPermit<Work>,
    check: impl FnOnce() -> Result<T, MemoryError> + Send + 'static,
) -> Result<(mpsc::OwnedPermit<Work>, T), MemoryError> {
    let guard = calls.track();
    tokio::task::spawn_blocking(move || {
        let _guard = guard;
        Ok((slot, check()?))
    })
    .await
    .map_err(|error| MemoryError::Inference(error.into()))?
}

impl super::Memory {
    /// Hold one writer slot from admission through durable reservation.
    pub async fn save(&self, mut request: Save) -> Result<Job, MemoryError> {
        super::validation::document(&request)?;
        let slot = self
            .queue
            .writes
            .clone()
            .try_reserve_owned()
            .map_err(MemoryError::admission)?;
        let (slot, request, batch) = if request.attachments.is_empty() {
            (slot, request, None)
        } else {
            let Some(Inference::Runtime(_, Some(media))) = self.models.as_ref() else {
                return Err(MemoryError::InvalidInput(
                    "Attachments require a full local runtime",
                ));
            };
            let batch = media
                .validate_model(&request.namespace, std::mem::take(&mut request.attachments))
                .await
                .map_err(MemoryError::Media)?;
            let config = self.chunking;
            let (slot, (request, batch)) = preflight(&self.preflights, slot, move || {
                batch.check_documents().map_err(MemoryError::Media)?;
                ingest::preflight(&request, config, batch.originals().len()).map_err(|error| {
                    // Expose only literal layout diagnostics, never input or adapter data.
                    MemoryError::InvalidInput(
                        error
                            .downcast_ref::<&'static str>()
                            .copied()
                            .unwrap_or("Invalid document layout"),
                    )
                })?;
                Ok((request, batch))
            })
            .await?;
            (slot, request, Some(batch))
        };

        // The database clock can differ from this process's. Preserve the
        // text-only default-start contract, which checks at commit.
        if let Some(end) = request.valid_until
            && (batch.is_some() || request.valid_from.is_some())
            && !self
                .store
                .valid_interval(request.valid_from, end)
                .await
                .map_err(MemoryError::Store)?
        {
            return Err(MemoryError::InvalidInput("Invalid validity interval"));
        }
        let originals = match batch {
            Some(batch) => batch
                .publish_documents()
                .await
                .map_err(MemoryError::Media)?,
            None => vec![],
        };
        let document = ingest::Document { request, originals };
        let (reply, receipt) = oneshot::channel();
        self.queue
            .reservations
            .try_send(Reservation {
                document,
                slot,
                reply,
            })
            .map_err(MemoryError::admission)?;
        receipt.await.map_err(|e| MemoryError::Store(e.into()))?
    }
}

#[tokio::test]
async fn cancelled_layout_stays_admitted_until_it_exits() {
    use tokio::time::{Duration, timeout};
    let calls = BlockingCalls::default();
    let (writes, _reader) = mpsc::channel(1);
    let slot = writes.clone().try_reserve_owned().unwrap();
    let (started, running) = oneshot::channel();
    let (resume, paused) = std::sync::mpsc::channel();
    let worker_calls = calls.clone();
    let request = tokio::spawn(async move {
        preflight(&worker_calls, slot, move || {
            started.send(()).unwrap();
            paused.recv_timeout(Duration::from_secs(5)).unwrap();
            Ok(())
        })
        .await
    });
    running.await.unwrap();
    request.abort();
    assert!(matches!(request.await, Err(e) if e.is_cancelled()));
    assert!(matches!(
        writes.try_reserve(),
        Err(mpsc::error::TrySendError::Full(_))
    ));
    assert!(
        timeout(Duration::from_millis(20), calls.drained())
            .await
            .is_err()
    );
    resume.send(()).unwrap();
    timeout(Duration::from_secs(2), calls.drained())
        .await
        .unwrap();
    timeout(Duration::from_secs(2), writes.reserve())
        .await
        .unwrap()
        .unwrap();
}
