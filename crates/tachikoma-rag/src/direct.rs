//! One owner for direct reservation, ordered ingestion and bounded reconciliation.
use super::{Chunking, Inference, MemoryError, ingest, jobs};
use futures_util::{FutureExt, StreamExt, stream};
use std::{panic::AssertUnwindSafe, sync::Arc};
use tachikoma_core::{
    Attempt, Job, LongTermStore, consolidation::RejectedSource, models::BlockingCalls,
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

    /// Reject saturation before starting any blocking work. Holding an
    /// admission keeps both stages of the worker alive until handoff.
    pub(super) fn admit(&self) -> Result<Admission, MemoryError> {
        let slot = self
            .writes
            .clone()
            .try_reserve_owned()
            .map_err(MemoryError::admission)?;
        Ok(Admission {
            slot,
            reservations: self.reservations.clone(),
        })
    }
}

/// The only way to request a reservation is to surrender a write slot.
pub(super) struct Admission {
    slot: mpsc::OwnedPermit<Work>,
    reservations: mpsc::Sender<Reservation>,
}

impl Admission {
    /// Cancellation must leave the admission and shutdown guard with
    /// the underlying work until it exits, including file publication.
    pub(super) async fn blocking<T: Send + 'static>(
        self,
        calls: &BlockingCalls,
        work: impl FnOnce() -> Result<T, MemoryError> + Send + 'static,
    ) -> Result<(Self, T), MemoryError> {
        let guard = calls.track();
        tokio::task::spawn_blocking(move || {
            let _guard = guard;
            Ok((self, work()?))
        })
        .await
        // A JoinError can carry the adapter's panic payload.
        .map_err(|_| MemoryError::Store(anyhow::anyhow!("Document preparation worker failed")))?
    }

    /// After this handoff the worker finishes even if the reply is dropped.
    pub(super) async fn submit(self, document: ingest::Document) -> Result<Job, MemoryError> {
        let (reply, receipt) = oneshot::channel();
        self.reservations
            .try_send(Reservation {
                document,
                slot: self.slot,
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
    let (reservations, mut pending) = mpsc::channel(1);
    let queue = Queue {
        writes,
        reservations,
    };
    let admission = queue.admit().ok().unwrap();
    let (started, running) = oneshot::channel();
    let (resume, paused) = std::sync::mpsc::channel();
    let worker_calls = calls.clone();
    let request = tokio::spawn(async move {
        admission
            .blocking(&worker_calls, move || {
                started.send(()).unwrap();
                paused.recv_timeout(Duration::from_secs(5)).unwrap();
                Ok(())
            })
            .await
    });
    running.await.unwrap();
    request.abort();
    assert!(matches!(request.await, Err(e) if e.is_cancelled()));
    assert!(matches!(queue.admit(), Err(MemoryError::Saturated)));
    assert!(
        timeout(Duration::from_millis(20), calls.drained())
            .await
            .is_err()
    );
    drop(queue);
    assert!(matches!(
        pending.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    resume.send(()).unwrap();
    timeout(Duration::from_secs(2), calls.drained())
        .await
        .unwrap();
    assert!(
        timeout(Duration::from_secs(2), pending.recv())
            .await
            .unwrap()
            .is_none()
    );
}
