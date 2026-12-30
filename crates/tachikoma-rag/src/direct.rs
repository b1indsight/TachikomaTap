//! One owner for direct reservation, ordered ingestion and bounded reconciliation.
use super::{Chunking, Inference, MemoryError, ingest, jobs};
use futures_util::{FutureExt, StreamExt, stream};
use std::{panic::AssertUnwindSafe, sync::Arc};
use tachikoma_core::{
    Attempt, Job, LongTermStore, Save, consolidation::RejectedSource, media::ValidatedBatch,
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

    pub async fn save(
        &self,
        request: Save,
        batch: Option<Box<dyn ValidatedBatch>>,
    ) -> Result<Job, MemoryError> {
        // Every reservation owns a write slot before it reaches the database.
        let slot = self
            .writes
            .clone()
            .try_reserve_owned()
            .map_err(MemoryError::admission)?;
        // Admission cannot strand files on queue saturation. The adapter checks
        // the whole batch against model limits before writing any original.
        let originals = match batch {
            Some(batch) => batch
                .publish_documents()
                .await
                .map_err(MemoryError::Media)?,
            None => vec![],
        };
        let document = ingest::Document { request, originals };
        let (reply, receipt) = oneshot::channel();
        self.reservations
            .try_send(Reservation {
                document,
                slot,
                reply,
            })
            .map_err(MemoryError::admission)?;
        receipt.await.map_err(|e| MemoryError::Store(e.into()))?
    }
}
