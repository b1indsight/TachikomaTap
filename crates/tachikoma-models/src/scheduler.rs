//! One resident model set, one execution slot. Admission never waits for inference.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex},
    thread,
};
use tachikoma_core::models::{BlockingCalls, ModelError};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};

/// Only runtime operations select a dispatch class.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Priority {
    Interactive,
    Save,
    Background,
}

type Job<M> = Box<dyn FnOnce(&M) + Send>;

struct Pending<M> {
    queue: Vec<(Priority, u64, Job<M>)>,
    next: u64,
    handles: usize,
    // Held by the native thread through destruction of weights and release
    // of the process-wide residence permit.
    closing: Option<tokio::sync::watch::Receiver<()>>,
}

struct Shared<M> {
    pending: Mutex<Pending<M>>,
    ready: Condvar,
}

pub(crate) struct Scheduler<M> {
    shared: Arc<Shared<M>>,
    calls: BlockingCalls,
    capacity: usize,
    payloads: Arc<Semaphore>,
}

/// One reservation covers all inputs, intermediate results and unread replies.
/// A mutable borrow allows only one queued job per reservation.
pub(crate) struct Admission<'a, M> {
    scheduler: &'a Scheduler<M>,
    payload: Arc<OwnedSemaphorePermit>,
    priority: Priority,
}

/// Removing cancelled requests also releases their captured media immediately.
/// A dispatched request owns the slot until the blocking operation returns.
struct Ticket<'a, M>(&'a Shared<M>, u64);

impl<M> Drop for Ticket<'_, M> {
    fn drop(&mut self) {
        self.0
            .pending
            .lock()
            .unwrap()
            .queue
            .retain(|(_, id, _)| *id != self.1);
    }
}

impl<M: 'static> Scheduler<M> {
    /// Initialize and destroy the resident models on their owning thread.
    pub async fn start(
        capacity: usize,
        residence: &Arc<Semaphore>,
        load: impl FnOnce() -> Result<M, ModelError> + Send + 'static,
    ) -> Result<Self, ModelError> {
        let slot = residence
            .clone()
            .try_acquire_owned()
            .map_err(|_| ModelError::Busy)?;
        let shared = Arc::new(Shared {
            pending: Mutex::new(Pending {
                queue: vec![],
                next: 0,
                handles: 1,
                closing: None,
            }),
            ready: Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let (started, status) = oneshot::channel();
        thread::Builder::new()
            .name("local-inference".into())
            .spawn(move || {
                // This guard must outlive both initialization and model destruction,
                // even when the startup receiver disappears mid-load.
                let residence = slot;
                let models = match load() {
                    Ok(models) => models,
                    Err(error) => {
                        drop(residence);
                        let _ = started.send(Err(error));
                        return;
                    }
                };
                if started.send(Ok(())).is_err() {
                    return;
                }
                loop {
                    let job = {
                        let mut pending = worker.pending.lock().unwrap();
                        while pending.queue.is_empty() && pending.closing.is_none() {
                            pending = worker.ready.wait(pending).unwrap();
                        }
                        if pending.closing.is_some() {
                            return;
                        }
                        pending.queue.remove(0).2
                    };
                    // A panicking job drops its reply channel. Keep the slot usable.
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&models)));
                }
            })
            .map_err(|error| ModelError::Load(error.to_string()))?;
        let scheduler = Self {
            calls: BlockingCalls::default(),
            shared,
            capacity,
            payloads: Arc::new(Semaphore::new(capacity + 1)),
        };
        status.await.map_err(|_| ModelError::Worker)??;
        Ok(scheduler)
    }

    /// Track this client's submissions independently on the same queue.
    pub fn tracked(&self, calls: BlockingCalls) -> Self {
        self.shared.pending.lock().unwrap().handles += 1;
        Self {
            shared: self.shared.clone(),
            capacity: self.capacity,
            payloads: self.payloads.clone(),
            calls,
        }
    }

    pub fn admit(&self, priority: Priority) -> Result<Admission<'_, M>, ModelError> {
        let permit = self
            .payloads
            .clone()
            .try_acquire_owned()
            .map_err(|_| ModelError::Busy)?;
        Ok(Admission {
            scheduler: self,
            priority,
            payload: Arc::new(permit),
        })
    }

    pub async fn run<T: Send + 'static>(
        &self,
        priority: Priority,
        work: impl FnOnce(&M) -> Result<T, ModelError> + Send + 'static,
    ) -> Result<T, ModelError> {
        self.admit(priority)?.run(work).await
    }
}

impl<M> Admission<'_, M> {
    pub async fn run<T: Send + 'static>(
        &mut self,
        work: impl FnOnce(&M) -> Result<T, ModelError> + Send + 'static,
    ) -> Result<T, ModelError> {
        let priority = self.priority;
        let shared = &self.scheduler.shared;
        // Keep the permit with the job and its reply even if the caller drops
        // its admission while a native operation is still running.
        let payload = self.payload.clone();
        let activity = self.scheduler.calls.track();
        let (tx, rx) = oneshot::channel();
        let _ticket = {
            let mut pending = shared.pending.lock().unwrap();
            if pending.queue.len() >= self.scheduler.capacity {
                return Err(ModelError::Busy);
            }
            let id = pending.next;
            pending.next += 1;
            let position = pending
                .queue
                .partition_point(|(level, ..)| *level <= priority);
            pending.queue.insert(
                position,
                (
                    priority,
                    id,
                    Box::new(move |models| {
                        let _activity = activity;
                        let _ = tx.send((work(models), payload));
                    }),
                ),
            );
            shared.ready.notify_one();
            Ticket(shared, id)
        };
        let (result, _payload) = rx.await.map_err(|_| ModelError::Worker)?;
        result
    }
}

impl<M> Drop for Scheduler<M> {
    fn drop(&mut self) {
        let mut pending = self.shared.pending.lock().unwrap();
        pending.handles -= 1;
        if pending.handles == 0 {
            pending.closing = Some(self.calls.track());
            self.shared.ready.notify_one();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Priority::*;
    use std::{
        sync::mpsc,
        task::{Context, Waker},
    };

    #[tokio::test]
    async fn cancelled_load_keeps_residence_until_teardown_and_failure_releases_it() {
        struct Model(Arc<tokio::sync::Notify>, mpsc::Receiver<()>);
        impl Drop for Model {
            fn drop(&mut self) {
                self.0.notify_one();
                self.1.recv().unwrap();
            }
        }
        let slot = Arc::new(Semaphore::new(1));
        let (loading, started) = oneshot::channel();
        let (finish, wait) = mpsc::channel();
        let cleanup = Arc::new(tokio::sync::Notify::new());
        let dropping = cleanup.clone();
        let (release, hold) = mpsc::channel();
        let mut startup = Box::pin(Scheduler::start(1, &slot, move || {
            loading.send(()).unwrap();
            wait.recv().unwrap();
            Ok(Model(dropping, hold))
        }));
        assert!(
            startup
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop()))
                .is_pending()
        );
        started.await.unwrap();
        drop(startup);
        let retry = || Scheduler::start(1, &slot, || Ok(()));
        assert!(matches!(retry().await, Err(ModelError::Busy)));
        finish.send(()).unwrap();
        cleanup.notified().await;
        assert!(matches!(retry().await, Err(ModelError::Busy)));
        release.send(()).unwrap();
        drop(slot.acquire().await.unwrap());
        let failed =
            Scheduler::<()>::start(1, &slot, || Err(ModelError::Load("partial".into()))).await;
        assert!(matches!(failed, Err(ModelError::Load(_))));
        let queue = retry().await.unwrap();
        assert!(matches!(retry().await, Err(ModelError::Busy)));
        drop(queue);
        drop(slot.acquire().await.unwrap());
    }

    #[tokio::test]
    async fn enqueue_failure_returns_an_already_acquired_reservation() {
        // A zero-length test queue forces the enqueue failure independently
        // of worker timing, after admission has committed its payload slot.
        let queue = Scheduler::start(0, &Arc::new(Semaphore::new(1)), || Ok(()))
            .await
            .unwrap();
        assert!(matches!(
            queue.run(Save, |_| Ok(())).await,
            Err(ModelError::Busy)
        ));
        assert_eq!(queue.payloads.available_permits(), 1);
    }

    #[tokio::test]
    async fn dispatches_queries_first_and_releases_cancelled_and_failed_slots() {
        let queue = Scheduler::start(4, &Arc::new(Semaphore::new(1)), || Ok(()))
            .await
            .unwrap();
        let (started, ready) = oneshot::channel();
        let (release, wait) = mpsc::channel();
        // Hold a real blocking call while the single-threaded reactor admits more work.
        let mut active = Box::pin(queue.run(Background, move |_| {
            started.send(thread::current().id()).unwrap();
            wait.recv().unwrap();
            Ok(())
        }));
        fn pending<T>(future: std::pin::Pin<&mut impl Future<Output = T>>) {
            assert!(
                future
                    .poll(&mut Context::from_waker(Waker::noop()))
                    .is_pending()
            );
        }
        pending(active.as_mut());
        assert_ne!(ready.await.unwrap(), thread::current().id());
        drop(active);
        assert_eq!(queue.payloads.available_permits(), 4);
        let order = Arc::new(Mutex::new(vec![]));
        let enqueue = |priority, label| {
            let order = order.clone();
            let mut future = Box::pin(queue.run(priority, move |_| {
                order.lock().unwrap().push(label);
                Ok(())
            }));
            pending(future.as_mut());
            future
        };
        let summary = enqueue(Background, "summary");
        let save = enqueue(Save, "save");
        let cancelled = enqueue(Save, "cancelled");
        let query = enqueue(Interactive, "query");
        assert!(matches!(
            queue.run(Interactive, |_| Ok(())).await,
            Err(ModelError::Busy)
        ));
        drop(cancelled);
        assert_eq!(queue.payloads.available_permits(), 1);
        let rerank = enqueue(Interactive, "rerank");
        release.send(()).unwrap();
        for job in [summary, save, query, rerank] {
            job.await.unwrap();
        }
        assert_eq!(
            *order.lock().unwrap(),
            ["query", "rerank", "save", "summary"]
        );
        assert!(matches!(
            queue
                .run(Save, |_| -> Result<(), ModelError> { panic!("job") })
                .await,
            Err(ModelError::Worker)
        ));
        assert_eq!(queue.run(Save, |_| Ok(42)).await.unwrap(), 42);
        assert_eq!(queue.payloads.available_permits(), 5);
    }

    #[tokio::test]
    async fn native_completion_outlives_cancellation_and_is_scoped_to_one_service() {
        use tokio::time::{Duration, timeout};
        let slot = Arc::new(Semaphore::new(1));
        let shared = Scheduler::start(2, &slot, || Ok(())).await.unwrap();
        let calls = BlockingCalls::default();
        let service = shared.tracked(calls.clone());
        let queued_calls = BlockingCalls::default();
        let other = shared.tracked(queued_calls.clone());
        let (signal, started) = oneshot::channel();
        let (resume, wait) = mpsc::channel();
        let mut active = Box::pin(service.run(Background, move |_| -> Result<(), ModelError> {
            signal.send(()).unwrap();
            wait.recv().unwrap();
            panic!("native failure");
        }));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(active.as_mut().poll(&mut cx).is_pending());
        started.await.unwrap();
        drop(active);
        drop(service);
        let mut queued = Box::pin(other.run(Interactive, |_| Ok(())));
        assert!(queued.as_mut().poll(&mut cx).is_pending());
        drop(queued);
        drop(other);
        timeout(Duration::from_secs(1), queued_calls.drained())
            .await
            .unwrap();
        assert!(
            timeout(Duration::from_millis(25), calls.drained())
                .await
                .is_err()
        );
        assert_eq!(slot.available_permits(), 0);
        resume.send(()).unwrap();
        timeout(Duration::from_secs(1), calls.drained())
            .await
            .unwrap();
        assert_eq!(shared.run(Save, |_| Ok(42)).await.unwrap(), 42);
        let final_calls = shared.calls.clone();
        drop(shared);
        timeout(Duration::from_secs(1), final_calls.drained())
            .await
            .unwrap();
        assert_eq!(slot.available_permits(), 1);
    }
}
