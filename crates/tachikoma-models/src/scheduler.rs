//! One resident model set, one execution slot. Admission never waits for inference.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Condvar, Mutex},
    thread,
};
use tachikoma_core::models::{ModelError, Priority};
use tokio::sync::oneshot;

type Job<M> = Box<dyn FnOnce(&M) + Send>;

struct Pending<M> {
    queue: Vec<(Priority, u64, Job<M>)>,
    next: u64,
    closed: bool,
}

struct Shared<M> {
    pending: Mutex<Pending<M>>,
    ready: Condvar,
}

pub(crate) struct Scheduler<M> {
    shared: Arc<Shared<M>>,
    capacity: usize,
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
        load: impl FnOnce() -> Result<M, ModelError> + Send + 'static,
    ) -> Result<Self, ModelError> {
        let shared = Arc::new(Shared {
            pending: Mutex::new(Pending {
                queue: vec![],
                next: 0,
                closed: false,
            }),
            ready: Condvar::new(),
        });
        let worker = Arc::clone(&shared);
        let (started, status) = oneshot::channel();
        thread::Builder::new()
            .name("local-inference".into())
            .spawn(move || {
                let models = match load() {
                    Ok(models) => models,
                    Err(error) => {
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
                        while pending.queue.is_empty() && !pending.closed {
                            pending = worker.ready.wait(pending).unwrap();
                        }
                        if pending.closed {
                            return;
                        }
                        pending.queue.remove(0).2
                    };
                    // A panicking job drops its reply channel. Keep the slot usable.
                    let _ = catch_unwind(AssertUnwindSafe(|| job(&models)));
                }
            })
            .map_err(|error| ModelError::Load(error.to_string()))?;
        let scheduler = Self { shared, capacity };
        status.await.map_err(|_| ModelError::Worker)??;
        Ok(scheduler)
    }

    pub async fn run<T: Send + 'static>(
        &self,
        priority: Priority,
        work: impl FnOnce(&M) -> Result<T, ModelError> + Send + 'static,
    ) -> Result<T, ModelError> {
        let (tx, rx) = oneshot::channel();
        let _ticket = {
            let mut pending = self.shared.pending.lock().unwrap();
            if pending.queue.len() >= self.capacity {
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
                        let _ = tx.send(work(models));
                    }),
                ),
            );
            self.shared.ready.notify_one();
            Ticket(&self.shared, id)
        };
        rx.await.map_err(|_| ModelError::Worker)?
    }
}

impl<M> Drop for Scheduler<M> {
    fn drop(&mut self) {
        self.shared.pending.lock().unwrap().closed = true;
        self.shared.ready.notify_one();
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
    async fn dispatches_queries_first_and_releases_cancelled_and_failed_slots() {
        let queue = Scheduler::start(4, || Ok(())).await.unwrap();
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
    }
}
