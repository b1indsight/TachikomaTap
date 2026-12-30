//! Keep ownership of failed work until its durable receipt is terminal.
use std::time::Duration;
use tachikoma_core::{Attempt, FailureUpdate, LongTermStore, Start};

pub enum Outcome {
    Committed,
    Failed,
    Retry,
}

/// PostgreSQL decides when a retry becomes eligible, even if the local
/// monotonic timer fires early.
pub async fn begin(store: &dyn LongTermStore, attempt: Attempt) -> anyhow::Result<bool> {
    loop {
        match store.begin(attempt).await? {
            Start::Started => return Ok(true),
            Start::Inactive => return Ok(false),
            Start::Wait(delay) => tokio::time::sleep(delay).await,
        }
    }
}

/// A write error can mean a lost COMMIT response. The conditional failure
/// update preserves success and deletion. Check unconfirmed outcomes,
/// retaining the claim through lock timeouts without rerunning inference.
/// Shutdown can interrupt the wait and transfers cleanup to the backend owner.
pub async fn settle(
    store: &dyn LongTermStore,
    attempt: Attempt,
    reason: Option<String>,
) -> Outcome {
    let id = attempt.job_id;
    let mut delay = Duration::from_millis(100);
    loop {
        if let Some(reason) = &reason {
            match store.fail(attempt, reason).await {
                Ok(FailureUpdate::Failed) => return Outcome::Failed,
                Ok(FailureUpdate::Unchanged) => {}
                Err(write) => eprintln!("Cannot finalize {id}: {write:#}"),
            }
        }
        match store.status(id).await {
            Ok(job) if job.status == "succeeded" => return Outcome::Committed,
            Ok(job) if job.status == "failed" => return Outcome::Failed,
            // The retry write may have committed despite a transport error.
            Ok(job)
                if reason.is_some()
                    && job.status == "retry_pending"
                    && job.attempt_count == attempt.number =>
            {
                return Outcome::Retry;
            }
            Ok(_) => {}
            Err(read) => eprintln!("Cannot read receipt {id}: {read:#}"),
        }
        tokio::time::sleep(delay).await;
        delay = (delay * 2).min(Duration::from_secs(5));
    }
}

pub fn diagnostic(error: &anyhow::Error) -> String {
    format!("{error:#}")
        .chars()
        .filter(|&c| c != '\0')
        .take(512)
        .collect()
}
