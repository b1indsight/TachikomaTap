//! Keep ownership of failed work until its durable receipt is terminal.
use std::time::Duration;
use tachikoma_core::{FailureUpdate, LongTermStore};
use uuid::Uuid;

pub enum Outcome {
    Committed,
    Failed,
}

/// A write error can mean a lost COMMIT response. The conditional failure
/// update preserves success and deletion. Check unconfirmed outcomes,
/// retaining the claim through lock timeouts without rerunning inference.
/// Shutdown can interrupt the wait and transfers cleanup to the backend owner.
pub async fn settle(store: &dyn LongTermStore, id: Uuid, reason: String) -> Outcome {
    let mut delay = Duration::from_millis(100);
    loop {
        match store.fail(id, &reason).await {
            Ok(FailureUpdate::Failed) => return Outcome::Failed,
            Ok(FailureUpdate::Unchanged) => {}
            Err(write) => eprintln!("Cannot finalize {id}: {write:#}"),
        }
        match store.status(id).await {
            Ok(job) if job.status == "succeeded" => return Outcome::Committed,
            Ok(job) if job.status == "failed" => return Outcome::Failed,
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
