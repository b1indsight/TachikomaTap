//! One shared, local Streamable HTTP server for trusted clients.
mod config;

use anyhow::{Context, Result};
use config::Config;
use std::{process::ExitCode, sync::Arc, time::Duration};
use tachikoma_mcp::{Daemon, LocalMedia};
use tachikoma_models::FullModels;
use tokio::signal::unix::{SignalKind, signal};

async fn start(config: Config) -> Result<Daemon> {
    let media = LocalMedia::open(&config.assets, Default::default())
        .context("Cannot open TACHIKOMA_ASSETS")?;
    tempfile::tempfile_in(&config.assets).context("TACHIKOMA_ASSETS must be writable")?;
    let models = FullModels::load(config.models).await.context(
        "Local model startup failed (packages, Python environment or inference budgets)",
    )?;
    Daemon::production_at(
        config.endpoint,
        &config.database,
        Arc::new(models),
        Arc::new(media),
        config.chunks,
        config.policy,
    )
    .await
}

async fn run() -> Result<()> {
    let config = Config::read()?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut terminate = signal(SignalKind::terminate())?;
    let shutdown = async {
        tokio::select! {
            _ = interrupt.recv() => (),
            _ = terminate.recv() => (),
        }
    };
    tokio::pin!(shutdown);
    let daemon = tokio::select! {
        _ = &mut shutdown => return Ok(()),
        daemon = start(config) => daemon?,
    };
    println!("Listening on {}", daemon.url);
    daemon.run_until(shutdown).await
}

fn main() -> ExitCode {
    let result = tokio::runtime::Runtime::new()
        .map_err(anyhow::Error::from)
        .and_then(|runtime| {
            let result = runtime.block_on(run());
            // A timed-out blocking call must not hold the process open on Runtime::drop.
            runtime.shutdown_timeout(Duration::from_secs(1));
            result
        });
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            // Only the outer stage is safe. Driver and Python causes may contain secrets.
            eprintln!("tachikoma-tap: {error}");
            ExitCode::FAILURE
        }
    }
}
