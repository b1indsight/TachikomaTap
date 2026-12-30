//! One shared, local Streamable HTTP server for trusted clients.
mod config;

use anyhow::{Context, Result};
use config::Config;
use std::{process::ExitCode, sync::Arc, time::Duration};
use tachikoma_mcp::{BindError, Daemon, LocalMedia};
use tachikoma_models::FullModels;
use tokio::signal::unix::{SignalKind, signal};

async fn start(config: Config) -> Result<Daemon> {
    let endpoint = config.endpoint.bind()?;
    let media = tokio::task::spawn_blocking(move || {
        let media = LocalMedia::open(config.assets, Default::default())
            .context("Cannot open TACHIKOMA_ASSETS")?;
        media
            .check_writable()
            .context("TACHIKOMA_ASSETS must be writable")?;
        Ok::<_, anyhow::Error>(media)
    })
    .await
    .context("Asset startup worker failed")??;
    let models = FullModels::load(config.models).await.context(
        "Local model startup failed (packages, Python environment or inference budgets)",
    )?;
    Daemon::production_on(
        endpoint,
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
            // Reserve 98 for listener collisions so launchers can distinguish
            // them from database, model or other startup failures.
            if error
                .downcast_ref::<BindError>()
                .is_some_and(|bind| bind.0.kind() == std::io::ErrorKind::AddrInUse)
            {
                ExitCode::from(98)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}
