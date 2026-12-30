//! Environment boundary for the resident process. Never format configuration values.

use anyhow::{Context, Result, bail, ensure};
use std::{env, num::NonZeroUsize, path::PathBuf, str::FromStr, time::Duration};
use tachikoma_mcp::{Chunking, Endpoint, EndpointError, Policy};
use tachikoma_models::{FullConfig, Precision};

pub struct Config {
    pub endpoint: Endpoint,
    pub database: String,
    pub assets: PathBuf,
    pub models: FullConfig,
    pub chunks: Chunking,
    pub policy: Policy,
}

fn setting<T: FromStr>(key: &str, default: &str) -> Result<T> {
    let value = match env::var(key) {
        Ok(value) => value,
        Err(env::VarError::NotPresent) => default.into(),
        Err(_) => bail!("{key} must be UTF-8"),
    };
    ensure!(!value.trim().is_empty(), "{key} is required");
    value.parse().map_err(|_| anyhow::anyhow!("Invalid {key}"))
}

fn directory(key: &str) -> Result<PathBuf> {
    let path: PathBuf = setting(key, "")?;
    ensure!(
        path.is_absolute() && path.is_dir(),
        "{key} requires an existing absolute directory"
    );
    Ok(path)
}

fn seconds(key: &str, default: &str) -> Result<Option<Duration>> {
    let value: u32 = setting(key, default)?;
    Ok((value != 0).then(|| Duration::from_secs(value.into())))
}

impl Config {
    pub fn read() -> Result<Self> {
        Ok(Self {
            endpoint: Endpoint::new(
                setting("TACHIKOMA_LISTEN", "127.0.0.1:8787")?,
                setting("TACHIKOMA_PATH", "/mcp")?,
            )
            .map_err(|error| {
                let key = match error {
                    EndpointError::Listen => "TACHIKOMA_LISTEN",
                    EndpointError::Path => "TACHIKOMA_PATH",
                };
                anyhow::anyhow!("Invalid {key}, {error}")
            })?,
            database: setting("TACHIKOMA_DATABASE", "")?,
            assets: directory("TACHIKOMA_ASSETS")?,
            models: FullConfig {
                embed: directory("TACHIKOMA_EMBED")?,
                rerank: directory("TACHIKOMA_RERANK")?,
                instruct: directory("TACHIKOMA_INSTRUCT")?,
                model_id: setting("TACHIKOMA_MODEL_ID", "")?,
                precision: match setting::<String>("TACHIKOMA_PRECISION", "bf16")?.as_str() {
                    "bf16" => Precision::Bf16,
                    "fp32" => Precision::Fp32,
                    _ => bail!("TACHIKOMA_PRECISION must be bf16 or fp32"),
                },
                memory_bytes: setting("TACHIKOMA_MEMORY_BYTES", "23622320128")?,
                workspace_bytes: setting("TACHIKOMA_WORKSPACE_BYTES", "4294967296")?,
                queue_capacity: setting("TACHIKOMA_QUEUE_CAPACITY", "4")?,
                image_tokens: setting("TACHIKOMA_IMAGE_TOKENS", "280")?,
                max_new_tokens: setting("TACHIKOMA_MAX_NEW_TOKENS", "256")?,
                rerank_tokens: setting("TACHIKOMA_RERANK_TOKENS", "8192")?,
            },
            chunks: Chunking::new(
                setting("TACHIKOMA_PARENT", "4096")?,
                setting("TACHIKOMA_CHILD", "768")?,
                setting("TACHIKOMA_OVERLAP", "64")?,
            )
            .context("Require TACHIKOMA_PARENT > TACHIKOMA_CHILD > TACHIKOMA_OVERLAP")?,
            policy: Policy {
                count: NonZeroUsize::new(setting("TACHIKOMA_SUMMARY_COUNT", "32")?),
                tokens: NonZeroUsize::new(setting("TACHIKOMA_SUMMARY_TOKENS", "4096")?),
                idle: seconds("TACHIKOMA_IDLE_SECONDS", "300")?,
                pre_expiry: seconds("TACHIKOMA_PRE_EXPIRY_SECONDS", "60")?,
                max_batches: setting("TACHIKOMA_MAX_BATCHES", "2")?,
            },
        })
    }
}
