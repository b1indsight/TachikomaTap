//! MCP calls used by the two readers. No storage or ranking code lives here.

use crate::corpus::Passage;
use anyhow::{Context, Result, bail, ensure};
use rmcp::{
    RoleClient, ServiceExt, model::CallToolRequestParams, service::RunningService,
    transport::StreamableHttpClientTransport,
};
use serde_json::{Value, json};
use std::time::Duration;
use tokio::time::{sleep, timeout};

pub struct Client(RunningService<RoleClient, ()>);

impl Client {
    pub async fn connect(url: &str) -> Result<Self> {
        Ok(Self(
            ().serve(StreamableHttpClientTransport::from_uri(url))
                .await?,
        ))
    }

    pub async fn close(self) -> Result<()> {
        self.0.cancel().await?;
        Ok(())
    }

    async fn exchange(&self, name: &'static str, args: Value) -> Result<(bool, Value)> {
        let request =
            CallToolRequestParams::new(name).with_arguments(serde_json::from_value(args)?);
        let response = self.0.call_tool(request).await?;
        let data = response
            .structured_content
            .with_context(|| format!("{name}: {:?}", response.content))?;
        Ok((response.is_error.unwrap_or(false), data))
    }

    pub async fn call(&self, name: &'static str, args: Value) -> Result<Value> {
        let (error, data) = self.exchange(name, args).await?;
        ensure!(!error, "{name} failed: {data}");
        Ok(data)
    }

    pub async fn rejection(&self, name: &'static str, args: Value) -> Result<Value> {
        let (error, data) = self.exchange(name, args).await?;
        ensure!(error, "Expected {name} to reject the request: {data}");
        Ok(data)
    }

    pub async fn sync(&self, session: &str, cursor: u64) -> Result<Value> {
        self.call("blackboard_sync", json!({
            "namespace": "shakespeare", "session_id": session, "since_cursor": cursor, "limit": 10
        })).await
    }

    /// Wait for the committed passage before allowing the editor to search.
    pub async fn save(&self, passage: &Passage) -> Result<Value> {
        let status = self
            .save_document(json!({
                "namespace": "shakespeare", "source_id": passage.source, "agent_id": "reader",
                "title": format!("{} | Act {} Scene {}", passage.play, passage.act, passage.scene),
                "content": passage.text,
                "metadata": {"play": passage.play, "act": passage.act, "scene": passage.scene}
            }))
            .await?;
        Ok(status["document_id"].clone())
    }

    /// Follow the job receipt to a terminal state before any dependent read.
    pub async fn save_document(&self, request: Value) -> Result<Value> {
        let job = self.call("memory_save", request).await?;
        ensure!(
            job["status"] == "queued" && job["document_id"].is_string(),
            "Bad receipt: {job}"
        );
        timeout(Duration::from_secs(180), async {
            loop {
                let status = self
                    .call("memory_job_status", json!({"job_id": job["job_id"]}))
                    .await?;
                match status["status"].as_str() {
                    Some("succeeded") => {
                        ensure!(
                            status["document_id"] == job["document_id"],
                            "Wrong document: {status}"
                        );
                        return Ok(status);
                    }
                    Some("queued" | "running") => sleep(Duration::from_millis(10)).await,
                    _ => bail!("Ingestion failed: {status}"),
                }
            }
        })
        .await
        .with_context(|| format!("Timed out waiting for {job}"))?
    }
}
