//! Loopback Streamable HTTP MCP server for the Shakespeare text demo.

use rmcp::{
    ServerHandler,
    handler::server::{router::tool::ToolRouter, wrapper::Parameters},
    model::{CallToolResult, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
    transport::streamable_http_server::{
        StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
    },
};
use serde_json::json;
use std::{sync::Arc, time::Duration};
use tachikoma_blackboard::Blackboard;
use tachikoma_core::{
    BlackboardError, BlackboardStore, Delete, JobRequest, MemoryDelete, Put, Query, Save,
    SyncRequest, TextModels,
};
pub use tachikoma_rag::Chunking;
use tachikoma_rag::{Memory, MemoryError};
use tachikoma_store_pg::PgStore;
use tokio::{net::TcpListener, sync::oneshot, task::JoinHandle};

#[derive(Clone)]
struct Tools {
    board: Arc<Blackboard>,
    memory: Arc<Memory>,
    tool_router: ToolRouter<Self>,
}

fn invalid(message: &str) -> CallToolResult {
    CallToolResult::structured_error(json!({"code": "INVALID_INPUT", "message": message}))
}

fn blackboard_error(error: BlackboardError) -> CallToolResult {
    match error {
        BlackboardError::Conflict { expected, actual } => CallToolResult::structured_error(json!({
            "code": "CONFLICT_VERSION_MISMATCH", "expected": expected, "actual": actual
        })),
        BlackboardError::InvalidTtl { max_seconds } => {
            invalid(&format!("ttl_seconds must be between 1 and {max_seconds}"))
        }
        BlackboardError::EntryTooLarge => invalid("Note exceeds blackboard capacity"),
        BlackboardError::SessionCapacity => CallToolResult::structured_error(json!({
            "code": "BLACKBOARD_SESSION_CAPACITY"
        })),
    }
}

fn blank(value: &str) -> bool {
    value.trim().is_empty()
}

fn memory_error(error: MemoryError) -> CallToolResult {
    CallToolResult::structured_error(match error {
        MemoryError::InvalidInput(reason) => return invalid(reason),
        MemoryError::InvalidRoute(reason) => {
            json!({"code": "INVALID_QUERY_ROUTING", "message": reason})
        }
        MemoryError::Inference(error) => {
            eprintln!("Query embedding failed: {error:#}");
            json!({"code": "INFERENCE_ERROR", "stage": "embedding"})
        }
        MemoryError::Saturated => json!({"code": "JOB_QUEUE_SATURATED"}),
        MemoryError::Store(error) => {
            eprintln!("Storage error: {error:#}");
            json!({"code": "STORAGE_ERROR"})
        }
    })
}

#[tool_router]
impl Tools {
    #[tool(description = "Create or conditionally update a live session note")]
    fn blackboard_put(&self, Parameters(request): Parameters<Put>) -> CallToolResult {
        if [
            &request.namespace,
            &request.session_id,
            &request.topic,
            &request.key,
            &request.agent_id,
            &request.content,
        ]
        .iter()
        .any(|s| blank(s))
            || request.tags.iter().any(|tag| blank(tag))
        {
            return invalid("Note fields and tags must be nonempty");
        }
        match self.board.put(request) {
            Ok(entry) => CallToolResult::structured(json!({
                "entry_id": entry.entry_id, "version": entry.version, "session_cursor": entry.session_cursor,
                "expires_at": entry.expires_at, "consolidation_scheduled": false
            })),
            Err(error) => blackboard_error(error),
        }
    }

    #[tool(description = "Delete a live note, optionally checking its version")]
    fn blackboard_delete(&self, Parameters(request): Parameters<Delete>) -> CallToolResult {
        if [
            &request.namespace,
            &request.session_id,
            &request.topic,
            &request.key,
        ]
        .iter()
        .any(|s| blank(s))
        {
            return invalid("Provide namespace, session_id, topic and key");
        }
        match self.board.delete(request) {
            Ok(result) => CallToolResult::structured(json!(result)),
            Err(error) => blackboard_error(error),
        }
    }

    #[tool(
        description = "Read live notes after a cursor matching the topic and all requested tags"
    )]
    fn blackboard_sync(&self, Parameters(request): Parameters<SyncRequest>) -> CallToolResult {
        if blank(&request.namespace)
            || blank(&request.session_id)
            || request.topic.as_deref().is_some_and(blank)
            || request.tags.iter().any(|tag| blank(tag))
        {
            return invalid("Session fields and filters must be nonempty");
        }
        CallToolResult::structured(json!(self.board.sync(request)))
    }

    #[tool(description = "Queue a text passage for durable storage")]
    async fn memory_save(&self, Parameters(request): Parameters<Save>) -> CallToolResult {
        if [
            &request.namespace,
            &request.source_id,
            &request.title,
            &request.agent_id,
            &request.content,
        ]
        .iter()
        .any(|s| s.trim().is_empty())
        {
            return invalid("Document fields must be nonempty");
        }
        match self.memory.save(request).await {
            Ok(job) => CallToolResult::structured(json!(job)),
            Err(error) => memory_error(error),
        }
    }

    #[tool(
        description = "Delete a durable document by namespace and either document_id or source_id"
    )]
    async fn memory_delete(&self, Parameters(request): Parameters<MemoryDelete>) -> CallToolResult {
        match self.memory.delete(request).await {
            Ok(counts) => CallToolResult::structured(json!(counts)),
            Err(error) => memory_error(error),
        }
    }

    #[tool(description = "Check a queued ingestion job")]
    async fn memory_job_status(
        &self,
        Parameters(request): Parameters<JobRequest>,
    ) -> CallToolResult {
        match self.memory.status(request.job_id).await {
            Ok(job) => {
                let mut result = json!(job);
                result["job_kind"] = json!("direct_ingest");
                CallToolResult::structured(result)
            }
            Err(error) => memory_error(error),
        }
    }

    #[tool(
        description = "Use lexical_bm25 or metadata_exact. With local models, long_term and both support vector, hybrid and reranking. Live notes require session_id. Metadata filters apply to documents."
    )]
    async fn memory_query(&self, Parameters(request): Parameters<Query>) -> CallToolResult {
        if request.namespace.trim().is_empty() || request.top_k == 0 {
            return invalid("Provide namespace and a positive top_k");
        }
        match self.memory.query(request).await {
            Ok(result) => CallToolResult::structured(json!({
                "formatted_context": result.formatted_context, "blocks": result.blocks, "trace": result.trace,
                "media_attachments": [], "degraded": !result.degradation_reasons.is_empty(),
                "degradation_reason": result.degradation_reasons.first(),
                "degradation_reasons": result.degradation_reasons
            })),
            Err(error) => memory_error(error),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Tools {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
    }
}

/// Keep expiry tied to the listener, including when the owner drops its stop sender.
async fn sweep_until_shutdown(mut shutdown: oneshot::Receiver<()>, mut sweep: impl FnMut()) {
    loop {
        tokio::select! {
            _ = &mut shutdown => break,
            _ = tokio::time::sleep(Duration::from_secs(30)) => sweep(),
        }
    }
}

/// One listener, blackboard and ingestion worker per daemon lifetime.
pub struct Daemon {
    pub url: String,
    stop: oneshot::Sender<()>,
    server: JoinHandle<std::io::Result<()>>,
    worker: JoinHandle<()>,
}

impl Daemon {
    /// Start on an available loopback port using a private PostgreSQL database.
    pub async fn start(database: &str) -> anyhow::Result<Self> {
        Self::with_models(database, None).await
    }

    /// Bind a daemon with an optional shared text runtime.
    pub async fn with_models(
        database: &str,
        models: Option<Arc<dyn TextModels>>,
    ) -> anyhow::Result<Self> {
        Self::serve(
            PgStore::connect(database).await?,
            models,
            Chunking::default(),
        )
        .await
    }

    /// Require native vector and BM25 indexes and the matching embedding checkpoint.
    pub async fn production(
        database: &str,
        models: Arc<dyn TextModels>,
        chunking: Chunking,
    ) -> anyhow::Result<Self> {
        let store = PgStore::production(database, models.model_id()).await?;
        Self::serve(store, Some(models), chunking).await
    }

    async fn serve(
        store: PgStore,
        models: Option<Arc<dyn TextModels>>,
        chunking: Chunking,
    ) -> anyhow::Result<Self> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/mcp", listener.local_addr()?);
        let board = Arc::new(Blackboard::default());
        let (memory, worker) =
            Memory::with_chunking(board.clone(), Arc::new(store), models, chunking);
        let tools = Tools {
            board: board.clone(),
            memory: Arc::new(memory),
            tool_router: Tools::tool_router(),
        };
        let service = StreamableHttpService::new(
            move || Ok(tools.clone()),
            Arc::new(LocalSessionManager::default()),
            StreamableHttpServerConfig::default()
                .with_legacy_session_mode(false)
                .with_json_response(true),
        );
        let app = axum::Router::new().route_service("/mcp", service);
        let (stop, shutdown) = oneshot::channel();
        let server = tokio::spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(sweep_until_shutdown(shutdown, move || {
                    board.sweep_expired()
                }))
                .await
        });
        Ok(Self {
            url,
            stop,
            server,
            worker,
        })
    }

    /// Close the listener and drain accepted writes before restarting.
    pub async fn stop(self) -> anyhow::Result<()> {
        let _ = self.stop.send(());
        self.server.await??;
        self.worker.await?;
        Ok(())
    }
}

#[tokio::test(start_paused = true)]
async fn idle_sweeps_repeat_until_listener_shutdown() {
    use tokio::time::{Instant, timeout};

    let (stop, shutdown) = oneshot::channel();
    let (ticks, mut observed) = tokio::sync::mpsc::unbounded_channel();
    let start = Instant::now();
    let task = tokio::spawn(sweep_until_shutdown(shutdown, move || {
        ticks.send(start.elapsed()).unwrap();
    }));
    for seconds in [30, 60] {
        let tick = timeout(Duration::from_secs(31), observed.recv())
            .await
            .unwrap();
        assert_eq!(tick, Some(Duration::from_secs(seconds)));
    }
    stop.send(()).unwrap();
    timeout(Duration::from_secs(1), task)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(observed.recv().await, None);
}
