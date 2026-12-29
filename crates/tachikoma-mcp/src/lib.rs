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
use std::sync::Arc;
use tachikoma_blackboard::Blackboard;
use tachikoma_core::{BlackboardStore, JobRequest, Put, Query, Save, SyncRequest, TextModels};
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

fn memory_error(error: MemoryError) -> CallToolResult {
    CallToolResult::structured_error(match error {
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
        .any(|s| s.trim().is_empty())
            || request.ttl_seconds == 0
        {
            return invalid("Note fields and TTL must be nonempty");
        }
        let expected = request.expected_version;
        match self.board.put(request) {
            Ok(entry) => CallToolResult::structured(json!({
                "entry_id": entry.entry_id, "version": entry.version, "session_cursor": entry.session_cursor,
                "expires_at": entry.expires_at, "consolidation_scheduled": false
            })),
            Err(actual) => CallToolResult::structured_error(json!({
                "code": "CONFLICT_VERSION_MISMATCH", "expected": expected, "actual": actual
            })),
        }
    }

    #[tool(description = "Read live notes changed since a session cursor")]
    fn blackboard_sync(&self, Parameters(request): Parameters<SyncRequest>) -> CallToolResult {
        if request.namespace.trim().is_empty() || request.session_id.trim().is_empty() {
            return invalid("Provide namespace and session_id");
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
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let url = format!("http://{}/mcp", listener.local_addr()?);
        let board = Arc::new(Blackboard::default());
        let store = Arc::new(PgStore::connect(database).await?);
        let (memory, worker) = Memory::start(board.clone(), store, models);
        let tools = Tools {
            board,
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
                .with_graceful_shutdown(async {
                    let _ = shutdown.await;
                })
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
