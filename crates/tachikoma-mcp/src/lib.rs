//! Loopback Streamable HTTP MCP server for dual-tier memory and the text demo.

#[cfg(test)]
mod endpoint_tests;
#[cfg(test)]
mod shutdown_tests;

use anyhow::Context;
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
use std::{net::SocketAddr, sync::Arc, time::Duration};
use tachikoma_blackboard::Blackboard;
pub use tachikoma_blackboard::Policy;
use tachikoma_core::media::{AttachmentInput, MediaError, MediaStore};
use tachikoma_core::{
    BlackboardError, BlackboardStore, Delete, JobRequest, LongTermStore, MemoryDelete, Put, Query,
    Save, SyncRequest, TextModels,
};
use tachikoma_core::{consolidation::Flush, media::ModelMedia, models::ModelRuntime};
pub use tachikoma_media::{LocalMedia, StorageLimits};
pub use tachikoma_rag::Chunking;
use tachikoma_rag::ConsolidationWorker;
use tachikoma_rag::{Memory, MemoryError};
use tachikoma_store_pg::PgStore;
use tokio::{
    net::TcpSocket,
    sync::{oneshot, watch},
    task::JoinHandle,
};

#[derive(Clone)]
struct Tools {
    board: Arc<Blackboard>,
    memory: Arc<Memory>,
    consolidation: Option<ConsolidationWorker>,
    media: Arc<dyn MediaStore>,
    tool_router: ToolRouter<Self>,
    shutdown: watch::Receiver<bool>,
}

#[derive(serde::Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
struct QueryRequest {
    #[serde(flatten)]
    request: Query,
    /// Inclusive minimum for long_term hybrid text with rerank enabled.
    min_rerank_score: Option<f64>,
}

fn invalid(message: &str) -> CallToolResult {
    CallToolResult::structured_error(json!({"code": "INVALID_INPUT", "message": message}))
}

fn media_error(error: MediaError) -> CallToolResult {
    CallToolResult::structured_error(match error {
        MediaError::InvalidInput => {
            return invalid("Supply either base64 or an existing local blob URI in this namespace");
        }
        MediaError::Unsupported => json!({"code":"UNSUPPORTED_MEDIA_FORMAT"}),
        MediaError::TooLarge { limit, max } => {
            json!({"code":"MEDIA_PAYLOAD_TOO_LARGE","limit":limit,"max":max})
        }
        MediaError::Storage => json!({"code":"STORAGE_ERROR"}),
        MediaError::Busy => json!({"code":"MEDIA_BUSY","retryable":true}),
    })
}

fn blackboard_error(error: BlackboardError) -> CallToolResult {
    match error {
        BlackboardError::Conflict { expected, actual } => CallToolResult::structured_error(json!({
            "code": "CONFLICT_VERSION_MISMATCH", "expected": expected, "actual": actual
        })),
        BlackboardError::InvalidTtl { max_seconds } => {
            invalid(&format!("ttl_seconds must be between 1 and {max_seconds}"))
        }
        BlackboardError::Media(error) => media_error(error),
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
        MemoryError::Media(error) => return media_error(error),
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
    #[tool(
        description = "Summarize pending revisions in this session, optionally restricted to exact topics"
    )]
    async fn blackboard_flush(&self, Parameters(request): Parameters<Flush>) -> CallToolResult {
        if blank(&request.namespace)
            || blank(&request.session_id)
            || request.topics.iter().flatten().any(|s| blank(s))
        {
            return invalid("Provide namespace, session and nonempty topic names");
        }
        let Some(worker) = &self.consolidation else {
            return CallToolResult::structured_error(json!({"code":"CONSOLIDATION_DISABLED"}));
        };
        match worker.flush(request).await {
            Ok(receipt) => CallToolResult::structured(json!(receipt)),
            Err(error) => memory_error(error),
        }
    }

    #[tool(description = "Create or conditionally update a live session note")]
    async fn blackboard_put(
        &self,
        Parameters(request): Parameters<Put<AttachmentInput>>,
    ) -> CallToolResult {
        let provenance = [
            &request.namespace,
            &request.session_id,
            &request.topic,
            &request.key,
            &request.agent_id,
        ];
        if provenance.iter().any(|s| blank(s))
            || blank(&request.content)
            || request.tags.iter().any(|tag| blank(tag))
        {
            return invalid("Note fields and tags must be nonempty");
        }
        if self.consolidation.is_some() && provenance.iter().any(|s| s.contains('\0')) {
            return invalid("NUL in summary provenance");
        }
        let Put {
            namespace,
            session_id,
            topic,
            key,
            agent_id,
            content,
            tags,
            expected_version,
            ttl_seconds,
            attachments,
        } = request;
        let mut note = Put {
            namespace,
            session_id,
            topic,
            key,
            agent_id,
            content,
            tags,
            expected_version,
            ttl_seconds,
            attachments: Vec::new(),
        };
        if !attachments.is_empty() {
            let batch = match self.media.validate(&note.namespace, attachments).await {
                Ok(batch) => batch,
                Err(error) => return media_error(error),
            };
            note.attachments = batch
                .originals()
                .iter()
                .map(|item| item.attachment.clone())
                .collect();
            if let Err(error) = self.board.preflight(&note) {
                return blackboard_error(error);
            }
            note.attachments = match batch.publish().await {
                Ok(published) => published,
                Err(error) => return media_error(error),
            };
        }
        match self.board.put_with_schedule(note) {
            Ok((entry, scheduled)) => CallToolResult::structured(json!({
                "entry_id": entry.entry_id, "version": entry.version, "session_cursor": entry.session_cursor,
                "expires_at": entry.expires_at, "consolidation_scheduled": scheduled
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

    #[tool(
        description = "Queue text and optional original images, WAV audio or Y4M video for durable storage"
    )]
    async fn memory_save(&self, Parameters(request): Parameters<Save>) -> CallToolResult {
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
            Ok(job) => CallToolResult::structured(json!(job)),
            Err(error) => memory_error(error),
        }
    }

    #[tool(
        description = "Use lexical_bm25 or metadata_exact. With local models, long_term and both support vector, hybrid and reranking. For image, audio, video or mixed queries provide query_attachments. Add query text or enable_query_captioning for text ranking. Live notes require session_id. Metadata filters apply to documents. For reranked long_term hybrid text, set min_rerank_score to withhold weak results. Use context only for evidence_status accepted. Insufficient means no evidence cleared the cutoff. Unavailable means inference degraded."
    )]
    async fn memory_query(&self, Parameters(request): Parameters<QueryRequest>) -> CallToolResult {
        match self
            .memory
            .query_with_evidence(request.request, request.min_rerank_score)
            .await
        {
            Ok((result, evidence)) => {
                let attachments: Vec<_> = result
                    .blocks
                    .iter()
                    .filter_map(|block| {
                        let p = block.provenance.as_ref()?;
                        let item = p.attachment.as_ref()?;
                        Some(json!({"doc_id":block.doc_id,"passage_id":block.passage_id,
                        "asset_id":p.asset_id,"modality":p.modality,
                        "mime_type":item.mime_type,"bytes":item.bytes,"uri":item.uri}))
                    })
                    .collect();
                let mut response = json!({
                    "formatted_context": result.formatted_context, "blocks": result.blocks, "trace": result.trace,
                    "media_attachments": attachments, "degraded": !result.degradation_reasons.is_empty(),
                    "degradation_reason": result.degradation_reasons.first(),
                    "degradation_reasons": result.degradation_reasons
                });
                if let Some(status) = evidence {
                    response["evidence_status"] = json!(status);
                }
                if let Some(reason) = result.rerank_skipped_reason {
                    response["rerank_skipped_reason"] = json!(reason);
                }
                CallToolResult::structured(response)
            }
            Err(error) => memory_error(error),
        }
    }
}

/// Only an explicit stop past its grace period cancels accepted work.
/// Dropping the sender closes the listener but lets active calls drain.
async fn forced_shutdown(mut signal: watch::Receiver<bool>) {
    if signal.wait_for(|closing| *closing).await.is_err() {
        std::future::pending::<()>().await;
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for Tools {
    // rmcp spawns handlers independently of the Axum connection. Cancelling
    // only the listener would leave their model futures and store alive.
    async fn call_tool(
        &self,
        request: rmcp::model::CallToolRequestParams,
        context: rmcp::service::RequestContext<rmcp::RoleServer>,
    ) -> Result<rmcp::model::CallToolResponse, rmcp::ErrorData> {
        let call = rmcp::handler::server::tool::ToolCallContext::new(self, request, context);
        tokio::select! {
            biased;
            () = forced_shutdown(self.shutdown.clone()) => Err(rmcp::ErrorData::internal_error("Daemon shutdown", None)),
            result = self.tool_router.call(call) => result,
        }
    }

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
    handlers: watch::Sender<bool>,
    blocking: tachikoma_core::models::BlockingCalls,
    server: JoinHandle<std::io::Result<()>>,
    workers: Vec<JoinHandle<()>>,
    abort_writer: tokio::task::AbortHandle,
    store: Arc<PgStore>,
    temporary: Option<Arc<tempfile::TempDir>>,
}

enum Mode {
    Text(Option<Arc<dyn TextModels>>, Option<Arc<dyn MediaStore>>),
    Runtime(Arc<dyn ModelRuntime>, Arc<dyn ModelMedia>, Policy),
}

/// A literal route on a local MCP listener. Embedded demos use an ephemeral port.
pub struct Endpoint {
    listen: SocketAddr,
    path: String,
}

/// Invalid configuration of a resident listener.
#[derive(Debug, thiserror::Error)]
pub enum EndpointError {
    #[error("expected 127.0.0.1 or [::1] with a nonzero port")]
    Listen,
    #[error("expected a literal absolute path such as /mcp")]
    Path,
}

/// Distinguish an occupied MCP port from errors opening other dependencies.
#[derive(Debug, thiserror::Error)]
#[error("Cannot bind MCP listener ({})", .0.kind())]
pub struct BindError(#[source] pub std::io::Error);

/// A bound loopback socket. Dropping it releases the reservation
/// even when initialization fails or the startup future is cancelled.
pub struct BoundEndpoint {
    socket: TcpSocket,
    path: String,
    #[cfg(target_os = "linux")]
    startup: Option<std::os::unix::net::UnixDatagram>,
}

/// Linux permits simultaneous reusable TCP binds before listen. Coordinate
/// our own launches in the same network namespace without a lock file.
#[cfg(target_os = "linux")]
fn startup_lock(addr: SocketAddr) -> std::io::Result<std::os::unix::net::UnixDatagram> {
    use std::os::{
        linux::net::SocketAddrExt,
        unix::net::{SocketAddr as UnixAddr, UnixDatagram},
    };

    // IPv6 scope and flow information don't distinguish loopback listeners.
    let key = format!("tachikoma-tap:{}", SocketAddr::new(addr.ip(), addr.port()));
    UnixDatagram::bind_addr(&UnixAddr::from_abstract_name(key)?)
}

impl Endpoint {
    /// Require a stable port and a static path without Axum route parameters.
    pub fn new(listen: SocketAddr, path: String) -> Result<Self, EndpointError> {
        if listen.port() == 0
            || (listen.ip() != std::net::Ipv4Addr::LOCALHOST
                && listen.ip() != std::net::Ipv6Addr::LOCALHOST)
        {
            return Err(EndpointError::Listen);
        }
        let valid = path.strip_prefix('/').is_some_and(|route| {
            route.split('/').all(|part| {
                !part.is_empty()
                    && part
                        .bytes()
                        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
            })
        });
        if !valid {
            return Err(EndpointError::Path);
        }
        Ok(Self { listen, path })
    }

    /// Reserve the address without accepting connections during startup.
    pub fn bind(self) -> Result<BoundEndpoint, BindError> {
        #[cfg(target_os = "linux")]
        let startup = (self.listen.port() != 0)
            .then(|| startup_lock(self.listen))
            .transpose()
            .map_err(BindError)?;
        let socket = match self.listen {
            SocketAddr::V4(_) => TcpSocket::new_v4(),
            SocketAddr::V6(_) => TcpSocket::new_v6(),
        }
        .map_err(BindError)?;
        if let Err(error) = socket.bind(self.listen) {
            if error.kind() != std::io::ErrorKind::AddrInUse {
                return Err(BindError(error));
            }
            // A previous listener may have left connections in TIME_WAIT.
            // Linux permits two unlistened sockets with SO_REUSEADDR to
            // share a port, so keep it off during dependency initialization.
            socket.set_reuseaddr(true).map_err(BindError)?;
            socket.bind(self.listen).map_err(BindError)?;
            socket.set_reuseaddr(false).map_err(BindError)?;
        }
        Ok(BoundEndpoint {
            socket,
            path: self.path,
            #[cfg(target_os = "linux")]
            startup,
        })
    }

    fn ephemeral() -> Self {
        Self {
            listen: (std::net::Ipv4Addr::LOCALHOST, 0).into(),
            path: "/mcp".into(),
        }
    }
}

impl Daemon {
    /// Start the full service with native indexes and persistent originals.
    pub async fn production_with_runtime(
        database: &str,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn ModelMedia>,
        chunks: Chunking,
        policy: Policy,
    ) -> anyhow::Result<Self> {
        Self::production_at(
            Endpoint::ephemeral(),
            database,
            models,
            media,
            chunks,
            policy,
        )
        .await
    }

    /// Reserve the requested address before opening the indexed store.
    pub async fn production_at(
        endpoint: Endpoint,
        database: &str,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn ModelMedia>,
        chunks: Chunking,
        policy: Policy,
    ) -> anyhow::Result<Self> {
        Self::production_on(endpoint.bind()?, database, models, media, chunks, policy).await
    }

    /// Start on a socket reserved before the caller loaded the shared models.
    pub async fn production_on(
        endpoint: BoundEndpoint,
        database: &str,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn ModelMedia>,
        chunks: Chunking,
        policy: Policy,
    ) -> anyhow::Result<Self> {
        let store = PgStore::production(database, models.model_id())
            .await
            .context("PostgreSQL startup failed (connection, migration, indexes or checkpoint)")?;
        Self::serve(
            endpoint,
            store,
            chunks,
            Mode::Runtime(models, media, policy),
        )
        .await
    }

    /// Exercise the same worker on a private, exact-search PostgreSQL database.
    pub async fn with_runtime(
        database: &str,
        models: Arc<dyn ModelRuntime>,
        media: Arc<dyn ModelMedia>,
        chunks: Chunking,
        policy: Policy,
    ) -> anyhow::Result<Self> {
        Self::serve(
            Endpoint::ephemeral().bind()?,
            PgStore::connect(database).await?,
            chunks,
            Mode::Runtime(models, media, policy),
        )
        .await
    }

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
            Endpoint::ephemeral().bind()?,
            PgStore::connect(database).await?,
            Chunking::default(),
            Mode::Text(models, None),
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
        Self::serve(
            Endpoint::ephemeral().bind()?,
            store,
            chunking,
            Mode::Text(Some(models), None),
        )
        .await
    }

    /// Run the model-free daemon with a caller-owned persistent media store.
    pub async fn with_media(database: &str, media: Arc<dyn MediaStore>) -> anyhow::Result<Self> {
        Self::serve(
            Endpoint::ephemeral().bind()?,
            PgStore::connect(database).await?,
            Chunking::default(),
            Mode::Text(None, Some(media)),
        )
        .await
    }

    async fn serve(
        endpoint: BoundEndpoint,
        store: PgStore,
        chunking: Chunking,
        mode: Mode,
    ) -> anyhow::Result<Self> {
        let (media, temporary): (Arc<dyn MediaStore>, _) = match &mode {
            Mode::Text(_, Some(media)) => (media.clone(), None),
            Mode::Runtime(_, media, _) => (media.clone(), None),
            Mode::Text(_, None) => {
                tokio::task::spawn_blocking(|| -> std::io::Result<_> {
                    let directory = Arc::new(tempfile::tempdir()?);
                    let store =
                        LocalMedia::open_temporary(directory.clone(), StorageLimits::default())?;
                    Ok((Arc::new(store) as Arc<dyn MediaStore>, Some(directory)))
                })
                .await??
            }
        };
        // Match Tokio's Unix listener behavior for immediate restarts.
        endpoint.socket.set_reuseaddr(true).map_err(BindError)?;
        let listener = endpoint.socket.listen(1024).map_err(BindError)?;
        #[cfg(target_os = "linux")]
        drop(endpoint.startup);
        let origin = format!("http://{}", listener.local_addr()?);
        let url = format!("{origin}{}", endpoint.path);
        let store = Arc::new(store);
        let (handlers, shutdown) = watch::channel(false);
        let (board, memory, consolidation, writer, scanner, blocking) = match mode {
            Mode::Text(models, _) => {
                let board = Arc::new(Blackboard::default());
                let (memory, writer) =
                    Memory::with_chunking(board.clone(), store.clone(), models, chunking);
                let calls = memory.blocking_calls().unwrap_or_default();
                (board, memory, None, writer, None, calls)
            }
            Mode::Runtime(models, originals, policy) => {
                let (board, wakes) = Blackboard::with_consolidation(Default::default(), policy);
                let board = Arc::new(board);
                let (memory, writer) = Memory::with_runtime(
                    board.clone(),
                    store.clone(),
                    models.clone(),
                    originals.clone(),
                    chunking,
                );
                // Each service gets its own view of the same scheduler. Only
                // this daemon's views share the shutdown tracker.
                let calls = memory.blocking_calls().expect("full runtime has a tracker");
                let models = models.tracked(calls.clone()).unwrap_or(models);
                let (worker, scanner) = ConsolidationWorker::start_until(
                    board.clone(),
                    wakes,
                    store.clone(),
                    models,
                    originals,
                    chunking,
                    forced_shutdown(shutdown.clone()),
                );
                (board, memory, Some(worker), writer, Some(scanner), calls)
            }
        };
        let abort_writer = writer.abort_handle();
        let workers = std::iter::once(writer).chain(scanner).collect();
        let tools = Arc::new(Tools {
            shutdown,
            consolidation,
            media,
            board: board.clone(),
            memory: Arc::new(memory),
            tool_router: Tools::tool_router(),
        });
        // A stalled HTTP body can retain the factory after the server exits.
        // Only live MCP handlers should retain database and worker handles.
        let factory = Arc::downgrade(&tools);
        let service = StreamableHttpService::new(
            move || {
                factory
                    .upgrade()
                    .as_deref()
                    .cloned()
                    .ok_or_else(|| std::io::Error::other("Daemon shutdown"))
            },
            Arc::new(LocalSessionManager::default()),
            StreamableHttpServerConfig::default()
                .with_allowed_origins([origin])
                .with_legacy_session_mode(false)
                .with_json_response(true),
        );
        let app = axum::Router::new().route_service(&endpoint.path, service);
        let (stop, shutdown) = oneshot::channel();
        let server = tokio::spawn(async move {
            let _tools = tools;
            axum::serve(listener, app)
                .with_graceful_shutdown(sweep_until_shutdown(shutdown, move || {
                    board.sweep_expired()
                }))
                .await
        });
        Ok(Self {
            url,
            stop,
            handlers,
            blocking,
            server,
            workers,
            abort_writer,
            store,
            temporary,
        })
    }

    /// A lost PostgreSQL session also ends ownership of this process's jobs.
    /// Let a supervisor restart with a fresh connection and an empty board.
    pub async fn run_until(self, shutdown: impl Future<Output = ()>) -> anyhow::Result<()> {
        let lost = tokio::select! {
            () = shutdown => false,
            () = self.store.owner_lost() => true,
        };
        let stopped = self.stop().await;
        anyhow::ensure!(!lost, "PostgreSQL session lost, shutdown unconfirmed");
        stopped.context("MCP shutdown incomplete")
    }

    /// Close the listener and drain accepted writes before restarting.
    pub async fn stop(mut self) -> anyhow::Result<()> {
        use tokio::time::timeout;
        let _ = self.stop.send(());
        let drain = timeout(Duration::from_secs(5), async {
            (&mut self.server).await??;
            self.handlers.closed().await;
            while let Some(worker) = self.workers.last_mut() {
                let result = worker.await;
                self.workers.pop();
                result?;
            }
            Ok::<_, anyhow::Error>(())
        })
        .await;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        if !matches!(drain, Ok(Ok(()))) {
            self.handlers.send_replace(true);
            self.server.abort();
            // The writer owns its futures directly. The scanner must stay
            // alive to join its children after the shared shutdown signal.
            self.abort_writer.abort();
            tokio::time::timeout_at(deadline, async {
                // Every Tools clone holds a receiver until the handler exits.
                self.handlers.closed().await;
                for worker in self.workers {
                    if let Err(error) = worker.await
                        && !error.is_cancelled()
                    {
                        return Err(error.into());
                    }
                }
                Ok::<_, anyhow::Error>(())
            })
            .await
            .map_err(|_| anyhow::anyhow!("Shutdown incomplete: worker cleanup timed out"))??;
        }
        let store = Arc::try_unwrap(self.store)
            .map_err(|_| anyhow::anyhow!("Shutdown incomplete: database still in use"))?;
        tokio::time::timeout_at(deadline, store.close())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "Shutdown incomplete: database connection close or unlock unconfirmed"
                )
            })??;
        if let Ok(result) = drain {
            result?;
        }
        tokio::time::timeout_at(deadline, self.blocking.drained())
            .await
            .map_err(|_| {
                anyhow::anyhow!(
                    "Shutdown incomplete: blocking inference or document work still running"
                )
            })?;
        if let Some(directory) = self.temporary {
            let directory = Arc::try_unwrap(directory).map_err(|_| {
                anyhow::anyhow!("Shutdown incomplete: temporary media still in use")
            })?;
            tokio::task::spawn_blocking(move || directory.close()).await??;
        }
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
