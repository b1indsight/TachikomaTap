# Local Full-Modality Models and MCP Contract

This document defines the module boundaries for `tachikoma-core` traits, the in-process full-modality model runtime (`tachikoma-models`), and the Streamable HTTP MCP server interface (`tachikoma-mcp`).

## 1. Core Cross-Module Contracts (`tachikoma-core`)

`tachikoma-core` owns all shared types and async traits so storage, RAG orchestration, model runtimes, and MCP handlers remain decoupled and testable.

```rust
#[derive(Clone, Copy, Debug)]
pub enum MemoryScope {
    ShortTerm,
    LongTerm,
    Both,
}

#[derive(Clone, Copy, Debug)]
pub enum RetrievalMode {
    MetadataExact,
    LexicalBm25,
    Vector,
    Hybrid,
}

#[derive(Clone, Copy, Debug)]
pub enum MediaModality {
    Image,
    Audio,
    Video,
}

pub struct MediaAssetRef {
    pub asset_id: AssetId,
    pub modality: MediaModality,
    pub mime_type: String,
    pub storage_uri: String,
    pub byte_size: u64,
}

pub enum ModalityPart {
    Text(String),
    Image {
        mime_type: String,
        bytes: Vec<u8>,
        token_budget: Option<u32>,
    },
    Audio {
        mime_type: String,
        pcm_16k_mono: Vec<f32>,
    },
    VideoFrames {
        fps: f32,
        frames_rgb_bytes: Vec<Vec<u8>>,
    },
}

pub struct ModalityInput {
    /// Applied only when parts contain pure text ("title: {title|none} | text: ...").
    pub title: Option<String>,
    pub parts: Vec<ModalityPart>,
}

pub struct RerankCandidate {
    pub chunk_id: ChunkId,
    /// Raw chunk text for text chunks, or LLM-generated media_caption for media chunks.
    pub text: String,
}

pub struct RerankScore {
    pub chunk_id: ChunkId,
    pub score: f32,
}

pub struct SummarizationBatch {
    pub namespace: String,
    pub session_id: String,
    pub entries: Vec<BlackboardEntry>,
}

pub struct DistilledMemory {
    pub title: String,
    pub summary_markdown: String,
    pub tags: Vec<String>,
    pub source_entry_ids: Vec<EntryId>,
}

pub struct MediaDescription {
    pub caption_markdown: String,
    pub extracted_tags: Vec<String>,
}

#[async_trait]
pub trait Embedder: Send + Sync {
    /// Returns the active normalized output dimension (768 default for EmbeddingGemma 2).
    fn dimension(&self) -> usize;

    /// Encodes a query (applying the asymmetric search task prefix for pure text only)
    /// into the unified L2-normalized vector space.
    async fn embed_query(&self, input: &ModalityInput) -> Result<Vec<f32>, ModelError>;

    /// Encodes document or media chunks (applying title framing for pure text only)
    /// into the unified L2-normalized vector space in input order.
    async fn embed_documents(
        &self,
        inputs: &[ModalityInput],
    ) -> Result<Vec<Vec<f32>>, ModelError>;
}

#[async_trait]
pub trait Reranker: Send + Sync {
    /// Scores candidates jointly in a single listwise forward pass (or bounded sub-batches
    /// when candidate token count exceeds the configured memory ceiling).
    async fn rerank(
        &self,
        query: &str,
        candidates: &[RerankCandidate],
        top_k: usize,
    ) -> Result<Vec<RerankScore>, ModelError>;
}

#[async_trait]
pub trait Summarizer: Send + Sync {
    /// Distills transient blackboard entries (including referenced media) into
    /// structured durable long-term memory.
    async fn summarize_blackboard(
        &self,
        batch: &SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError>;

    /// Generates Markdown tables/OCR/audio/video descriptions used for BM25 indexing
    /// and text-only reranking while original media remains intact.
    async fn describe_media(
        &self,
        media: &ModalityPart,
        context_hint: Option<&str>,
    ) -> Result<MediaDescription, ModelError>;
}
```

---

## 2. In-Process Full-Modality Local Model Runtime (`tachikoma-models`)

All three models load directly into the `tachikoma-tap` server process at startup from local checkpoint paths configured at launch.

### A. Full-Modality `EmbeddingGemma 2` (740M, Apache 2.0)
- **Loaded components:** Full modular package resident in memory—**270M text/code backbone + 170M vision encoder + 300M audio encoder** (~1.5 GB in BF16)—sharing an **8,192-token context window** and mapping every modality into one **L2-normalized 768-dim vector space** (supporting MRL truncation to 512/256/128 followed by re-normalization if configured).
- **Precision invariant:** MUST execute in **BF16 or FP32** (or validated quantized GGUF formats). **FP16 is forbidden** because EmbeddingGemma activations overflow/produce NaN under FP16.
- **Prompt formatting invariant:**
  - Pure text queries MUST be formatted as `task: search result | query: {query}`.
  - Pure text documents MUST be formatted as `title: {title} | text: {content}` (or `title: none | text: {content}` when untitled).
  - Non-text media inputs (images, audio, video) MUST omit text task prefixes.
- **Media normalization rules (executed prior to tensor allocation):**
  - **Images:** JPEG, PNG, WebP decoded to RGB; default budget **280 tokens/image** (configurable 70–1,120).
  - **Video:** Sampled at default **1 fps** (~140 tokens/frame) up to the configured frame ceiling.
  - **Audio:** Resampled from 16–48 kHz sources to **mono 16 kHz** PCM (~25 tokens/sec; ~5.5 minutes maximum per 8K chunk window).

### B. Listwise `jina-reranker-v3.5` (0.6B, Strictly Text-Only, `CC-BY-NC-4.0`)
- **Loaded components:** Qwen3-0.6B transformer backbone (28 layers, 16 heads, 1024 hidden dim, **131K context window**) plus companion MLP projector weights (`projector.safetensors`).
- **Execution paradigm ("Last but Not Late" / LBNL):** Formats the text query and all candidates into one shared prompt using designated special tokens (`<|query_emb|>`, `<|doc_emb|>`), runs a single forward pass, extracts final-layer hidden states at those exact token positions, projects them through the MLP projector $P_\phi$, and scores each candidate via cosine similarity $\cos(\mathbf{q}, \mathbf{d}_i)$.
- **Modality boundary:** `jina-reranker-v3.5` accepts **text only**. Multimodal chunks enter listwise reranking through their `media_caption` text surrogate when a text query is available; pure non-text queries without a text surrogate skip reranking cleanly and record `rerank_skipped_reason`.
- **Licensing isolation:** Because `jina-reranker-v3.5` is licensed under `CC-BY-NC-4.0` (non-commercial), no crate outside `tachikoma-models` references its model specifics. Commercial deployments can register an Apache-2.0 `Reranker` implementation (e.g., `Qwen3-Reranker-4B`) via configuration.

### C. Local Multimodal Summarization & Media-Description LLM
- **Role:** Loads a single configured local multimodal (text + vision + audio) instruct checkpoint in process memory to serve both `summarize_blackboard` and `describe_media` (OCR, chart/table-to-Markdown extraction, image captioning, and audio/video transcription).
- **Output guardrails:** Enforces structured output schemas and bounded generation token budgets; malformed output triggers bounded retry in `ConsolidationWorker` rather than corrupting PostgreSQL documents.

### D. Inference Resource Governor
- **Reactor isolation:** All media decoding, audio resampling, tokenization, and tensor forward passes execute on dedicated blocking worker threads off the Tokio async runtime.
- **Priority scheduling:** A shared priority semaphore governs GPU/CPU memory and compute concurrency across the three resident models:
  1. **High priority:** interactive query path (`embed_query`, `rerank`, optional `enable_query_captioning`).
  2. **Normal priority:** direct `memory_save` ingestion (`describe_media`, `embed_documents`).
  3. **Low priority:** background blackboard consolidation (`summarize_blackboard`, `embed_documents`).
- **Pre-allocation validation:** Byte limits, MIME allowlists, audio duration caps, and video frame limits are checked before decoding or tensor allocation so malformed inputs fail fast without triggering OOM.

---

## 3. Streamable HTTP MCP Server Contract (`tachikoma-mcp`)

`tachikoma-mcp` uses the official Rust MCP SDK (`rmcp`) mounted over `axum` Streamable HTTP so multiple concurrent agents connect to the single daemon process.

### MCP Tool Surface

| MCP Tool | Purpose | Key Input Fields | Key Output Fields |
| --- | --- | --- | --- |
| `blackboard_put` | Create or CAS-update a short-term entry | `namespace`, `session_id`, `topic`, `key`, `agent_id`, `content`, `attachments[]?`, `tags[]?`, `ttl_seconds`, `expected_version` | `entry_id`, `version`, `session_cursor`, `expires_at`, `consolidation_scheduled` |
| `blackboard_sync` | Pull incremental or filtered blackboard updates | `namespace`, `session_id`, `since_cursor`, `topic?`, `tags[]?`, `limit` | `entries[]`, `next_cursor`, `has_more` |
| `blackboard_delete` | Delete a short-term entry | `namespace`, `session_id`, `topic`, `key`, `expected_version?` | `deleted`, `session_cursor` |
| `blackboard_flush` | Manually trigger auto-summarization for a session | `namespace`, `session_id`, `topics[]?` | `job_id`, `entries_captured` |
| `memory_save` | Directly ingest a text or multimodal document | `namespace`, `source_id`, `title`, `agent_id`, `content`, `attachments[]?`, `tags[]?`, `metadata?`, `valid_from?` | `job_id`, `document_id`, `status` |
| `memory_query` | Agent-routed query across short-term and/or long-term tiers | `namespace`, `session_id?`, `scope`, `mode`, `query_modality?` (default `text`), `query?`, `query_attachments[]?`, `filters?`, `top_k`, `rerank?` (default `false`), `enable_query_captioning?` | `blocks[]` (ascending relevance), `formatted_context`, `media_attachments[]`, `degraded`, `degradation_reason?`, `rerank_skipped_reason?` |
| `memory_delete` | Remove a long-term document and its chunks | `namespace`, `document_id?`, `source_id?` | `deleted_documents`, `deleted_chunks` |
| `memory_job_status` | Query async ingestion or summarization job state | `job_id` | `status`, `job_kind`, `document_id?`, `attempt_count`, `error?` |

**[Live text sync](../feature-walkthroughs/blackboard-sync.md).** Omitted tags default to an empty list. Sync combines exact topic equality with all requested tags, case-sensitively. A positive limit defaults to 100. If further matches exist, resume after the last returned entry. Otherwise `next_cursor` covers the session through all skipped entries, including on an empty page. For conditional writes, use the version returned for that entry. Versions can skip numbers and are unique within a session until restart. Delete without a version is unconditional. Missing notes have version zero and return `deleted: false` on an unconditional delete. Blank fields or tags, TTL outside the [board limits](memory-and-rag.md#eviction-and-attachment-bounds) and oversized notes return `INVALID_INPUT`.

### Durable text tools

[Indexed memory](../feature-walkthroughs/postgres-memory.md) accepts optional
`tags`, `valid_from` and `valid_until` on `memory_save`. Times are RFC 3339.
The start defaults to recording time. Validity is provenance for future
temporal retrieval and does not exclude results. Long-term hits expose
`agent_id`, `source`, `tags`, validity and `recorded_at` separately from
merged document and passage metadata. They also report parent ID, parent
order, one-based passage position, byte offsets and overlap length.

Use any combination of `filters.metadata`, `filters.tags`,
`filters.document_id` and `filters.source_id`. IDs are exact and tags are
case-sensitive. Metadata-only requests require a nonempty filter.
For `memory_delete`, send a namespace and exactly one nonblank source ID
or document UUID. Invalid selector combinations return `INVALID_INPUT`.
Counts cover committed documents and child passages. A missing document
or cancelled first save returns two zeroes. Live notes are unaffected.

### Attachment Input Contract

The live `blackboard_put` tool accepts optional `attachments`. The shared
contract also targets future `memory_save` and `memory_query` media inputs.
Each object requires `mime_type` and exactly one string field, `base64`
(standard padded alphabet) or `uri` (a store-issued
`blob:sha256:<namespace-sha256>-<original-sha256>` in lowercase hex).
No paths or network access. The namespace must match the request.
Sync omits empty attachments and returns `mime_type`, `uri` and original
length `bytes` for each handle in input order. Send only MIME and URI
when reusing a handle. A put replaces the entire attachment list.

Accept at most four inputs, 128 KiB decoded per inline input, 32 MiB per
original and 32 MiB total counting duplicates. The HTTP transport has its
own 4 MiB request limit. Dimensions must be positive, at most 8,192 per
axis and 8,388,608 pixels per image or frame.

| MIME | Accepted profile |
| --- | --- |
| `image/jpeg` | One JPEG still ending at EOI |
| `image/png` | One static PNG ending at IEND |
| `image/webp` | Simple single VP8 or VP8L WebP, without extended canvas |
| `audio/wav` | Little-endian RIFF WAVE with 16-byte PCM fmt, 16-bit mono or stereo at 8–96 kHz, optional LIST/JUNK and one final data chunk, up to 330 seconds |
| `video/x-yuv4mpeg` | YUV4MPEG2 with W, H, F and Ip in order, even dimensions, 1–120 fps, at most one positive pixel aspect ratio or `A0:0` for unknown, C420, C420jpeg or C420mpeg2, plain FRAME lines, at most 120 frames |

The [media adapter](../../crates/tachikoma-media/src/lib.rs) admits two
blocking operations per shared instance. A validated batch retains its
permit through publication or drop. Reads verify the digest and enforce
the caller's byte ceiling. Complete validation and board preflight precede
publication. The final atomic board write repeats version and capacity checks.
See the [operator walkthrough](../feature-walkthroughs/blackboard-sync.md#share-original-media)
for import, restart and retention.

### Structured Error and Degradation Semantics

| Code / Flag | Trigger Condition | Caller-Visible Behavior |
| --- | --- | --- |
| `CONFLICT_VERSION_MISMATCH` | `blackboard_put` / `blackboard_delete` `expected_version` does not match current version | Write rejected; response includes `{ expected, actual }` so caller can sync and retry. |
| `INVALID_INPUT` | Ambiguous input or missing, malformed or foreign URI | Supply exactly one source in the current namespace. |
| `MEDIA_BUSY` | Both media permits in use | Retry later (`retryable: true`). |
| `STORAGE_ERROR` | Unreadable or inconsistent storage | Check the private directory and original integrity. |
| `UNSUPPORTED_MEDIA_FORMAT` | Unsupported MIME type or unparseable media header | Rejected synchronously before storage or inference. |
| `MEDIA_PAYLOAD_TOO_LARGE` | Attachment exceeds inline RAM cap, blob byte limit, audio duration, or video frame cap | Rejected with `limit` and `max`, including for count, pixel and storage quotas. |
| `INVALID_QUERY_ROUTING` | Incompatible parameters (e.g., `mode: "lexical_bm25"` with no text query and `enable_query_captioning: false`) | Rejected synchronously with actionable routing guidance. |
| `JOB_QUEUE_SATURATED` | Bounded ingestion/consolidation queue full under heavy load | `memory_save` / `blackboard_flush` returns retryable error; `blackboard_put` still succeeds and re-triggers consolidation later. |
| `INFERENCE_ERROR` | Query encoding fails or yields an invalid vector in vector mode | Returns `stage: "embedding"`. Requests requiring models on a model-free server still fail routing. |
| `degraded: true` + `degradation_reason` | Hybrid query encoding or requested reranking fails | `embedding_unavailable` retains BM25 candidates for optional reranking. `reranker_unavailable` preserves prior ranking and trace. The first failure is the primary reason. `degradation_reasons` lists all failures in order. |
| `rerank_skipped_reason` | Pure non-text query executed without text surrogate or `enable_query_captioning` | Not an error (`degraded: false`); explicitly tells the agent that native cross-modal vector scores were returned without text reranking. |

## Related Documents

- [Architecture Overview](./overview.md)
- [Memory Tiers, Storage, and RAG Pipeline](./memory-and-rag.md)
- [Multi-Agent Memory Feature Walkthroughs](../feature-walkthroughs/multi-agent-memory-flows.md)
