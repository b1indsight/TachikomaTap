# Multi-Agent Dual-Tier RAG Memory Architecture: Feature record

**Goal:**
- Establish the baseline architecture design and cross-module contracts for **TachikomaTap**, a Rust MCP server providing shared external memory for multi-agent systems following the RAG pipeline in [2026的RAG](https://blog.b1indsight.dev/posts/2026_rag/):
  - **Short-term memory:** pure in-process memory blackboard for low-latency multi-agent context synchronization and querying.
  - **Long-term memory:** internalized knowledge stored in **PostgreSQL + pgvector + BM25** with hybrid retrieval, listwise reranking, Parent-Child aggregation, and tail-weighted context formatting, populated both by direct memory saves and by asynchronous local **LLM auto-summarization** of blackboard activity.
  - **In-process local models:** all inference models loaded directly into server process memory (`EmbeddingGemma 2` for embeddings, `jina-reranker-v3.5` for listwise reranking, and a local instruct LLM for auto-summarization).
- **Deliverable of this PR (architecture design only, no implementation code):**
  - Phase 1 (current commit): this feature record for explicit architecture review and approval.
  - Phase 3 (after approval, on this same PR): materialize the long-lived baseline architecture and walkthrough documents under `docs/architecture/` and `docs/feature-walkthroughs/`. No Rust source code, `Cargo.toml`, or executable tests are included in this PR.
- **Explicitly outside this PR** (to be delivered as separate follow-up features, each with its own feature record, branch, and PR):
  - `feat/blackboard-and-mcp-core`: Rust workspace scaffolding, shared domain types, pure in-process blackboard, and Streamable HTTP MCP server shell.
  - `feat/local-model-runtime`: In-process Rust model runtime and concurrency governor for `EmbeddingGemma 2`, `jina-reranker-v3.5` (backbone + companion MLP projector), and local summarization LLM.
  - `feat/postgres-hybrid-rag`: PostgreSQL + `pgvector` + CJK-aware BM25 storage, recursive Parent-Child chunking, background LLM auto-summarization consolidation worker, RRF (`k=60`), listwise reranking, overlap stitching, and delimiter-wrapped tail-weighted formatter.
  - `feat/rag-eval-and-extensions`: Optional Contextual Retrieval (prefix-cached document background generation), multimodal OCR/image ingestion, and automated RAG evaluation metrics (statement-level recall, rank-aware precision, answer relevance).
  - **Knowledge graph / entity-relation memory** (GraphRAG / Graphiti-style bitemporal graph) is explicitly excluded from v1; only forward-compatible temporal and provenance metadata columns are reserved.

## 1. Initial plan

### Acceptance demo

Because this PR delivers the baseline architecture design without runtime implementation, acceptance covers both (a) concrete behavioral walkthroughs that downstream implementation PRs must satisfy, and (b) documentation completeness for this PR itself.

#### Starting conditions
- A single long-lived `tachikoma-tap` Rust daemon is running with Streamable HTTP MCP transport enabled (e.g., `http://127.0.0.1:8787/mcp`).
- All three local models are preloaded in server process memory: `EmbeddingGemma 2` (text core, BF16/FP32, 768-dim L2-normalized), `jina-reranker-v3.5` (Qwen3-0.6B backbone + `projector.safetensors`), and a local GGUF/safetensors summarization LLM.
- PostgreSQL is reachable with `pgvector` and a BM25 full-text index enabled; the pure in-process blackboard starts empty.
- Three concurrent MCP clients (`agent-planner`, `agent-debugger`, `agent-reviewer`) connect to the same server process under `namespace = "tachikoma-repo"`, `session_id = "sess-42"`.

#### Scenario A: Direct multi-agent short-term context sync (and conflict / volatility boundaries)

1. `agent-debugger` publishes a live finding to the in-process blackboard:
```json
// MCP tool call: blackboard_put
{
  "namespace": "tachikoma-repo",
  "session_id": "sess-42",
  "topic": "pgvector-index",
  "key": "hnsw-metric",
  "agent_id": "agent-debugger",
  "content": "EmbeddingGemma 2 outputs are L2-normalized; use vector_ip_ops (<#>) instead of cosine distance.",
  "tags": ["postgres", "pgvector", "decision"],
  "ttl_seconds": 1800,
  "expected_version": 0
}
```
Expected result:
```json
{
  "entry_id": "bb_01J...",
  "version": 1,
  "session_cursor": 1,
  "expires_at": "2026-12-15T19:00:00Z",
  "consolidation_scheduled": true
}
```

2. `agent-reviewer` pulls incremental context updates since its last seen cursor:
```json
// MCP tool call: blackboard_sync
{
  "namespace": "tachikoma-repo",
  "session_id": "sess-42",
  "since_cursor": 0,
  "limit": 50
}
```
Expected result: returns the new entry at `version = 1` and advances `next_cursor = 1` in sub-millisecond memory latency without touching PostgreSQL or any model.

3. **Boundary / failure cases:**
   - **Optimistic concurrency conflict:** if `agent-planner` calls `blackboard_put` on the same `(namespace, session_id, topic, key)` with `expected_version: 0` after `version` is already `1`, the server rejects the write with structured error `CONFLICT_VERSION_MISMATCH { expected: 0, actual: 1 }` and leaves version `1` untouched.
   - **Pure in-process ephemerality:** restarting `tachikoma-tap` clears all blackboard entries; subsequent `blackboard_sync` returns empty entries with `session_cursor: 0`, while previously internalized long-term entries remain queryable in PostgreSQL.

#### Scenario B: Long-term internalization (direct save + automatic LLM summarization)

1. **Direct memory save:** `agent-planner` explicitly stores a design note:
```json
// MCP tool call: memory_save
{
  "namespace": "tachikoma-repo",
  "title": "PostgreSQL Hybrid Retrieval Schema",
  "source_id": "doc:pg-hybrid-schema",
  "agent_id": "agent-planner",
  "content": "# Retrieval\n## BM25 + Vector\nCombine lexical BM25 top-50 with normalized 768-dim pgvector top-50 using RRF (k=60)...",
  "tags": ["rag", "postgres", "rrf"],
  "metadata": { "ticket_id": "TT-104" }
}
```
Expected result: returns immediately with `{ "job_id": "job_01J...", "status": "queued", "document_id": "doc_01J..." }`. The background ingestion pipeline recursively chunks the document into parent and child chunks (preserving overlap offsets and parent heading paths), formats each child chunk as `title: {heading_path} | text: {chunk}`, embeds with `EmbeddingGemma 2`, and atomically upserts into PostgreSQL (replacing prior chunks for `source_id = "doc:pg-hybrid-schema"`).

2. **Automatic LLM summarization from blackboard:** when `sess-42` reaches a consolidation trigger (entry-count/token threshold, idle timeout, pre-TTL expiration of tagged entries, or explicit `blackboard_flush`), the background `ConsolidationWorker` snapshots a batch of unconsolidated blackboard entries, invokes the local in-memory summarization LLM to distill durable facts/decisions with source provenance, and submits the synthesized document to the same long-term ingestion pipeline.
   - **Failure / backpressure boundary:** if the local LLM inference queue is full or fails to produce valid structured output, the blackboard write path remains unaffected; the consolidation job transitions to `retry_pending` (bounded exponential backoff) and eventually `failed` with diagnostic metadata visible via `memory_job_status`, without dropping unprocessed blackboard entries until TTL eviction.

#### Scenario C: Agent-driven self-routing and hybrid retrieval

1. **Exact metadata lookup (bypassing vector search, per blog §3.2):**
```json
// MCP tool call: memory_query
{
  "namespace": "tachikoma-repo",
  "scope": "long_term",
  "mode": "metadata_exact",
  "filters": { "metadata": { "ticket_id": "TT-104" } },
  "top_k": 5
}
```
Expected result: executes a direct PostgreSQL metadata query without invoking `EmbeddingGemma 2` or `jina-reranker-v3.5`, returning matching parent blocks for `TT-104`.

2. **Dual-tier hybrid query (blog §2.1–§2.5):**
```json
// MCP tool call: memory_query
{
  "namespace": "tachikoma-repo",
  "session_id": "sess-42",
  "scope": "both",
  "mode": "hybrid",
  "query": "Which pgvector distance operator matches EmbeddingGemma 2 and how is RRF fused?",
  "top_k": 10,
  "rerank": true
}
```
Expected result:
- Short-term tier returns matching live blackboard entries tagged `tier: "short_term"`.
- Long-term tier runs metadata pre-filter + BM25 Top-50 + `pgvector` inner-product Top-50 -> RRF (`k=60`) Top-50 -> single-pass listwise `jina-reranker-v3.5` Top-10 -> Parent-Child deduplication and overlapping adjacent-chunk stitching -> formatted delimiter blocks ordered by **ascending rerank score** so the highest-relevance block sits at the tail to preserve prompt prefix caching while leveraging LLM tail attention:
```text
<memory_block tier="long_term" doc_id="doc_01J..." parent_id="par_02" score="0.74" source="doc:pg-hybrid-schema" heading="Retrieval > BM25 + Vector">
...stitched parent passage...
</memory_block>
<memory_block tier="long_term" doc_id="doc_02J..." parent_id="par_01" score="0.91" source="blackboard:sess-42:summary-1" heading="Session sess-42 Summary > pgvector-index">
...highest-relevance distilled decision placed last...
</memory_block>
```
- **Boundary / failure case:** if `rerank: true` is requested while the reranker returns a runtime error (e.g., OOM on an oversized batch), the query either retries with a smaller candidate window or degrades to RRF ordering with `degraded: true` and `degradation_reason: "reranker_unavailable"` clearly surfaced in the response envelope rather than silently dropping provenance.

#### Documentation acceptance criteria for this PR
- Current repository state: no architecture or walkthrough documents exist yet (`README.md`, `LICENSE`, and `.gitignore` only).
- Expected state once this plan is approved and materialized in Phase 3: `docs/architecture/` and `docs/feature-walkthroughs/` exist with complete module boundaries, contracts, storage schema, model runtime invariants, and end-to-end walkthroughs, with zero production code or test files added.

---

### Cross-module interface and behavior

#### 1. System topology and module boundaries

TachikomaTap is organized as a single-daemon Rust workspace split into six focused crates. A single daemon process is mandatory so that concurrent MCP clients share both the **pure in-process blackboard** and the **single resident memory footprint** of all three local models.

```mermaid
flowchart LR
    A1["Agent A (MCP Client)"] -->|Streamable HTTP| MCP["tachikoma-mcp"]
    A2["Agent B (MCP Client)"] -->|Streamable HTTP| MCP
    MCP --> BB["tachikoma-blackboard (In-Memory)"]
    MCP --> RAG["tachikoma-rag (Orchestrator)"]
    BB -->|"Consolidation Trigger Events"| RAG
    RAG --> MODELS["tachikoma-models (In-Process Runtime)"]
    RAG --> PG["tachikoma-store-pg (PostgreSQL + pgvector + BM25)"]
    MCP -.-> CORE["tachikoma-core"]
    BB -.-> CORE
    RAG -.-> CORE
    MODELS -.-> CORE
    PG -.-> CORE
```

| Module (crate) | Responsibility | Direct dependencies | Boundary data / control |
| --- | --- | --- | --- |
| `tachikoma-core` | Shared domain entities, error taxonomy, config schemas, and cross-module traits (`BlackboardStore`, `LongTermStore`, `Embedder`, `Reranker`, `Summarizer`, `Chunker`, `ContextFormatter`). | None (domain-only) | Typed requests/responses, trait contracts, error codes. |
| `tachikoma-blackboard` | Pure in-process concurrent short-term memory partitioned by `(namespace, session_id, topic, key)` with CAS versioning, TTL/capacity eviction, cursor sync, lightweight lexical match, and consolidation triggers. | `tachikoma-core` | `BlackboardEntry`, `SyncPage`, `ConsolidationTrigger` channel events. |
| `tachikoma-models` | In-process loading, lifecycle, and bounded inference scheduling for `EmbeddingGemma 2`, `jina-reranker-v3.5`, and local summarization LLM. | `tachikoma-core` | Asymmetric embed requests, listwise rerank batches, structured summarization prompts/outputs. |
| `tachikoma-rag` | Ingestion pipeline (normalize, recursive Parent-Child chunking, metadata/context framing), background `ConsolidationWorker`, agent-routed retrieval, RRF (`k=60`), Parent-Child aggregation, overlap stitching, and tail-weighted delimiter formatting. | `tachikoma-core` (plus trait objects/generics for stores & models) | `IngestRequest`, `MemoryQuery`, `QueryResponse`, `ConsolidationJobStatus`. |
| `tachikoma-store-pg` | Transactional PostgreSQL persistence for documents, Parent-Child chunks, `pgvector` HNSW inner-product index, CJK-aware BM25 lexical index, metadata filtering, and job tracking. | `tachikoma-core` | SQL migrations, atomic document upsert/delete, BM25/vector/metadata candidate lists, parent lookup. |
| `tachikoma-mcp` | Long-lived daemon entrypoint exposing Streamable HTTP MCP (`rmcp` + `axum`), request validation, namespace/session wiring, graceful shutdown (draining pending consolidation jobs within timeout). | All crates above | JSON-RPC MCP tool schemas & envelopes. |

#### 2. End-to-end data and control flows

**Write & Auto-Summarization Consolidation Flow**
```mermaid
sequenceDiagram
    participant Agent as MCP Agent
    participant MCP as tachikoma-mcp
    participant BB as tachikoma-blackboard
    participant Worker as ConsolidationWorker
    participant Models as tachikoma-models
    participant PG as tachikoma-store-pg

    Agent->>MCP: blackboard_put(namespace, session, topic, key, content, expected_version)
    MCP->>BB: put_cas(entry)
    BB-->>MCP: Ok(version, session_cursor)
    MCP-->>Agent: Sub-ms ack (non-blocking)
    BB-->>Worker: Emit ConsolidationTrigger (threshold / idle / pre-TTL / flush)
    Worker->>BB: snapshot_unconsolidated_batch(session, cursor_range)
    Worker->>Models: summarize_blackboard(entries) [local LLM]
    Models-->>Worker: StructuredSummary(title, body, tags, source_refs)
    Worker->>Worker: recursive_parent_child_chunk + metadata framing
    Worker->>Models: embed_documents(chunks) [EmbeddingGemma 2]
    Models-->>Worker: L2-normalized 768-dim vectors
    Worker->>PG: upsert_document_tx(doc, parents, children, vectors, lexical_tokens)
    PG-->>Worker: Committed(document_id)
    Worker->>BB: mark_consolidated(session, up_to_cursor)
```

**Agent-Driven Hybrid Retrieval Flow**
```mermaid
sequenceDiagram
    participant Agent as MCP Agent
    participant MCP as tachikoma-mcp
    participant BB as tachikoma-blackboard
    participant RAG as tachikoma-rag
    participant Models as tachikoma-models
    participant PG as tachikoma-store-pg

    Agent->>MCP: memory_query(scope, mode, query, filters, top_k, rerank)
    MCP->>RAG: execute_query(req)
    par Short-term lookup (when scope includes short_term)
        RAG->>BB: query_entries(namespace, session, query, filters)
        BB-->>RAG: BlackboardHits
    and Long-term lookup (when scope includes long_term)
        alt mode == metadata_exact
            RAG->>PG: query_metadata_exact(filters, top_k)
            PG-->>RAG: ParentHits
        else mode == lexical_bm25 | vector | hybrid
            opt mode includes vector
                RAG->>Models: embed_query(query) [EmbeddingGemma 2]
                Models-->>RAG: Normalized 768-dim query vector
            end
            RAG->>PG: query_candidates(bm25_top=50, vector_top=50, filters)
            PG-->>RAG: LexicalRanks + VectorRanks
            RAG->>RAG: rrf_fuse(k=60) -> Top-50 child candidates
            opt rerank == true
                RAG->>Models: rerank_listwise(query, candidates) [jina-reranker-v3.5]
                Models-->>RAG: RelevanceScores -> Top-K child hits
            end
            RAG->>PG: fetch_parents_and_neighbors(top_k_child_ids)
            PG-->>RAG: ParentChunks + AdjacentChunks
            RAG->>RAG: parent_child_dedup + overlap_stitch + tail_weighted_format
        end
    end
    RAG-->>MCP: QueryResponse(blocks, provenance, degraded_flags)
    MCP-->>Agent: MCP tool result
```

#### 3. Cross-module contract sketches

**A. MCP Tool Surface (`tachikoma-mcp`)**

| MCP Tool | Purpose | Key Input Fields | Key Output Fields |
| --- | --- | --- | --- |
| `blackboard_put` | Write or CAS-update a short-term context entry | `namespace`, `session_id`, `topic`, `key`, `agent_id`, `content`, `tags`, `ttl_seconds`, `expected_version` | `entry_id`, `version`, `session_cursor`, `expires_at` |
| `blackboard_sync` | Pull incremental or filtered short-term context updates | `namespace`, `session_id`, `since_cursor`, `topic?`, `tags?`, `limit` | `entries[]`, `next_cursor`, `has_more` |
| `blackboard_delete` | Remove an obsolete short-term entry | `namespace`, `session_id`, `topic`, `key`, `expected_version?` | `deleted`, `session_cursor` |
| `blackboard_flush` | Manually trigger LLM auto-summarization for a session | `namespace`, `session_id`, `topics?` | `job_id`, `entries_captured` |
| `memory_save` | Directly ingest a document or note into long-term memory | `namespace`, `source_id`, `title`, `agent_id`, `content`, `tags`, `metadata`, `valid_from?` | `job_id`, `document_id`, `status` |
| `memory_query` | Agent-routed query over short-term, long-term, or both | `namespace`, `session_id?`, `scope`, `mode`, `query?`, `filters`, `top_k`, `rerank`, `format` | `blocks[]` (ascending score), `formatted_context`, `degraded`, `degradation_reason?` |
| `memory_delete` | Delete/tombstone a long-term document by `document_id` or `source_id` | `namespace`, `document_id?`, `source_id?` | `deleted_documents`, `deleted_chunks` |
| `memory_job_status` | Inspect asynchronous ingestion or summarization job state | `job_id` | `status` (`queued` / `running` / `succeeded` / `retry_pending` / `failed`), `document_id?`, `error?` |

**B. Core Rust Trait Boundaries (`tachikoma-core`)**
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

pub struct EmbedDocumentInput {
    /// Optional title or markdown heading path; maps to "none" when absent.
    pub title: Option<String>,
    pub text: String,
}

pub struct RerankCandidate {
    pub chunk_id: ChunkId,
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

#[async_trait]
pub trait Embedder: Send + Sync {
    /// Returns the fixed output dimension (768 for EmbeddingGemma 2 default).
    fn dimension(&self) -> usize;
    /// Formats query with asymmetric task prefix ("task: search result | query: ...")
    /// and returns an L2-normalized vector.
    async fn embed_query(&self, query: &str) -> Result<Vec<f32>, ModelError>;
    /// Formats each document ("title: {title|none} | text: ...")
    /// and returns L2-normalized vectors in input order.
    async fn embed_documents(
        &self,
        docs: &[EmbedDocumentInput],
    ) -> Result<Vec<Vec<f32>>, ModelError>;
}

#[async_trait]
pub trait Reranker: Send + Sync {
    /// Evaluates candidates jointly in a single listwise pass (or bounded sub-batches
    /// if token budget exceeds context limit) and returns scored candidates.
    async fn rerank(
        &self,
        query: &str,
        candidates: &[RerankCandidate],
        top_k: usize,
    ) -> Result<Vec<RerankScore>, ModelError>;
}

#[async_trait]
pub trait Summarizer: Send + Sync {
    /// Distills a batch of transient blackboard entries into durable long-term memory.
    async fn summarize_blackboard(
        &self,
        batch: &SummarizationBatch,
    ) -> Result<DistilledMemory, ModelError>;
}
```

**C. In-Process Local Model Runtime Invariants (`tachikoma-models`)**
- **`EmbeddingGemma 2` (text backbone):**
  - Loads only the 270M text encoder core in v1 (keeping memory compact while leaving an `EmbedInput` extension point for vision/audio encoders later).
  - **Precision invariant:** MUST execute in **BF16 or FP32** (never FP16, which causes NaN/degraded embeddings on EmbeddingGemma), or validated quantized GGUF if configured; outputs MUST be L2-normalized (including after any future MRL truncation from 768 dims).
  - **Prompt invariant:** enforces asymmetric formatting (`task: search result | query: {query}` vs `title: {title|none} | text: {content}`).
- **`jina-reranker-v3.5` (listwise reranker):**
  - Loads the Qwen3-0.6B backbone (131K context window) together with its companion MLP projector weights (`projector.safetensors`).
  - Executes the "Last but Not Late" (LBNL) single forward pass: formats query and candidate list with designated special tokens (`<|doc_emb|>`, `<|query_emb|>`), extracts final-layer hidden states at those token positions, projects via the MLP projector, and computes cosine similarity scores $\cos(\mathbf{q}, \mathbf{d}_i)$.
  - Enforces a configurable token budget per pass (splitting/merging only if candidate total exceeds the configured memory ceiling).
- **Local Summarization LLM:**
  - Loaded in-process via a local model path/config (e.g., a small 1.7B–4B quantized GGUF or safetensors instruct model) so model checkpoint choice is configuration-driven without hardcoding a single vendor checkpoint.
  - Constrained to structured JSON/Markdown output with schema validation and bounded max generation tokens.
- **Inference Resource Governor:**
  - All model calls run off the Tokio async reactor via dedicated blocking inference worker threads behind a shared compute semaphore/priority queue.
  - **Priority rule:** interactive query calls (`embed_query`, `rerank`) preempt background consolidation calls (`summarize_blackboard`, `embed_documents`) so agent queries stay responsive while background summarization runs.

**D. PostgreSQL + `pgvector` + BM25 Logical Schema (`tachikoma-store-pg`)**
```sql
-- Long-term documents (direct saves and distilled blackboard summaries)
CREATE TABLE documents (
    document_id     UUID PRIMARY KEY,
    namespace       TEXT NOT NULL,
    source_id       TEXT NOT NULL,            -- caller-provided key or "blackboard:{session}:{batch}"
    source_kind     TEXT NOT NULL,            -- 'direct_save' | 'blackboard_summary'
    title           TEXT NOT NULL,
    agent_id        TEXT,
    tags            TEXT[] NOT NULL DEFAULT '{}',
    metadata        JSONB NOT NULL DEFAULT '{}',
    content_hash    TEXT NOT NULL,
    valid_from      TIMESTAMPTZ NOT NULL DEFAULT now(),  -- reserved for future temporal/graph evolution
    valid_until     TIMESTAMPTZ,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (namespace, source_id)
);

-- Parent chunks returned to agents (Parent-Child Aggregation target)
CREATE TABLE parent_chunks (
    parent_id       UUID PRIMARY KEY,
    document_id     UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    namespace       TEXT NOT NULL,
    parent_order    INTEGER NOT NULL,
    heading_path    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    UNIQUE (document_id, parent_order)
);

-- Smaller child chunks used for BM25 + vector matching and overlap stitching
CREATE TABLE child_chunks (
    chunk_id            UUID PRIMARY KEY,
    parent_id           UUID NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    document_id         UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    namespace           TEXT NOT NULL,
    chunk_order         INTEGER NOT NULL,
    overlap_prefix_len  INTEGER NOT NULL DEFAULT 0,   -- chars overlapping previous sibling chunk
    heading_path        TEXT NOT NULL DEFAULT '',
    content             TEXT NOT NULL,
    contextual_prefix   TEXT,                         -- reserved for optional Contextual Retrieval
    lexical_tokens      TEXT NOT NULL,                -- CJK + English pre-tokenized text for BM25
    embedding           vector(768) NOT NULL,         -- L2-normalized EmbeddingGemma 2 vector
    embedding_model     TEXT NOT NULL,                -- e.g. "embeddinggemma-2:768"
    UNIQUE (document_id, chunk_order)
);

-- Asynchronous ingestion & blackboard summarization job tracking
CREATE TABLE memory_jobs (
    job_id          UUID PRIMARY KEY,
    namespace       TEXT NOT NULL,
    job_kind        TEXT NOT NULL,            -- 'direct_ingest' | 'blackboard_consolidate'
    status          TEXT NOT NULL,            -- 'queued' | 'running' | 'succeeded' | 'retry_pending' | 'failed'
    document_id     UUID REFERENCES documents(document_id) ON DELETE SET NULL,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
```
- **Indexes:**
  - `pgvector` HNSW index on `child_chunks (embedding vector_ip_ops)` (inner product `<#>` equals negative cosine similarity for L2-normalized vectors).
  - Native PostgreSQL BM25 index on `child_chunks (lexical_tokens)` via `pg_textsearch` (`USING bm25`) or ParadeDB `pg_search` (`USING paradedb`), pre-tokenized in Rust for mixed Chinese/English queries so BM25 scoring works consistently across CJK and Latin text.
  - GIN indexes on `documents (metadata jsonb_path_ops)` and `documents (tags)`, plus B-tree composite indexes on `(namespace, source_id)` and `(namespace, recorded_at DESC)`.
- **Update semantics:** updating an existing `(namespace, source_id)` replaces its `parent_chunks` and `child_chunks` inside a single PostgreSQL transaction when `content_hash` changes, avoiding stale orphan vectors or lexical entries.

#### 4. Planned long-lived documentation updates (Phase 3 of this PR)
No `docs/architecture/` or `docs/feature-walkthroughs/` pages exist yet in the repository. Once this feature record is explicitly approved, Phase 3 on this same PR will create:
- `docs/architecture/overview.md`: system topology, 6-crate dependency map, single-daemon deployment model, and inference priority governance.
- `docs/architecture/memory-and-rag.md`: short-term blackboard semantics, LLM auto-summarization consolidation pipeline, PostgreSQL + `pgvector` + BM25 schema, hybrid retrieval, Parent-Child aggregation, overlap stitching, and tail-weighted formatting.
- `docs/architecture/local-models-and-mcp.md`: in-process model invariants (`EmbeddingGemma 2`, `jina-reranker-v3.5`, local summarizer) and Streamable HTTP MCP tool/error contracts.
- `docs/feature-walkthroughs/multi-agent-memory-flows.md`: end-to-end trigger-to-outcome walkthroughs for blackboard sync, auto-summarization internalization, and exact/hybrid queries (including conflict, restart, and reranker degradation paths).

#### 5. Compatibility, licensing, and evolution boundaries
- **Legacy paths:** greenfield repository; no existing paths, shims, or fixtures need removal or migration.
- **Model licensing boundary:** `jina-reranker-v3.5` is distributed under **CC-BY-NC-4.0** (non-commercial; permissible for personal/research use). Keeping it isolated behind the `Reranker` trait allows commercial deployments to swap in an Apache-2.0 reranker (such as `Qwen3-Reranker-4B`) without modifying MCP, storage, or RAG orchestration contracts.
- **Embedding version boundary:** `child_chunks.embedding_model` records the active model/dimension pair so future dimension or checkpoint upgrades can detect incompatible vectors and trigger controlled re-embedding.
- **Future graph & multimodal hooks:** reserving `documents.valid_from`, `documents.valid_until`, `documents.recorded_at`, and `child_chunks.contextual_prefix` enables adding Contextual Retrieval, multimodal assets, or a Graphiti-style bitemporal graph layer later without breaking existing rows or MCP signatures.

---

### Rejected alternatives and reasons

1. **Per-client Stdio MCP Server (without a shared daemon)**
   - *Misses:* each stdio child process has isolated process memory, making a shared pure in-process blackboard impossible across concurrent agents, and every connected agent would duplicate gigabytes of in-memory weights for `EmbeddingGemma 2`, `jina-reranker-v3.5`, and the summarization LLM.
   - *Accepted trade-off:* running a local Streamable HTTP daemon (`tachikoma-tap`) is required before agents connect; a thin stdio-to-HTTP bridge can be added in a future PR for stdio-only clients.

2. **External Model Serving Processes (Ollama / vLLM / Remote APIs) as v1 Default**
   - *Misses:* conflicts with the requirement to load local models directly in Rust process memory and introduces extra network hops, process orchestration, and external service dependencies.
   - *Accepted trade-off:* higher resident RAM/VRAM inside `tachikoma-tap` and the need for an internal compute scheduler so background LLM summarization does not starve live queries; the `Embedder`, `Reranker`, and `Summarizer` traits keep external providers addable later.

3. **Synchronous LLM Summarization Inline with Blackboard Writes**
   - *Misses:* running local LLM inference on every `blackboard_put` would add hundreds of milliseconds to seconds of latency, breaking real-time multi-agent context synchronization.
   - *Accepted trade-off:* eventual consistency between raw blackboard entries and summarized long-term memories, mitigated by `scope = "both"` queries, explicit `blackboard_flush`, and observable `memory_jobs` status.

4. **Dedicated Search/Vector Cluster (Elasticsearch + Qdrant) Alongside PostgreSQL**
   - *Misses:* dual-write consistency across separate databases complicates transactional document replacement, metadata filtering, and local single-node deployment.
   - *Accepted trade-off:* requires PostgreSQL with `pgvector` and a BM25 extension (`pg_textsearch` or `pg_search`) plus Rust-side CJK pre-tokenization.

5. **Pairwise Cross-Encoder Reranking or Vector-Only Retrieval**
   - *Misses:* vector-only retrieval degrades on exact identifiers, symbol names, and structured metadata (blog §2.2, §3.2), while pairwise rerankers lose cross-document comparison and incur higher latency than `jina-reranker-v3.5`'s single-pass listwise LBNL design (blog §2.4).
   - *Accepted trade-off:* requires custom Rust tensor wiring for `jina-reranker-v3.5`'s special-token extraction and companion `projector.safetensors`, and documents the `CC-BY-NC-4.0` non-commercial license boundary.

6. **Persisting the Blackboard to Disk or Introducing Graph Relations in v1**
   - *Misses:* violates the explicit scope decisions for a pure in-process ephemeral blackboard and no graph relations in v1, adding WAL/recovery or entity-resolution overhead before the core hybrid RAG pipeline is validated.
   - *Accepted trade-off:* blackboard state is lost on daemon restart (unconsolidated entries not yet flushed are discarded), and multi-hop entity graph queries are deferred to a future phase.

7. **Bundling Rust Workspace Scaffolding and Implementation into This PR**
   - *Misses:* violates the explicit scope decision to complete architecture design before implementation and would couple high-level module/schema review with thousands of lines of early code.
   - *Accepted trade-off:* no compiled binary or automated tests exist in this PR; each implementation subsystem lands cleanly in its own scoped follow-up PR.

## 2. PR change timeline

<!-- Start empty. For each substantive amendment, append the next numbered entry (distinguishing proposed vs. approved). Use the same three subjects as the initial plan; include only those affected. -->

### [001]: Load full-modality local model runtime in-process (Approved)

Supersedes the text-only `EmbeddingGemma 2` (270M) and text-only `Summarizer` baseline in [1. Initial plan](#1-initial-plan) based on review feedback requiring the local model runtime to load all modalities from v1.

- **Acceptance demo:**
  - **Multimodal ingestion and cross-modal text retrieval (aligns with [blog §1.1](https://blog.b1indsight.dev/posts/2026_rag/#11-文档处理)):** `agent-planner` calls `memory_save` with a Markdown note plus a PNG architecture diagram (or 16 kHz audio memo / short video clip). The ingestion worker stores the raw asset in the content-addressed local blob store (recorded in `media_assets`), encodes the media directly into the unified 768-dim vector space using full-modality `EmbeddingGemma 2` (without text task prefixes), and invokes the in-process multimodal local LLM to generate a structured `media_caption` (converting tables/charts to Markdown when possible) indexed into BM25 `lexical_tokens`. When `agent-reviewer` runs `memory_query` with `scope: "long_term", mode: "hybrid", query_modality: "text"`, the diagram/audio chunk is recalled via both cross-modal `pgvector` similarity and BM25 on `media_caption`, reranked by text-only `jina-reranker-v3.5` using its `media_caption` surrogate, and returned with both its `<memory_block>` metadata/caption and the original `media_attachments[]` reference so the calling agent can inspect the original image/media directly.
  - **Pure non-text query routing:** when an agent calls `memory_query` with `query_modality: "image"` (or `"audio"` / `"video"`) and no companion text `query`, the server encodes the query media natively via full-modality `EmbeddingGemma 2`, runs metadata-filtered cross-modal `pgvector` retrieval, skips text-only BM25 and text-only `jina-reranker-v3.5`, and returns `degraded: false, rerank_skipped_reason: "non_text_query_without_text_surrogate"` (unless the caller also passes a companion text `query` or sets `enable_query_captioning: true` to synthesize a text query surrogate via the local multimodal LLM before hybrid+rerank).
  - **Media validation boundary:** submitting an unsupported MIME type or an asset exceeding configured limits (max image bytes, max audio duration ~5.5 min per 8K chunk window, or max video frames) fails deterministically before tensor allocation with `UNSUPPORTED_MEDIA_FORMAT` or `MEDIA_PAYLOAD_TOO_LARGE`.

- **Cross-module interface and behavior:**
  - **`tachikoma-models` (full-modality in-process runtime):**
    - **`EmbeddingGemma 2` (full 740M load, Apache 2.0):** loads all three modular components in process memory—**270M text/code backbone + 170M vision encoder + 300M audio encoder** (~1.5 GB in BF16)—sharing one 8,192-token window and one L2-normalized 768-dim vector space. Precision remains **BF16 or FP32** (never FP16). Input normalization at the model boundary: images (JPEG/PNG/WebP; default 280 tokens/image, configurable 70–1,120), video (default 1 fps frame sampling, ~140 tokens/frame), audio (resampled to mono 16 kHz from 16–48 kHz sources, ~25 tokens/sec). Asymmetric task prefixes (`task: search result | query: ...` and `title: {title|none} | text: ...`) apply to **pure text only**; non-text inputs omit text prefixes.
    - **Local multimodal LLM (`Summarizer`):** loads an in-process multimodal (text + vision + audio) local instruct checkpoint (configured via local model path) responsible for both blackboard auto-summarization (including referenced media attachments) and ingestion-time media OCR/captioning/transcription (`describe_media`).
    - **`jina-reranker-v3.5` (strictly text-only boundary):** remains a text-only Qwen3-0.6B LBNL listwise reranker + `projector.safetensors` (`CC-BY-NC-4.0`). Multimodal candidates enter reranking via their `media_caption` text surrogate when a text query is available; pure non-text queries without text surrogates bypass `jina-reranker-v3.5` cleanly.
    - **Inference Resource Governor:** accounts for resident RAM/VRAM across all three `EmbeddingGemma 2` encoders (740M) + `jina-reranker-v3.5` (0.6B) + multimodal summarizer, runs media decoding/resampling on bounded blocking worker threads before GPU/CPU tensor allocation, and preserves interactive query preemption over background captioning/summarization.
  - **`tachikoma-core` revised trait contracts:**
    ```rust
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
        Image { mime_type: String, bytes: Vec<u8>, token_budget: Option<u32> },
        Audio { mime_type: String, pcm_16k_mono: Vec<f32> },
        VideoFrames { fps: f32, frames_rgb_bytes: Vec<Vec<u8>> },
    }

    pub struct ModalityInput {
        /// Used only for pure-text document framing ("title: {title|none} | text: ...").
        pub title: Option<String>,
        pub parts: Vec<ModalityPart>,
    }

    pub struct MediaDescription {
        pub caption_markdown: String,
        pub extracted_tags: Vec<String>,
    }

    #[async_trait]
    pub trait Embedder: Send + Sync {
        fn dimension(&self) -> usize;
        /// Encodes text (with query task prefix) or non-text/mixed query modalities
        /// into the unified L2-normalized 768-dim space.
        async fn embed_query(&self, input: &ModalityInput) -> Result<Vec<f32>, ModelError>;
        /// Encodes text (with title prefix) or non-text/mixed document chunks
        /// into the unified L2-normalized 768-dim space.
        async fn embed_documents(
            &self,
            inputs: &[ModalityInput],
        ) -> Result<Vec<Vec<f32>>, ModelError>;
    }

    #[async_trait]
    pub trait Summarizer: Send + Sync {
        async fn summarize_blackboard(
            &self,
            batch: &SummarizationBatch,
        ) -> Result<DistilledMemory, ModelError>;
        /// Generates textual OCR/table/audio/video descriptions for BM25 indexing
        /// and text-only reranking while preserving the original media asset.
        async fn describe_media(
            &self,
            media: &ModalityPart,
            context_hint: Option<&str>,
        ) -> Result<MediaDescription, ModelError>;
    }
    ```
  - **`tachikoma-blackboard` boundary delta:** `BlackboardEntry` adds optional `attachments: Vec<BlackboardAttachment>` with strict per-entry and global in-memory byte limits; inline bytes are allowed only under a small cap (e.g., screenshots/snippets), while larger media must reference content-addressed local blob URIs so pure process memory remains bounded.
  - **`tachikoma-store-pg` schema delta:**
    ```sql
    -- Metadata and content-addressed storage handles for raw multimodal assets
    CREATE TABLE media_assets (
        asset_id        UUID PRIMARY KEY,
        namespace       TEXT NOT NULL,
        modality        TEXT NOT NULL,            -- 'image' | 'audio' | 'video'
        mime_type       TEXT NOT NULL,
        byte_size       BIGINT NOT NULL,
        sha256          TEXT NOT NULL,
        storage_uri     TEXT NOT NULL,            -- local content-addressed blob path/URI
        duration_ms     INTEGER,
        width           INTEGER,
        height          INTEGER,
        created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
        UNIQUE (namespace, sha256)
    );

    -- Extensions to child_chunks for multimodal embeddings and text surrogates
    ALTER TABLE child_chunks
        ADD COLUMN modality       TEXT NOT NULL DEFAULT 'text',  -- 'text' | 'image' | 'audio' | 'video' | 'mixed'
        ADD COLUMN asset_id       UUID REFERENCES media_assets(asset_id) ON DELETE SET NULL,
        ADD COLUMN media_caption  TEXT;                           -- LLM-generated description indexed into lexical_tokens & reranker
    ```
  - **`tachikoma-mcp` contract delta:** `blackboard_put` and `memory_save` accept optional `attachments[]` (inline base64 under size limit or local blob URI); `memory_query` adds `query_modality`, `query_attachments[]`, and `enable_query_captioning` (default `false`), and `QueryResponse` returns original `media_attachments[]` alongside `<memory_block>` results plus optional `rerank_skipped_reason`.
  - **Follow-up PR split & Phase 3 doc alignment:** full-modality model loading moves into `feat/local-model-runtime`, multimodal asset storage and captioning move into `feat/postgres-hybrid-rag`, and `feat/rag-eval-and-extensions` narrows to Contextual Retrieval and RAG evaluation metrics. Long-lived architecture and walkthrough pages materialized under this approved design:
    - [Architecture Overview](../architecture/overview.md)
    - [Memory Tiers, Storage, and RAG Pipeline](../architecture/memory-and-rag.md)
    - [Local Full-Modality Models and MCP Contract](../architecture/local-models-and-mcp.md)
    - [Multi-Agent Memory Feature Walkthroughs](../feature-walkthroughs/multi-agent-memory-flows.md)

- **Rejected alternatives and reasons:**
  - **Loading only the 270M text backbone of `EmbeddingGemma 2` in v1 (supersedes [1. Initial plan](#1-initial-plan)):** rejected per reviewer requirement to support full-modality local inference from the start, avoiding later breaking rewrites across `Embedder`, `child_chunks`, and MCP schemas and enabling native cross-modal search in the shared 768-dim space immediately.
  - **Adding a fourth dedicated visual reranker (e.g., `jina-reranker-m0`) alongside `jina-reranker-v3.5`:** rejected because a fourth resident local model would significantly increase RAM/VRAM contention alongside full-modality `EmbeddingGemma 2` (740M) and the local multimodal LLM; generating `media_caption` surrogates via the already-loaded multimodal LLM feeds both BM25 and `jina-reranker-v3.5` while still returning original raw media to the calling agent.
  - **Storing raw image/audio/video binary blobs inside PostgreSQL `BYTEA` columns or unbounded blackboard RAM:** rejected because large media blobs inflate PostgreSQL WAL/vacuum overhead and risk OOMing the pure in-process blackboard; storing content-addressed local blob URIs in `media_assets` with strict inline byte caps preserves transactional metadata without bloating database pages or process memory.
