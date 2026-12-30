# TachikomaTap Architecture Overview

TachikomaTap is a single-daemon Rust MCP server providing shared external memory for multi-agent systems. It combines a volatile **pure in-process memory blackboard** for live context synchronization with a durable **PostgreSQL + `pgvector` + BM25** long-term knowledge store modeled on the hybrid RAG architecture in [2026的RAG](https://blog.b1indsight.dev/posts/2026_rag/). All machine learning inference—embeddings, listwise reranking, and multimodal summarization/captioning—runs locally inside the server process.

## Runnable text demo

The [Shakespeare example](../../crates/tachikoma-mcp/examples/shakespeare/main.rs)
implements a text subset of the target design below. Two independent MCP
clients share one loopback HTTP listener. Each daemon owns one in-memory
blackboard and a bounded ingestion worker. Restarting it creates a fresh
blackboard and reconnects to the same temporary PostgreSQL cluster.
Each demo run starts with a new schema. A persistent daemon upgrades
[earlier schemas](memory-and-rag.md#implemented-text-storage) in place.
The [runtime constructors](../feature-walkthroughs/multi-agent-memory-flows.md#flow-3-automatic-blackboard-summarization-into-long-term-memory)
add a bounded consolidation worker and share model scheduling across both
writers and interactive retrieval.

The workspace crates share contracts in `tachikoma-core`. The example owns the
corpus, annotations and disposable cluster. `tachikoma-mcp` wires the
blackboard, store and optional text models into `tachikoma-rag`. Clients
can pass ordered `spans` to `memory_save`, each with an exclusive UTF-8 byte
end and metadata. A newline separates successive spans. With no spans the
recursive splitter builds parents and children. A span inherits the title unless it supplies
its own `heading_path`. The corpus adapter builds the path from play, act,
scene and speaker. RAG tokenizes path and passage together for BM25 and
submits (path, text) pairs in order for document encoding. The encoder
keys cached batches by the complete formatted inputs. Jina scores the
raw passages. Names of plays and speakers are specific to the adapter.

RAG validates span coverage and any `overlap_prefix_len` before embedding.
An overlap counts Unicode characters and must match the previous span's
suffix while leaving new text. A zero overlap preserves the separating newline.
The store reserves a stable parent ID per namespace and source, then
replaces all child rows and marks the job successful in one transaction.
Each child carries the source ID plus its one-based position as its passage
ID. Job status includes committed IDs and an embedding count. Unfinished
jobs are marked failed on startup because their payloads lived in RAM.

The demo supports long-term metadata lookup and lexical text search.
PostgreSQL computes [BM25](../../crates/tachikoma-store-pg/src/bm25.sql)
over filtered rows. Live notes score by the fraction of query words matched.
Plain lexical queries compare those raw scores across both tiers.
For vector, hybrid or reranked queries, RAG [merges by rank](memory-and-rag.md#dual-tier-text-results)
because coverage and model scores use different scales. Only durable
passages are sent to the reranker. The best hit appears last.

After the final cutoff, RAG keeps the individual hits in `blocks`.
It selects the highest-scoring citation per long-term document and loads
all selected parents in one namespace-scoped read. PostgreSQL reconstructs
each parent from its ordered children, removing declared prefix overlaps.
The committed job ID pins this read to the revision used for ranking.
A concurrent replacement that invalidates the selected revision causes a
storage error and the client can repeat the query. RAG escapes and formats
the parent title, source, winning citation, score and full text once per
parent. Live notes stay separate. Both lists put the highest score last.

With the `models` feature, the evaluation daemon hosts `tachikoma-models`
through PyO3. It loads EmbeddingGemma 2's text path and Jina Reranker v3.5.
The store filters by namespace and parent metadata, then scores normalized
768-dimensional PostgreSQL arrays by exact inner product in Rust. The
single-writer store caches one filtered set of vectors in RAM. A different
namespace, filter or model requires a reload. Replacement invalidates the
cache under the same lock as the transaction. Hybrid
queries fuse lexical and dense top-50 lists by passage ID with reciprocal
rank fusion (constant 60). Optional reranking scores the best 50 before
the final cutoff. Distinct speeches from the same scene can all qualify.
The response includes candidate ranks, fusion and reranker scores. A
reranking failure preserves the previous ordering and marks degradation.
The benchmark rejects degraded runs. Its comparison of intact and
split questions lives in the [example client](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/decompose.rs).
The client sends separate hybrid requests for two search targets, then merges
the ranked lists by passage ID. The server receives ordinary requests and
has no access to the question types or reference answers.

The demo omits
native vector and BM25 indexes and automatic summaries. The daemon supports
[media on live notes](../feature-walkthroughs/blackboard-sync.md#share-original-media).
The runtime constructors support [durable originals and cross-modal search](../feature-walkthroughs/postgres-memory.md#save-and-query-original-media).
MCP passes the same media store and model scheduler to both writers and
interactive retrieval. RAG depends on core traits for all three adapters.

## System Topology

```mermaid
flowchart LR
    A1["Agent A (MCP Client)"] -->|Streamable HTTP| MCP["tachikoma-mcp"]
    A2["Agent B (MCP Client)"] -->|Streamable HTTP| MCP
    A3["Agent C (MCP Client)"] -->|Streamable HTTP| MCP

    MCP --> MEDIA["tachikoma-media (local originals)"]
    MEDIA -.-> CORE
    MCP --> BB["tachikoma-blackboard (In-Process RAM)"]
    MCP --> RAG["tachikoma-rag (Ingestion & Retrieval)"]

    BB -->|"Consolidation Triggers"| RAG
    RAG --> MODELS["tachikoma-models (Full-Modality Local Runtime)"]
    RAG --> PG["tachikoma-store-pg (PostgreSQL + pgvector + BM25)"]
    RAG -->|"ModelMedia"| MEDIA
    MEDIA --> BLOB["Local Content-Addressed Blob Store"]

    MCP -.-> CORE["tachikoma-core"]
    BB -.-> CORE
    RAG -.-> CORE
    MODELS -.-> CORE
    PG -.-> CORE
```

## Single-Daemon Deployment Model

The [resident binary](../../crates/tachikoma-mcp/src/bin/tachikoma-tap/main.rs)
in `tachikoma-mcp` reads the [operator settings](../feature-walkthroughs/resident-mcp.md),
reserves the loopback address with `Endpoint::bind`, opens one persistent
LocalMedia and loads one FullModels. `Daemon::production_on` opens PgStore
in indexed mode before listening on the reserved socket. Embedded callers
can still use `Daemon::production_at` or the ephemeral constructors.
On Linux, `BoundEndpoint` holds a per-address abstract Unix socket through
the transition to listening. This coordinates explicit reservations across
service processes in the same network namespace during TCP address reuse.
SIGINT, SIGTERM or permanent store session loss lead through
`Daemon::run_until` to the [shared drain](local-models-and-mcp.md).
The process exits on session loss so a supervisor can restart it.

1. **Shared pure in-process blackboard:** Multiple concurrent agents read and write the same live short-term state in process memory with optimistic concurrency control. Per-client stdio processes cannot share in-process memory.
2. **Single resident model footprint:** Full-modality `EmbeddingGemma 2` (740M), `jina-reranker-v3.5` (0.6B + MLP projector), and the local multimodal summarization LLM are loaded once at daemon startup and shared across all connected agents behind an internal compute governor.
3. **Optional future stdio bridge:** Clients restricted to stdio MCP can connect via a thin forwarding proxy to the local Streamable HTTP daemon without duplicating memory or model weights.

## Module Map

The seven workspace crates share contracts in `tachikoma-core`. Lower layers have no dependency on orchestration or transport.

| Module (crate) | Responsibility | Direct dependencies | Boundary inputs / outputs |
| --- | --- | --- | --- |
| `tachikoma-core` | Shared domain models, IDs, structured error codes, configuration types, and cross-module traits (`BlackboardStore`, `LongTermStore`, `Embedder`, `Reranker`, `Summarizer`, `Chunker`, `ContextFormatter`). | None | Typed domain structs, modality enums, trait interfaces, error taxonomy. |
| `tachikoma-media` | Validate original bytes and publish immutable, namespace-scoped local blobs on bounded blocking workers. | `tachikoma-core` | `LocalMedia` implements `MediaStore` for passive storage, `MediaResolver` for summary inputs and `ModelMedia` for full runtime admission. |
| `tachikoma-blackboard` | Pure in-process concurrent short-term memory partitioned by `(namespace, session_id, topic, key)` with CAS versioning, monotonic `session_cursor`, TTL/capacity eviction, byte-capped media attachment handles, lightweight lexical matching, and [bounded consolidation claims](memory-and-rag.md#consolidation-triggers). | `tachikoma-core` | `BlackboardEntry`, `SyncPage`, `BlackboardQuery`, `ConsolidationSource`, `SummaryBatch`. |
| `tachikoma-models` | In-process loading, input normalization, and priority-governed execution of full-modality `EmbeddingGemma 2` (740M), text-only `jina-reranker-v3.5` (Qwen3-0.6B + `projector.safetensors`), and a local multimodal summarization/captioning LLM. | `tachikoma-core` | `ModalityInput` -> normalized 768-dim vectors; `(query, candidates)` -> listwise scores; `SummarizationBatch` / `ModalityPart` -> `DistilledMemory` / `MediaDescription`. |
| `tachikoma-rag` | End-to-end orchestration of direct ingestion, asynchronous blackboard auto-summarization (`ConsolidationWorker`), recursive Parent-Child chunking, agent-routed retrieval, RRF (`k=60`), listwise reranking, Parent-Child aggregation, overlap stitching, and tail-weighted `<memory_block>` formatting. | `tachikoma-core` (depends on stores and models via traits) | `MemorySaveRequest`, `SummaryBatch`, `MemoryQuery` -> `MemoryJobReceipt`, `QueryResponse`. |
| `tachikoma-store-pg` | Transactional PostgreSQL persistence for documents, media assets, Parent-Child chunks, summary provenance, `jobs`, `pgvector` HNSW inner-product search, CJK-aware BM25 lexical search, and metadata filtering. | `tachikoma-core` | SQL migrations, atomic document upsert/delete, ranked candidate lists, parent/neighbor chunk fetches, job state transitions. |
| `tachikoma-mcp` | Daemon lifecycle, Streamable HTTP MCP transport (`rmcp` + `axum`), schema validation, attachment size gating, request routing, and graceful shutdown (bounded draining of in-flight consolidation jobs). | `tachikoma-core`, `tachikoma-blackboard`, `tachikoma-media`, `tachikoma-models`, `tachikoma-rag`, `tachikoma-store-pg` | MCP JSON-RPC tool requests/responses and structured error envelopes. |

## Cross-Cutting Invariants

- **Durability boundary:** Short-term blackboard state lives strictly in process RAM and resets to empty on daemon restart. Long-term knowledge commits atomically in PostgreSQL, while raw binary media payloads reside in a local content-addressed blob directory referenced by `media_assets.storage_uri`.
- **Inference priority governance:** The scheduler selects interactive queries ahead of queued background work at dispatch boundaries. An active native call runs to completion.
- **Modality bridging:** Full-modality `EmbeddingGemma 2` encodes text, images, audio, and video into one 768-dim space, while `jina-reranker-v3.5` is strictly text-only. Multimodal long-term chunks store both a native cross-modal vector and an LLM-generated `media_caption` text surrogate so they participate in BM25 and text reranking while returning original media references to calling agents.
- **Licensing isolation:** `EmbeddingGemma 2` is licensed under Apache 2.0, whereas `jina-reranker-v3.5` carries a `CC-BY-NC-4.0` (non-commercial) license. Isolating reranking behind `tachikoma_core::Reranker` enables commercial deployments to swap in an Apache-2.0 reranker (such as `Qwen3-Reranker-4B`) without modifying storage, RAG orchestration, or MCP contracts.
- **Explicit v1 non-goals:** No knowledge graph or entity-relation tables (GraphRAG / Graphiti) are built in v1. Temporal and provenance fields (`valid_from`, `valid_until`, `recorded_at`, `source_id`) are reserved in PostgreSQL so a bitemporal graph layer can be added later without schema breakage.

## Implementation status

The [resident service](../feature-walkthroughs/resident-mcp.md) includes live
sync, automatic and manual consolidation, transactional ingestion, native
indexes, multimodal retrieval and parent context. The
[Shakespeare evaluation](../feature-walkthroughs/shakespeare/README.md)
remains an optional, separate text workflow. Contextual retrieval with
prefix caching, graph retrieval and a stdio bridge remain future work.

## Related Documents

- [Memory Tiers, Storage, and RAG Pipeline](./memory-and-rag.md)
- [Local Full-Modality Models and MCP Contract](./local-models-and-mcp.md)
- [Multi-Agent Memory Feature Walkthroughs](../feature-walkthroughs/multi-agent-memory-flows.md)
- [Feature Record: Multi-Agent Dual-Tier RAG Memory](../feature-record/multi-agent-rag-memory.md)
