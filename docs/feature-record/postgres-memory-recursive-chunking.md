# Indexed PostgreSQL memory and recursive text chunks

Implement the durable text slice of [dual-tier integration](dual-tier-integration.md)
and [multi-agent memory](multi-agent-rag-memory.md). Model adapters, media,
summarization and the resident CLI remain separate work.

## Plan

### Acceptance demo

Start a production daemon against a private PostgreSQL database with vector
and pg_textsearch enabled, a normalized 768-dimensional encoder and small
parent and child budgets with overlap. Call these MCP tools in order,
waiting for the returned job to succeed before querying.

```js
const key = { namespace: "lab", source_id: "notes" }
const job = await memory_save({...key, title: "Guide", agent_id: "a",
  tags: ["db"], metadata: {edition: 2}, valid_from: "2025-01-01T00:00:00Z",
  content: "# Intro\n中文检索 Rust 🧭\n\n- 检索说明\n- 查询步骤\n# Next\n检索 API"})
await memory_job_status({job_id: job.job_id})
await memory_query({namespace: "lab", scope: "long_term", mode: "hybrid",
  query: "检索 Rust", filters: {tags: ["db"], metadata: {edition: 2}}, top_k: 10})
await memory_delete({namespace: "lab", document_id: job.document_id})
await memory_delete(key)
```

Expect multiple ordered children with heading paths and stable parent IDs.
The strongest citation for each selected parent frames its complete text once,
without repeated overlap or broken Unicode, strongest last. Test numeric ties
at cutoffs, ID and tag isolation, both native index plans and restart.
A failed replacement leaves the old revision intact. A successful one removes
old hits and stale parent reads fail. Concurrent saves and deletion cannot
resurrect old chunks. Delete reports one document and its child count, then
zeroes. Missing extensions and incompatible embeddings fail explicitly.
Upgrade populated demo tables without losing jobs, explicit spans, citations
or the extension-free exact search path.

### Cross-module interface and behavior

- Core extends Save with tags and validity, Filters with tags and document
  and source IDs, and LongTermStore with namespace-scoped deletion and
  revision-pinned parent lookup. Keep passage IDs and scored child evidence.
- RAG accepts configurable parent, child and overlap character budgets for
  implicit splits, keeps explicit span validation and owns context selection.
- PgStore exposes explicit production startup alongside demo connect. It owns
  transactional version upgrades, model compatibility, indexed candidates,
  atomic source replacement, job state and deletion. Rust tokenization feeds
  both writes and queries. Preserve the old single parent for explicit spans.
- MCP exposes configured startup and memory_delete with exactly one selector,
  returning deleted_documents and deleted_chunks. Update the
  [storage map](../architecture/memory-and-rag.md), [MCP contract](../architecture/local-models-and-mcp.md)
  and add a [walkthrough](../feature-walkthroughs/postgres-memory.md).

### Rejected alternatives and reasons

A silent exact fallback hides broken deployment and cannot prove native index
use. Independent vector and lexical services complicate rollback and deletion.
Fixed byte windows can split both headings and UTF-8. Document-only expansion
loses locality on long inputs. Explicit span callers retain their own boundaries.
