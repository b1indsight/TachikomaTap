# Runnable Shakespeare memory demo

**Goal**

Let two MCP clients share a reading note, save Shakespeare passages and retrieve
the right passage after a server restart. The repository currently describes
these [memory flows](../feature-walkthroughs/multi-agent-memory-flows.md) but
has no executable entry point. This demo covers the text paths of flows 1, 2
and 4. It does not measure model quality or implement the full server.

## Plan

### Acceptance demo

With Rust and PostgreSQL server tools on the path, run the following from the
repository root as an ordinary user.

```sh
cargo run --example shakespeare
```

The example starts a private, disposable PostgreSQL cluster and a loopback
Streamable HTTP server on an available port. Two independent MCP clients use
the same namespace and session. The example prints the actual returned passages,
their sources and the checks below, exits nonzero on a mismatch or timeout,
and stops its own services. It needs no existing database, model weights or
network access to fetch the corpus. A second run starts clean.

1. The reader publishes a note about sleep via `blackboard_put` with
   `expected_version: 0`. The editor sees version 1 once via `blackboard_sync`
   from cursor 0, then no changes from cursor 1. A stale create returns
   `CONFLICT_VERSION_MISMATCH` with expected 0 and actual 1. The original
   note and cursor survive. A different session cannot see the note.
2. The reader calls `memory_save` for three bundled, attributed English
   excerpts. Each has a stable source ID and play, act and scene metadata.
   Poll `memory_job_status` until each job succeeds before querying. Show
   the job error and stop if ingestion fails.
3. The editor sends this `tools/call` payload. Both Hamlet and Macbeth
   mention sleep. The extra term distinguishes the passage in Hamlet.

```json
{
  "name": "memory_query",
  "arguments": {
    "namespace": "shakespeare",
    "scope": "long_term",
    "mode": "lexical_bm25",
    "query_modality": "text",
    "query": "sleep perchance",
    "top_k": 2,
    "rerank": false
  }
}
```

The last and highest-scoring `<memory_block>` in `formatted_context` must
match the last item in `blocks`. Check the returned text and source against
these independent expectations, using a top-one limit for the other queries.

| Query | Expected best source | Passage contains |
| --- | --- | --- |
| `sleep perchance` | `hamlet-3-1` | To sleep, perchance to dream |
| `murder sleep` | `macbeth-2-2` | Macbeth does murder sleep |
| `rose sweet` | `romeo-and-juliet-2-2` | smell as sweet |

4. Repeat the sleep query with `scope: "both"`, the shared session and room
   for all hits. Show the live note and saved passages with distinct tier
   labels. An exact metadata lookup for Macbeth returns only its passage.
   An unrelated term or a different namespace returns no long-term hits.
5. Restart the daemon against the same database, reconnect both clients and
   repeat the reads before any writes. Sync returns no entries and cursor 0.
   The three source checks still pass. A behavior test also re-saves identical
   content and then replaces a passage under the same source ID, checking for
   duplicates and stale matches.

### Cross-module interface and behavior

Use the [Rust module boundaries](../architecture/overview.md#module-map) and
the [MCP tool fields](../architecture/local-models-and-mcp.md#mcp-tool-surface).
The example owns the corpus and expectations. It talks to the same daemon as
other clients, with no direct database writes or play-specific server logic.

- `tachikoma-mcp` hosts the five tools above with `rmcp` and `axum`.
  It validates text-only inputs and exposes only supported capabilities.
  Unsupported query routes, including vector, hybrid and reranking requests,
  return `INVALID_QUERY_ROUTING`. Attachments are rejected at the boundary.
- `tachikoma-core` defines the shared request, response, error and store
  contracts. `tachikoma-blackboard` owns in-process key isolation, version
  checks, session cursors and TTL. Writes return `consolidation_scheduled: false`.
  Automatic summarization and capacity eviction are outside the demo.
- `tachikoma-rag` accepts a text save, returns a queued job receipt and
  runs ingestion in a bounded worker. It routes queries through the core
  store contracts, combines tier results and formats source-labelled blocks
  in ascending score order. Each short excerpt fits one parent and one child.
- `tachikoma-store-pg` owns job transitions, atomic replacement keyed by
  `(namespace, source_id)`, metadata filtering and BM25 scoring over stored
  text. Use an isolated demo schema and compute BM25 with ordinary PostgreSQL
  SQL for this small corpus. This avoids extension installation and full
  model startup, at the cost of scanning the eligible passages on each query.
  It leaves the [production index and vector design](../architecture/memory-and-rag.md#indexing-strategy)
  unchanged. No existing data or clients require migration.

Add the entry command and prerequisites to the README, distinguish the demo
profile in the architecture overview, and link the Shakespeare walkthrough and
its automated behavior test from the existing flows.

### Rejected alternatives and reasons

- A search over files alone cannot demonstrate independent clients sharing
  live state or the different restart behavior of the two tiers.
- Requiring the full multimodal runtime and native search extensions would
  make three short text lookups depend on model downloads and custom database
  setup. The selected lexical route exercises real ranking and persistence
  while leaving semantic search, reranking and media handling untested.
