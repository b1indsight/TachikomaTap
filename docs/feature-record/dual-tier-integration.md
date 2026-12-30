# Dual-tier daemon integration

**Goal**

Run the [multi-agent memory scenarios](multi-agent-rag-memory.md#acceptance-demo)
through one persistent MCP endpoint while retaining the disposable
[Shakespeare demo](runnable-demo-with-shakespeare-tests.md#acceptance-demo-without-model-downloads).
The full service includes the [approved media paths](multi-agent-rag-memory.md#001-load-full-modality-local-model-runtime-in-process-approved).
The optional graph and contextual retrieval experiments remain outside v1.

## Plan

### Acceptance demo

Follow the [resident service walkthrough](../feature-walkthroughs/resident-mcp.md)
to start the daemon with PostgreSQL, local models and persistent asset storage.
Connect three clients in the same namespace. Have the writer publish the note,
the planner flush the session and the reader poll `memory_job_status` with
the returned `job_id` until it succeeds before querying.

```json
{"name":"blackboard_put","arguments":{"namespace":"team","session_id":"s","topic":"database","key":"metric","agent_id":"a","content":"Use inner product for normalized embeddings.","tags":["decision"],"ttl_seconds":1800,"expected_version":0}}
{"name":"blackboard_flush","arguments":{"namespace":"team","session_id":"s"}}
{"name":"memory_query","arguments":{"namespace":"team","session_id":"s","scope":"both","mode":"hybrid","query_modality":"text","query":"Which metric for normalized embeddings?","top_k":10,"rerank":true}}
```

The reader sees a live decision and its durable summary with distinct
tiers and source attribution. Compare the [source IDs and cursor](../feature-walkthroughs/resident-mcp.md#verify-the-endpoint)
across clients. A stale edit fails without moving the cursor.
When summarization is unavailable, job status exposes bounded retries and
the original note remains readable subject to expiry. A restart clears
live state while retaining committed documents and their media. Verify
delete, replacement, namespace isolation, media limits and model failures
through the [MCP contract](../architecture/local-models-and-mcp.md#mcp-tool-surface).
The [evaluation](runnable-demo-with-shakespeare-tests.md#passage-retrieval-and-evaluation)
must still separate speech, parent and answer evidence.

### Cross-module interface and behavior

Follow the [module map](../architecture/overview.md#module-map) and
[memory flows](../architecture/memory-and-rag.md). Integrate the blackboard
lifecycle, dual-tier queries and evaluator independently. Build durable
storage and recursive chunking against the resulting contracts. Connect
the local inference runtime to consolidation and media ingestion, then
verify daemon startup, restart and shutdown with independent MCP clients.
Keep job transitions in the ingestion and consolidation workers, model
scheduling in the runtime and atomic revision changes in the store.
Preserve explicit spans, exact-search fixtures and the model-free example.
Update operator instructions and the [walkthrough](../feature-walkthroughs/multi-agent-memory-flows.md)
as each path becomes available.

### Rejected alternatives and reasons

Running inference inside a blackboard write would couple live sync latency
to model availability. Persisting the blackboard would violate the restart
boundary. Requiring production indexes or checkpoints for the disposable
example would remove its lightweight acceptance path.
