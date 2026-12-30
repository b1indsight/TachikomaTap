# Resident MCP service and acceptance

**Goal**

Give local agents one stable endpoint for the [dual-tier service](dual-tier-integration.md)
and [scenarios A–C and approved 001](multi-agent-rag-memory.md).
Keep the model-free Shakespeare example, historical measurements and optional
retrieval experiments independent of deployment.

## Plan

### Acceptance demo

With a private, extension-enabled database, three verified local packages,
a private persistent directory and the Python environment in the
[operator walkthrough](../feature-walkthroughs/resident-mcp.md), run

```sh
export TACHIKOMA_LISTEN=127.0.0.1:8787 TACHIKOMA_SUMMARY_COUNT=2
cargo run -p tachikoma-mcp --features models --bin tachikoma-tap
```

Today callers must embed the service and discover a random port. Expect
the process to announce http://127.0.0.1:8787/mcp only after initialization.
From three independent Streamable HTTP clients, send the following tool calls.

```json
{"name":"blackboard_put","arguments":{"namespace":"team","session_id":"s","topic":"db","key":"metric","agent_id":"a","content":"Use inner product for normalized embeddings.","tags":["decision"],"ttl_seconds":1800,"expected_version":0}}
{"name":"blackboard_sync","arguments":{"namespace":"team","session_id":"s","since_cursor":0,"limit":10}}
{"name":"blackboard_flush","arguments":{"namespace":"team","session_id":"s"}}
```

Expect version and cursor one, a conflict on stale replay, no new delta,
and no entry in another namespace. Poll the flush receipt and verify
both the live entry and attributed durable result. Trigger automatic
consolidation with two fresh notes. Exercise failed inference and bounded
retry with a controlled runtime. Verify direct ingestion with an uploaded
image, metadata selection, pure media search, replacement and deletion.
Signal the process during work and restart on the same endpoint. Expect a
bounded stop, empty live state, retained committed originals and jobs,
and no abandoned running receipt. Exercise invalid startup and forced drain.
A concurrent startup must leave the final upload slot available. An occupied
port must fail before loading even invalid model packages. Check that the
address is reusable after failed initialization. On Linux, a second service
on the same IP and port must fail before loading dependencies even during
TCP address reuse. Other addresses and ephemeral listeners stay independent.
Initialize MCP with the listener origin and without Origin on both
ephemeral and custom routes.
Expect HTTP 403 for a different origin. Verify that an admitted save with
more than four attachments always reports the count limit before layout
or clock checks.

### Cross-module interface and behavior

The models-gated Rust binary in tachikoma-mcp reads environment settings,
reserves the validated loopback address without listening, opens LocalMedia,
checks writability under its publication lock,
loads FullModels once and passes shared handles, Chunking
and Policy to the existing service. Add a configurable loopback endpoint to
the production runtime constructor path while keeping existing constructors
on ephemeral ports. Listen on the reserved socket once dependencies are
ready. Configure rmcp with its actual HTTP origin and retain Host checks.
PgStore::production owns migrations, locking, checkpoint
checks and interrupted job recovery. Keep routing, scheduling, ingestion and
summary transitions in their [existing modules](../architecture/overview.md).
Delegate termination to Daemon::stop and bound runtime teardown. Report the
failing startup stage without disclosing the connection string. No new schema,
MCP tools, remote access or inference providers.

### Rejected alternatives and reasons

A separate server would duplicate transport and shutdown semantics. Starting
a process per client would lose shared live state and multiply model memory.
Releasing a probe socket would let another process claim the address during
model startup. A fallback to exact search or text-only inference would hide a broken deployment.
Require native indexes and all three packages for this executable, retaining
the inexpensive example for development.
