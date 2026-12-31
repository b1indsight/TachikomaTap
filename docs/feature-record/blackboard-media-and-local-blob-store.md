# Blackboard media and local blob storage

**Goal**

Let agents share validated originals through live notes and let future
ingestion, query and summary workers use the same media boundary. This
slice of [dual-tier integration](dual-tier-integration.md) leaves durable
SQL metadata, model inputs, retrieval, summary jobs and CLI wiring separate.

## Plan

### Acceptance demo

With two clients connected to a model-free daemon using a private blob
directory, submit this tool call and poll from the other client.

```json
{"name":"blackboard_put","arguments":{"namespace":"team","session_id":"s","topic":"db","key":"diagram","agent_id":"a","content":"Layout","ttl_seconds":60,"expected_version":0,"attachments":[{"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="}]}}
{"name":"blackboard_sync","arguments":{"namespace":"team","session_id":"s","since_cursor":0}}
```

The first version is 1. Sync returns a PNG reference that reads back
byte-for-byte. Retry with the returned URI and version, then try a stale
version, a foreign namespace, a mismatched MIME and an oversized batch.
Rejections preserve the live revision and cursor. Check the same behavior
with JPEG, static WebP, PCM WAV and short YUV4MPEG2 video, including a
stream import above the inline ceiling. Check malformed data, exact
limits, simultaneous duplicate imports, storage exhaustion and corrupt
or nonlocal references. A restart clears live notes and retains originals
in the configured directory. Exercise session and global eviction, expiry,
replacement, cancellation and exact acknowledgement while a snapshot still
holds a readable reference. Keep the [text walkthrough](../feature-walkthroughs/blackboard-sync.md)
working.

### Cross-module interface and behavior

- Core owns attachment inputs (MIME with one of base64 or URI), validated
  references, errors and the async media contract. Put distinguishes wire
  inputs from accepted attachments. Entry carries references through sync
  and consolidation.
- A local media adapter implements bounded batch validation and publication,
  stream import and capped reads by namespace and content digest. Reject
  invalid batches before publication. Keep originals immutable within a
  bounded directory shared across restarts. Limit concurrent blocking work.
- MCP applies the [input contract](../architecture/local-models-and-mcp.md#attachment-input-contract)
  before committing a note. The board alone owns version checks, cursors,
  scheduling and [live budgets](../architecture/memory-and-rag.md#eviction-and-attachment-bounds).
  Count handles against payload capacity. Omitted attachments retain the
  text-only wire shape. Document the adapter, operations and lifecycle in
  the [module map](../architecture/overview.md) and walkthrough.

### Rejected alternatives and reasons

Retaining inline originals on the board multiplies memory across polls
and outstanding snapshots. Publishing even small originals costs disk
space but keeps those copies small. Accepting arbitrary paths or fetching
URLs would bypass the configured storage boundary. Deleting blobs on live
eviction would break outstanding snapshots and other users of the same
digest. Refuse new unique content at capacity until operator maintenance.
