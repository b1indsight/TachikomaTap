# Blackboard lifecycle and MCP sync

**Goal**

Let clients share, filter and retire live text notes in [scenario A](multi-agent-rag-memory.md#scenario-a-direct-multi-agent-short-term-context-sync-and-conflict--volatility-boundaries).
Keep the Shakespeare demo, lexical search and restart behavior. Long-term storage,
media, models, consolidation and flush belong to separate changes.

## Plan

### Acceptance demo

Start an empty daemon. Follow the [two-client walkthrough](../feature-walkthroughs/blackboard-sync.md) with these calls.

```jsonl
{"name":"blackboard_put","arguments":{"namespace":"team","session_id":"s","topic":"db","key":"ip","agent_id":"a","content":"Use inner product","tags":["pg","decision"],"ttl_seconds":1800,"expected_version":0}}
{"name":"blackboard_sync","arguments":{"namespace":"team","session_id":"s","topic":"db","tags":["decision"],"since_cursor":0,"limit":1}}
{"name":"blackboard_delete","arguments":{"namespace":"team","session_id":"s","topic":"db","key":"ip","expected_version":2}}
{"name":"blackboard_delete","arguments":{"namespace":"team","session_id":"s","topic":"db","key":"ip","expected_version":1}}
```

The second client sees version 1 with both tags at cursor 1. The stale delete
reports `CONFLICT_VERSION_MISMATCH` (expected 2, actual 1). The retry returns
`deleted: true` at cursor 2. Sync now returns an empty page at 2, and a restart
returns cursor 0. Other namespaces and sessions retain independent histories.

- Interleave matches with other topics and tags. A one-entry page stops at
  the returned cursor if another match exists, then advances to the session
  cursor on the last page, including empty pages.
- Race conditional updates and deletes against the same version. Exactly one
  succeeds and advances the cursor. A missing key has version zero and an
  unconditional repeat delete does nothing.
- After deletion, expiry or LRU eviction, recreate the same key with
  `expected_version: 0`. Retrying an old conditional delete or update must
  report a conflict and preserve the replacement ID, content and cursor.
- Reject zero or excessive TTL and notes too large to fit without disturbing
  live notes. Expired entries disappear on access and during idle sweeps.
  Fill session and global entry and byte budgets separately. Reads through
  sync and search protect returned entries from least-recently-used eviction.

### Cross-module interface and behavior

- `tachikoma-core` adds default-empty `tags: Vec<String>` to `Put` and
  `SyncRequest`, returned tags to `Entry` and optional `topic` to sync.
  `BlackboardStore` exposes fallible `put(Put)` and `delete(Delete)` with
  structured write errors. Delete accepts an optional version and returns
  `deleted` and `session_cursor`. Keep search and existing MCP payloads compatible.
- [Blackboard](../architecture/memory-and-rag.md#1-short-term-memory-pure-in-process-blackboard-tachikoma-blackboard)
  owns atomic version checks, cursor advancement, TTL, capacity and recency.
  Sync returns current live entries matching the exact topic and all requested
  tags. Only successful puts and explicit removals advance the cursor.
  Each put uses that cursor as its version so a session never reuses a version
  during the daemon lifetime. Callers use the returned version for retries.
  Retain empty session cursors under a separate history budget. Reject new
  sessions at exhaustion while preserving existing sessions and their notes.
- [MCP](../architecture/local-models-and-mcp.md) validates request fields,
  maps write errors and runs one periodic sweeper per daemon. The put receipt
  keeps `consolidation_scheduled: false` until consolidation is integrated.

### Rejected alternatives and reasons

Filtering truncated pages can miss matches or report extra pages. Keeping
a mutation log for deletions would retain obsolete data beyond live entry
budgets. Clients needing a fresh view can sync from zero. Lazy expiry alone
leaves idle sessions resident indefinitely. Independent session locks would
require additional coordination for atomic global eviction.
