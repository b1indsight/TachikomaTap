# Durable blackboard consolidation

**Goal**

Implement [Scenario B](multi-agent-rag-memory.md#scenario-b-long-term-internalization-direct-save--automatic-llm-summarization)
in the [dual-tier daemon](dual-tier-integration.md). Agents can follow a
captured batch through retries to a searchable summary while continuing to
share live notes. Direct multimodal save and query, media indexes and the
operator CLI remain separate work.

## Plan

### Acceptance demo

Connect two independent MCP clients to a daemon sharing one model runtime,
persistent media and an isolated PostgreSQL database. Below the count and
token thresholds, have the first client put a decision and the second flush it.

```json
{"name":"blackboard_put","arguments":{"namespace":"team","session_id":"s","topic":"database","key":"metric","agent_id":"a","content":"Use inner product for normalized embeddings.","ttl_seconds":1800,"expected_version":0}}
{"name":"blackboard_flush","arguments":{"namespace":"team","session_id":"s","topics":["database"]}}
{"name":"memory_job_status","arguments":{"job_id":"<returned UUID>"}}
{"name":"memory_query","arguments":{"namespace":"team","session_id":"s","scope":"both","mode":"hybrid","query":"inner product","top_k":10,"rerank":true}}
```

- The put reports scheduling enabled. Flush returns a durable job ID and
  one captured entry. Empty selection (including an empty topic list) returns
  zero and a null ID. Full capacity returns JOB_QUEUE_SATURATED without a
  reservation. Invalid selectors fail. Passive daemons report disabled.
- Poll for blackboard_consolidate success. Expect live and durable blocks,
  exact namespace, session, entry IDs, versions and attachment descriptors.
  Repeat with validated image, audio and video originals. Exercise automatic
  count and timed capture, concurrent edits during blocked inference, and
  independent interactive retrieval. A later edit remains eligible. Confirm
  distinct sessions and namespaces, and reject direct overwrite of a summary.
- Inject busy, invalid provenance and embedding failures. Observe a diagnostic,
  retry_pending, increasing attempts, bounded failure without automatic
  recapture, then recovery by explicit flush or a fresh version. Delete a
  pending document and verify no late commit. Stop with stalled work and
  restart. Only committed memories survive. Historical receipts remain
  readable, abandoned work fails, and direct saves still replace atomically.
  Hold a job lock through both start and failure timeouts. Release it and
  verify convergence without restart. Block a query across shutdown and
  verify the private database lock can be acquired independently.
  During retry backoff, publish identical text from a different namespace
  and verify all three injected failures still affect the original entry.
- Exercise exact and one-byte-over text budgets with UTF-8 and allocated
  capacity. A single oversized item fails once. Check unrepresentable source
  fields, panic isolation, permit release, PCM samples and both video ranges.
- Reject publication and retry takeover from a second connection. Fence
  attempt transitions by backend identity, ordinal and database time.
  Compare the retrieved block to the reserved revisions even when the
  owner supplies conflicting metadata. Reject inconsistent bindings and
  reuse a successful receipt for the same immutable snapshot. Reject a v4 upgrade while
  a v3 writer is active. Verify rollback and exactly one upgrade when two
  v4 clients retry together. Compare historical receipts on both clients.
- Reject a foreign final attachment from a custom producer before any
  descriptor leaves the snapshot. Check both automatic and manual claims.
  Release manual claims outside the requested namespace, session or topic
  set before reserving, reading media or running inference.
  Return an empty receipt for no match. Reject a malformed empty claim
  permanently on both trigger paths.
  Verify a fixed source ID across JSON map implementations and reproduce
  the original receipt after publication.
- Terminate a backend with both workers active. Verify bounded exit,
  recovery of live versions and preservation of previously committed jobs.
  A put reports a sent or coalesced wake only while the scanner is live.
  Hold a cancelled summary through cleanup. Check immediate lock acquisition
  after successful shutdown and an explicit error beyond the deadline.
  Report an unconfirmed unlock after disconnection and preserve other
  sessions' shared locks. Drop the daemon while a summary and query are
  paused, resume both and verify publication, query success and lock release.
- Block a direct reservation, a receipt and a synchronous model call
  independently. Check cancellation, continued ingestion, bounded shutdown
  and recovery. Track dispatched work through native completion. Verify
  formatted context limits with local tokenizers. Split oversized summary
  groups at entry boundaries. Keep the whole query and every trace ID
  when shortening candidate excerpts for one listwise pass. Compare
  adapters that accept literal markers with Jina rejecting them in a
  clipped tail. Check byte sharing after trimming multibyte whitespace.

### Cross-module interface and behavior

- Keep [claim semantics](blackboard-summary-triggers-and-snapshots.md) in
  the board. MCP assembles a runtime-enabled production daemon and an exact
  PostgreSQL test variant, passes coalesced wakes to RAG, validates flush
  selectors and bounds shutdown. Preserve text-only and model-free callers.
- RAG owns ConsolidationWorker and flush(namespace, session_id, topics).
  Both triggers use the same bounded admission, durable reservation and
  retry lifecycle. Hold one SummaryBatch through exponential backoff,
  acknowledge after commit, release temporary handoff failures and suppress
  automatic retries after exhaustion. Keep the claim while reconciling
  uncertain outcomes against the durable job. The live board remains volatile.
- Core defines job and storage contracts. Media resolves validated originals
  into model parts. Share one ModelRuntime for interactive text, direct
  ingestion and background summarization and embedding. Bind structured
  output to immutable snapshot revisions. Reuse recursive splitting and
  atomic replacement. Retain the synchronous evaluator path.
- PostgreSQL upgrades jobs and documents in place. Persist kind, provenance,
  attempts and errors through queued, running, retry_pending and terminal
  states. Derive a stable source from scoped revisions. Protect document
  identity across kinds, deletion and stale writers. Recover orphaned jobs
  without disturbing active owners. Replace the hard-coded MCP job kind.
- Update [storage and RAG](../architecture/memory-and-rag.md),
  [MCP](../architecture/local-models-and-mcp.md) and the
  [walkthrough](../feature-walkthroughs/multi-agent-memory-flows.md).

### Rejected alternatives and reasons

Running models on put would tie sync latency to inference. Recapturing on
retry could silently include newer edits. A single mutable session document
would lose unrelated decisions on filtered flushes. Separate ingest queues
with independent job receipts would leave a gap between acknowledgement
and publication. Keeping snapshots in RAM bounds retention and means an
interrupted job fails on restart instead of replaying discarded live data.
