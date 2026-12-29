# Blackboard summary triggers and snapshots

**Goal**

Give the [Scenario B worker](dual-tier-integration.md) bounded, recoverable
access to live notes pending summarization. Keep the disposable demo, wire
types and stored data intact. Worker scheduling, jobs, MCP, models, storage
and retrieval remain separate integration work.

## Plan

### Acceptance demo

Start a board with automatic thresholds set above two notes and write
two topics in team/s, first design and then db. The existing sync API can
read both but cannot reserve either for a worker. With consolidation enabled,
flush only db and edit that note while its first snapshot is outstanding.

```rust
let db = ["db".to_owned()];
let request = Capture::Flush {
    namespace: "team", session_id: "s", topics: Some(&db),
};
let batch = board.capture(request)?.unwrap();
assert_eq!(batch.snapshot().entries.len(), 1);
assert!(board.capture(request)?.is_none());
board.put(edit_db)?;
batch.acknowledge();
let rest = board.capture(Capture::Flush {
    namespace: "team", session_id: "s", topics: None,
})?.unwrap();
assert_eq!(rest.snapshot().entries.len(), 2);
rest.release();
let retry = board.capture(Capture::Automatic)?.unwrap();
assert_eq!(retry.snapshot().entries.len(), 2);
retry.fail_permanently();
assert!(board.capture(Capture::Automatic)?.is_none());
let manual = board.capture(request)?.unwrap();
assert_eq!(manual.snapshot().entries.len(), 1);
manual.acknowledge();
```

Expect the older design note and the updated db note in cursor order.
Deleting and recreating db during capture must likewise preserve its successor.
Simultaneous claims have one winner per revision. Cancellation or a full
worker queue leaves surviving claims retryable. With one outstanding batch
allowed, additional work resumes when that slot returns. Saturating wakeups
must still allow all due sessions to drain. Once a job exhausts its retries,
keep its revisions readable and available only to explicit flushes. They
cannot trigger or join another topic's automatic batch. New edits remain
eligible and late completion cannot change their state. Exercise each automatic trigger
at its boundary with a controlled clock, including isolation, expired notes,
LRU pressure and unchanged sync cursors. Update the [worker walkthrough](../feature-walkthroughs/multi-agent-memory-flows.md#flow-3-automatic-blackboard-summarization-into-long-term-memory).

### Cross-module interface and behavior

- Add an independent `tachikoma_core::consolidation` contract.
  `ConsolidationSource::capture(Capture)` returns a fallible optional owned
  batch with an immutable snapshot (namespace, session ID, trigger and entries).
  Consuming acknowledgement follows durable success. Release or drop makes
  surviving claimed revisions available for retry. Workers own backoff
  and call `fail_permanently` on exhaustion to stop automatic retries.
- `Blackboard::with_consolidation(Limits, Policy)` returns the board and a
  single-slot wake receiver. Writes signal without waiting. Workers poll
  automatic capture on wake and timer ticks until empty or at capacity.
  Evaluate live pending versions per session using inclusive count, estimated
  content tokens, monotonic time since the last write and remaining UTC TTL for tagged notes
  (including `priority:high`). Explicit flush bypasses thresholds and selects
  an exact namespace/session and optional set of topics.
- Keep selection and reservation atomic inside the blackboard. Bound concurrent
  snapshots by policy and each snapshot by live session limits. Retain only
  current revision state on the board. Queued snapshots must allow board
  shutdown. Apply each completion by entry ID and version.
  Preserve expiry, eviction, deletion, recency, cursor and CAS behavior.
  Default constructors remain passive. Document the contract and polling
  rules in [memory and RAG](../architecture/memory-and-rag.md#consolidation-triggers).

### Rejected alternatives and reasons

A single consolidated cursor can skip older topics on filtered flush.
An event or snapshot per write retains obsolete payloads under load.
Coalescing wakeups requires periodic polling but permits recovery without
blocking writers. Holding a board lock through worker execution would couple
sync and mutation latency to inference and persistence.
