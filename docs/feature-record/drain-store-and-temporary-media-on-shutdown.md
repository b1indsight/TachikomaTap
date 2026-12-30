# Store and attachment shutdown

**Goal** Keep accepted work observable through shutdown, including standalone
store closure and model-free daemon drop. Preserve the existing shutdown budgets.

## Plan

### Acceptance demo

```rust
let store = PgStore::connect(database).await?;
let receipt = store.enqueue(&request).await?;
store.close().await?;
let next = PgStore::connect(database).await?;
assert_eq!(next.status(receipt.job_id).await?.error.as_deref(), Some("daemon shutdown"));
```

An independent connection must see the failure even before reopening. Running
and retrying jobs also fail once. Terminal jobs and other live owners survive.
Hold a PNG put in flight, drop the daemon and resume the put. It should succeed
and the temporary directory should disappear after its last user exits.
Explicit stop cleans up too. Caller-owned media survives restart.
See the [attachment walkthrough](../feature-walkthroughs/blackboard-sync.md).

### Cross-module interface and behavior

`PgStore::close(self)` settles its own unfinished jobs before releasing the
session lock. Report unconfirmed cleanup or unlock on timeout or disconnect.
MCP shares the default temporary directory with local media operations and
keeps explicit cleanup on stop. Preserve existing daemon entry points, schema,
persistent storage and [worker shutdown](../architecture/local-models-and-mcp.md).

### Rejected alternatives and reasons

Startup recovery alone can see a still-live backend after unlock. Keeping
the directory solely on the daemon can unlink it during an accepted put.
Blocking in drop would prevent the runtime from draining work.
