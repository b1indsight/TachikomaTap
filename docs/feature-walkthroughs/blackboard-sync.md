# Live blackboard sync over MCP

Start with an empty daemon and two clients. The [two-client test](../../crates/tachikoma-mcp/examples/shakespeare/blackboard_tests.rs)
runs the following flow using a private PostgreSQL cluster. The live tools
use the shared in-process board without invoking the database or models.

1. From the writer, call `blackboard_put` with the [example note](../feature-record/blackboard-lifecycle-and-mcp-sync.md#acceptance-demo).
   Save the returned entry ID, version 1 and cursor 1. The text daemon reports
   `consolidation_scheduled: false`.
2. From the reader, call `blackboard_sync` with the same namespace and session,
   topic `db`, tags `["decision", "pg"]`, `since_cursor: 0` and `limit: 1`.
   Expect the writer's entry ID, both stored tags and `next_cursor: 1`.
3. Try `blackboard_delete` with version 2. Expect
   `CONFLICT_VERSION_MISMATCH` with actual version 1. Sync again before
   retrying with version 1. The delete now returns `deleted: true` at cursor 2.
   Repeating without a version returns `deleted: false` at the same cursor.
4. Write five more notes at cursors 3–7. Make only 4 and 6 match both the
   topic and every requested tag. Resume at cursor 2 with the same filters
   and limit. The first page returns 4 with `has_more: true`. Resume at 4
   to get 6 with `next_cursor: 7` and `has_more: false`. A poll from 6
   also advances to 7 with an empty page.
5. Update the note at cursor 4 using its returned version. This advances
   the session to 8. Recreate the deleted key with `expected_version: 0`.
   Its version is now 9.
   Retrying a put or delete with version 1 returns a conflict with actual
   version 9. Sync from 8 still returns the new ID and unchanged content at 9.
   Always copy the version from the specific entry you intend to change.
6. Keep a separate cursor per filter. Start at zero to rebuild the live view
   after changing filters or reconciling deletions, expiry and eviction.
   A [daemon restart](../../crates/tachikoma-mcp/examples/shakespeare/main.rs)
   clears entries and resets all cursors to zero.

The [board tests](../../crates/tachikoma-blackboard/src/tests.rs) exercise
racing clients, isolation and [resource limits](../architecture/memory-and-rag.md#eviction-and-attachment-bounds)
without waiting on real TTLs.
