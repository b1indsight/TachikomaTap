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

A passive board preserves embedded zero bytes in its scope. Put distinct
notes under `team` and `team\u0000a`, each with sessions `s` and `s\u0000b`.
Sync and query each pair separately with `scope=short_term`,
`mode=lexical_bm25` and a shared word. Expect only the matching note.
Deleting one entry leaves the other scopes intact. The
[scope test](../../crates/tachikoma-mcp/examples/shakespeare/blackboard_tests.rs)
exercises this through MCP. Summary-enabled puts and durable queries
reject scopes containing U+0000.

## Share original media

Use a dedicated private local directory on macOS or Linux. Keep it under
one operator's control. All writers must use the same quota and a filesystem
that supports directory locks and atomic rename. The default constructors
use a disposable directory. For persistent originals open the directory at
startup and share the adapter with the daemon and any workers.

```rust
use std::sync::Arc;
use tachikoma_mcp::{Daemon, LocalMedia, StorageLimits};

let media = Arc::new(LocalMedia::open(root, StorageLimits::default())?);
let daemon = Daemon::with_media(database, media.clone()).await?;
```

1. Run the [PNG put and sync](../feature-record/blackboard-media-and-local-blob-store.md#acceptance-demo)
   on a fresh session. The reader gets a 68-byte PNG handle. Reuse its
   `mime_type` and `uri` in another put with version 1. Expect version 2.
   Retry the old write, change the MIME or use the URI in another namespace.
   Each fails and the original session stays at cursor 2.
2. Import a larger original through stdin. Here FFmpeg just generates a
   sample. The server and importer run without FFmpeg.

   ```sh
   mkdir -m 700 ./assets
   ffmpeg -loglevel error -f lavfi -i color=c=blue:s=320x240:r=25 -frames:v 5 \
     -pix_fmt yuv420p -f yuv4mpegpipe - |
     cargo run -q -p tachikoma-media --example import -- ./assets team video/x-yuv4mpeg
   ```

   Use the same directory as the daemon, creating it before startup.
   Pass the printed URI with `mime_type` set to `video/x-yuv4mpeg`.
   Restart with that directory. The live cursor returns to zero and both
   URIs work in a new put. The [two-client test](../../crates/tachikoma-mcp/examples/shakespeare/blackboard_tests.rs)
   exercises this sequence. See [formats and limits](../architecture/local-models-and-mcp.md#attachment-input-contract).
   With the default temporary store, the [shutdown test](../../crates/tachikoma-mcp/src/shutdown_tests.rs)
   holds publication behind a directory lock and drops the daemon during a
   PNG put. Release the lock and expect version 1, followed by removal of
   the temporary directory. Explicit stop also removes its directory.
3. Use [core media contracts](../../crates/tachikoma-core/src/media.rs)
   from other Rust callers. Await `MediaStore::validate` with a namespace
   and inputs. Inspect `batch.originals()` and await `batch.publish()` before
   passing handles to a writer. Storage-only adapters implement just these
   operations on `ValidatedBatch`. Use a `MediaResolver` with
   `ConsolidationWorker::start` to resolve live handles. The full
   `Daemon::with_runtime` constructor requires a `ModelMedia` adapter such
   as `LocalMedia`. Use `ModelMedia::validate_model` followed by
   `ModelBatch::into_query` for transient inputs. For saves, run
   `ModelMedia::validate_documents` on a blocking worker. Only the returned
   `DocumentBatch` can publish the checked originals via its consuming
   `publish_documents` method, also on a blocking worker. The runtime still
   checks the final model input independently.
   A PNG with a comment that expands to 2 MiB can round-trip as a live note
   while its URI exceeds the 1 MiB model metadata budget. Flush the note
   and poll the job. Expect one failed attempt with `png_metadata`.
   Sync still shows the original. A manual flush can retry the same version.
   Replace the attachment to let a
   [new revision](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/regressions.rs)
   succeed. The [retry test](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/boundaries.rs)
   uses a resolver that returns `Busy` once. Expect two resolution calls,
   one summary and a successful second attempt on the same job.
   For each snapshot entry, await `media.read(namespace, handle, max_bytes)`
   with `MediaStore` in scope. The result contains the original bytes.
   The [storage tests](../../crates/tachikoma-media/tests/media.rs) cover
   quotas, simultaneous imports, corrupt files and directory identity.

The directory holds up to 8,192 files and 1 GiB of payload by default.
Identical bytes in one namespace reuse a file even at capacity. Each file
appears atomically. A storage failure mid-publication, cancellation or a
concurrent CAS loss after preflight can leave unreferenced originals.
The board only changes after publication succeeds. Neither note eviction
nor acknowledgment reclaims files. Stop writers and drain readers before
maintenance. Back up the directory, remove abandoned `.stage-*` files
and remove originals only after verifying that no retained URI needs them.
Keep separate directories for separate trust domains. Namespaces scope
lookups and do not authenticate clients.
