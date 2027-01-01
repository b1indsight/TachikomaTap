# Indexed text memory

## Connect an embedding runtime

Use a dedicated PostgreSQL database and role with schema creation rights.
Stop old demo writers before upgrading. The verified setup uses PostgreSQL
17.7, [pgvector 0.8.2](https://github.com/pgvector/pgvector/tree/v0.8.2)
and [pg_textsearch 1.7.0](https://github.com/timescale/pg_textsearch/tree/v1.7.0)
preloaded by the server. Provision both extensions in public before startup.
Use a private Unix socket. The current connector uses NoTls.

Pass the database connection string and an existing
`Arc<dyn tachikoma_core::TextModels>` to the server.

```rust
use tachikoma_mcp::{Chunking, Daemon};

let chunks = Chunking::new(4096, 768, 64)?;
let daemon = Daemon::production(database, models, chunks).await?;
println!("{}", daemon.url);
// Serve requests until shutdown.
daemon.stop().await?;
```

The arguments are parent size, child size including overlap, and maximum overlap
in Unicode characters. These are the defaults. For the small
[acceptance example](../feature-record/postgres-memory-recursive-chunking.md)
use `Chunking::new(64, 12, 3)?`. Send the requests to the printed MCP URL.
Poll the job until it succeeds before searching. Expect one context block
each for Intro and Next, including the compass once. Child hits retain
their individual scores and citations. After deletion, neither dense nor
lexical search should find those children. Repeating deletion returns
`{"deleted_documents":0,"deleted_chunks":0}`.

For direct integration, retain a typed `Arc<PgStore>` and give the worker a
clone. Drop all memory handles and await the worker to drain accepted saves.
Wait for any blocking work left by cancelled requests, then recover sole
ownership for `PgStore::close`.

```rust
use std::sync::Arc;
use tachikoma_rag::Memory;
use tachikoma_store_pg::PgStore;

let store = Arc::new(PgStore::production(database, models.model_id()).await?);
let (memory, worker) = Memory::with_chunking(board, store.clone(), Some(models), chunks);
// Serve requests, stop submissions and release any other handles.
let blocking = memory.blocking_calls();
drop(memory);
worker.await?;
if let Some(calls) = blocking {
    calls.drained().await;
}
let store = Arc::try_unwrap(store).map_err(|_| anyhow::anyhow!("store still in use"))?;
store.close().await?;
```

A failed job leaves the previous revision searchable. A concurrent replacement
during retrieval can return `STORAGE_ERROR`. Retry against the new revision.

In the [standalone close test](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/lifecycle.rs),
leave queued, running and retrying receipts on one connection. An independent
reader sees them fail with `daemon shutdown` before reopening. Restart leaves
their row versions unchanged. Terminal receipts and another writer's queue
keep their previous state.

## Upgrade and verify

Back up existing data before the one-way upgrade. Missing extensions,
invalid indexes or mismatched checkpoints fail startup. For an unembedded
demo corpus, re-save the original inputs through `Daemon::with_models`
with the chosen checkpoint before upgrading. A checkpoint mismatch stops
startup before versioned DDL or token updates. Failed migrations roll back.
Stop older daemons before upgrading. The first open of a pre-v7 database
rebuilds the BM25 terms for every text and media passage with Jieba search
mode and Chinese stop-word filtering. Allow time and disk space for a
transaction updating all passage rows. Passage IDs, offsets and embeddings
stay intact. Subsequent opens skip the rebuild.
Use `Daemon::start` or `Daemon::with_models` on a separate unindexed
database for the extension-free [Shakespeare demo](../../README.md).
See the [storage map](../architecture/memory-and-rag.md#implemented-text-storage)
for filtering, migration and restart behavior.

## Exercise the private cluster tests

Put matching PostgreSQL tools including psql on PATH. Install auto_explain
in that PostgreSQL distribution for the plan test. Run as a regular user.

```sh
cargo test --example shakespeare indexed_memory -- --include-ignored
```

The [tests](../../crates/tachikoma-mcp/examples/shakespeare/indexed_memory.rs)
create socket-only temporary clusters and use deterministic model fixtures.
They verify migration of legacy Chinese text, recursive splitting, native
index scans, tied results, checkpoint rejection, transaction rollback,
overlapping workers, restart and namespace-scoped deletion. The production
tests are opt-in so the demo still runs without extensions.

For the overlap case, use the small settings and save `foo bar PostgreSQL`.
Searching for `PostgreSQL` returns a child with a two-character overlap.
Its expanded context contains the original text once. Try
`中文指南PostgreSQL` with the same query, then try four spaces followed by
`PostgreSQL`. Both return the whole word. The four spaces appear in
context without a separate whitespace hit. With the default settings,
save 1 MiB of spaces followed by `needle`. The hit starts at byte 1,048,576
and its parent contains only `needle`. Automatic chunking skips fully blank
parent windows and preserves whitespace within every returned parent.
Re-save earlier inputs to apply these boundaries to existing passages.
Fenced and four-space-indented
code comments leave the surrounding heading path intact. Saving `ΟΣ`
and querying `ος` works in both tiers.

Over-limit text-only saves complete with a failed job containing a budget error.
The previous revision stays searchable. The limits are 1 KiB per title
or Markdown heading, 4 KiB per full path and a 64 MiB preparation estimate
for either explicit or implicit splitting. See the
[budget calculation](../architecture/memory-and-rag.md#implemented-text-storage).

The migration case injects a failure after earlier pages were updated.
It checks rollback, retries across 542 legacy rows and verifies the same
1,001-character identifier through both search modes and after restart.
The index validation case deliberately replaces required indexes only
inside its temporary database. Startup reports the offending index name.
After restoring the original index, the same document is searchable.

## Save and query original media

Run the [two-client scenario](../../crates/tachikoma-mcp/examples/shakespeare/multimodal_tests.rs)
with local PostgreSQL tools on PATH. The first command uses exact search
and fixture models. The second also exercises PostgreSQL 17 with vector
and pg_textsearch installed. Both use private socket-only clusters.

```sh
cargo test --locked --example shakespeare multimodal_tests
cargo test --locked --example shakespeare multimodal_tests -- --include-ignored
```

For actual inference, use the [offline host setup](local-omni-inference.md#prepare-the-host)
and export the three local package paths. With both extensions available, run

```sh
HF_HUB_OFFLINE=1 cargo test --locked --example shakespeare --features models local_packages_multimodal -- --ignored --nocapture
```

The test starts `Daemon::production_with_runtime` and connects a writer and
reader to `daemon.url`. It queries a saved PNG with text, the original
image, a WAV recording of four test pulses and a Y4M clip of a moving
red square. It also saves the audio and video separately and checks
each receipt, native self-match, stored caption and original reference.

Inspect generated captions against the original bytes. The smoke test
checks the association and a nonempty description. It cannot establish
semantic accuracy. In local runs the model described the pulses as a
table. Silence and nearly uniform grayscale frames produced invalid
descriptions and failed jobs. These failures leave the prior revision
intact.

To follow along on an existing runtime daemon, send each object below
as MCP tool name and arguments. Poll `memory_job_status`
with the returned `job_id` after saving. Wait for `succeeded` and two embeddings.

```json
{"name":"memory_save","arguments":{"namespace":"team","agent_id":"planner","source_id":"design","title":"Design","content":"# Notes\nReview the figure.","attachments":[{"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC"}]}}
{"name":"memory_query","arguments":{"namespace":"team","scope":"long_term","mode":"hybrid","query":"red square","filters":{"source_id":"design"},"top_k":5,"rerank":true}}
{"name":"memory_query","arguments":{"namespace":"team","scope":"long_term","mode":"hybrid","query_modality":"image","query_attachments":[{"mime_type":"image/png","base64":"iVBORw0KGgoAAAANSUhEUgAAAAgAAAAICAIAAABLbSncAAAAEklEQVR4nGP8z4AdMOEQH6QSAM1BAQ/oQeJvAAAAAElFTkSuQmCC"}],"filters":{"source_id":"design"},"top_k":5,"rerank":true}}
```

Inspect `trace["design:2"]`, the caption in `formatted_context` and the
matching `media_attachments` reference. The fixture checks both recall
scores and text reranking against a known caption. Actual descriptions vary.
The final call uses native scores alone with `degraded: false` and
`rerank_skipped_reason: "non_text_query_without_text_surrogate"`. Add
`"query":"red square"` or `"enable_query_captioning":true` to enable hybrid
ranking. For audio or video, [import a WAV or Y4M original](blackboard-sync.md#share-original-media)
and send only its MIME and URI with the corresponding modality.

To query several originals, set `query_modality` to `mixed` and pass the
image, WAV and Y4M entries together in `query_attachments`. Set `scope` to
`both` and supply the session ID of a matching live note. With companion
text or a generated caption, expect that note alongside durable hits.
Without text, expect only native durable scores. See the
[mixed query test](../../crates/tachikoma-mcp/examples/shakespeare/multimodal_tests/query.rs)
and the [admission tests](../../crates/tachikoma-mcp/examples/shakespeare/multimodal_tests/admission.rs)
for the exact calls and failure cases.

Try the same save with a 1,025-byte title, an explicit span ending beyond
the content, or a past `valid_until` without a start. Each returns
`INVALID_INPUT` with no new job or original. Supplying an earlier explicit
`valid_from` allows a historical interval if the timestamps remain distinct
in PostgreSQL. Try `1999-12-31T23:59:59.999999900Z` through
`2000-01-01T00:00:00.000000100Z`. Expect rejection because both map to
the same microsecond. Moving the start to `1999-12-31T23:59:59.999999Z`
allows the save. If a deadline passes after admission or the generated
captions exhaust the preparation budget, the job reports the failure.
The previously committed revision stays searchable.

The [concurrent save tests](../../crates/tachikoma-mcp/examples/shakespeare/multimodal_tests/blocked_save.rs)
pause the first caption of a two-image job and hold two other saves at the
PostgreSQL interval check. Resume the caption while both checks still wait.
Expect the original job to succeed in one attempt with three embeddings.
Both media permits should be available before the database waits end.
An adapter panic during validation or publication returns `STORAGE_ERROR`
without an embedding stage or job receipt. A subsequent save can proceed.

Restart with the same database, model ID and blob root. The media child
and URI remain available. Replace the source without attachments or delete
it to remove that hit. Shared references survive. See the [retention rules](../architecture/memory-and-rag.md#durable-media-and-resource-lifetime)
before reclaiming any files.
