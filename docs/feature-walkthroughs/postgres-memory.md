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

For direct store integration use `PgStore::production(database, models.model_id())`
and `Memory::with_chunking(board, store, Some(models), chunks)` with shared
trait objects. The caller owns the worker handle. Drop all senders and await
it to drain accepted saves. A failed job leaves the previous revision
searchable. A concurrent replacement during retrieval can return
`STORAGE_ERROR`. Retry the query against the new revision.

## Upgrade and verify

Back up existing data before the one-way upgrade. Missing extensions,
invalid indexes or mismatched checkpoints fail startup. For an unembedded
demo corpus, re-save the original inputs through `Daemon::with_models`
with the chosen checkpoint before upgrading. A checkpoint mismatch stops
startup before versioned DDL or token updates. Failed migrations roll back.
Version 3 also migrates existing indexed databases. It preserves passage
IDs while rebuilding terms for context-sensitive lowercasing. Stop older
daemons before upgrading.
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

Over-limit saves complete with a failed job containing a budget error.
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
