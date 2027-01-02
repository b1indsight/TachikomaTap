# Memory Tiers, Storage, and RAG Pipeline

This document specifies the module-boundary behavior of TachikomaTap's two memory tiers (`tachikoma-blackboard` and `tachikoma-store-pg`) and the ingestion/retrieval orchestration connecting them (`tachikoma-rag`), aligning with the retrieval pipeline described in [2026的RAG](https://blog.b1indsight.dev/posts/2026_rag/).

## 1. Short-Term Memory: Pure In-Process Blackboard (`tachikoma-blackboard`)

The blackboard acts as a live shared scratchpad for concurrent agents collaborating within a `namespace` and `session_id`.

### Partitioning and Concurrency
- **Keying:** Entries are addressed by `(namespace, session_id, topic, key)`.
- **Optimistic concurrency (CAS):** Each successful put takes the next session cursor as its `version`. The first put in a session receives 1. Later versions for the same key can skip numbers. Writes supply `expected_version` (`0` for create-only; `N` to update version `N`). A mismatch fails atomically with `CONFLICT_VERSION_MISMATCH` without modifying state.
- **Incremental sync cursor:** Each `(namespace, session_id)` maintains a strictly monotonic `session_cursor` incremented on every put or delete. Sync returns the latest live revision of each matching key in ascending cursor order. Deletion, expiry and eviction leave no tombstones. Only successful puts and explicit removals increment the cursor. Recreating a missing key assigns a new ID and a fresh version, so delayed requests for the old note cannot update or delete the replacement.
- **Ephemerality:** State resides exclusively in process RAM. Daemon restart clears all entries and resets `session_cursor` to `0`.

### Eviction and Attachment Bounds
- **TTL & capacity eviction:** Entries carry a required `ttl_seconds` (bounded by server max TTL) and expire lazily on read plus periodically via a background sweeper. Per-session and global entry/byte caps enforce LRU eviction when full.
- **Live text limits:** The daemon uses `Blackboard::default()` with TTL 1–86,400 seconds and a 30-second sweep tied to listener shutdown. `Blackboard::new(Limits)` accepts custom limits. Defaults are 512 notes / 4 MiB per session and 4,096 notes / 32 MiB globally. Charge UTF-8 bytes of namespace, session, topic, key, agent, content and tags plus one Rust string descriptor per tag. These are payload budgets, excluding allocator overhead.
- **Session reads:** Live entries are ordered by session and cursor. Sync and search expire and inspect only the requested session. A put checks global expiry before making eviction decisions.
- **Recency:** Puts, returned sync entries and lexical search hits refresh recency. Remove expired entries and the replaced revision before making space locally, then globally. Reject a note that cannot fit alone before evicting anything.
- **Cursor lifetime:** An empty session retains its identity and cursor until restart. A separate 16 MiB budget covers compact session keys and cursor records to bound churn. Once exhausted, only puts requiring additional history can fail with `BLACKBOARD_SESSION_CAPACITY`.
- **Live media budgets.** Each entry holds up to four [validated handles](local-models-and-mcp.md#attachment-input-contract) totaling at most 4 KiB of descriptors, namespace and URI bytes. Add that charge to the session and global payload budgets above. Every original, including inline input, lives outside the board. The same 32 MiB original-byte ceiling applies per attachment and per entry. Sync and outstanding claims copy the handles with each revision. The claim limit bounds snapshot copies separately from live eviction. Replacement, expiry, delete, acknowledgment and cancellation leave the [originals](../feature-walkthroughs/blackboard-sync.md#share-original-media) intact.

### Consolidation Triggers
Enable consolidation with `Blackboard::with_consolidation(limits, policy)`.
The default and `new` constructors stay passive and return `CaptureError::Disabled`
on capture. The [core contract](../../crates/tachikoma-core/src/consolidation.rs)
is independent of MCP, storage and model execution.

A successful put or returned batch slot tries to send a unit wake into a
one-slot channel. Writes never wait for a consumer, I/O or inference. Wakes
may coalesce or be discarded. The worker drains `Capture::Automatic` on wake
and timer ticks, scanning live sessions in round-robin order. A disconnected
receiver still permits polling. Pick a poll interval shorter than the
pre-expiry window. Delay or saturation can allow a note to expire before
capture. The board neither pins notes nor runs a timer.

Each poll selects one session. Only live pending or retryable revisions
outside other claims qualify. Evaluate the following rules in order, skipping any
policy field set to `None`. Each ordinary trigger captures all eligible
revisions in that session.

| Trigger | Inclusive condition |
| --- | --- |
| `PreExpiry` | A tagged note has positive remaining TTL at most `pre_expiry`. Encode high priority with the `priority:high` tag in the existing text API. |
| `Count` | Eligible notes reach `count`. |
| `Tokens` | The sum of `ceil(content UTF-8 bytes / 4)` per eligible note reaches `tokens`. This estimate requires no model tokenizer. |
| `Idle` | At least `idle` has elapsed on a monotonic clock since the session's last successful put or actual delete. Reads, failed CAS, UTC adjustments, expiry and eviction do not reset the window. TTL continues to use UTC. |
| `Retry` | With no other trigger due, recapture only released revisions. This also covers cancelled filtered flushes below threshold. |

`Capture::Flush` selects an exact namespace and session immediately.
`topics: None` includes all topics. A supplied slice matches any exact topic
and an empty slice matches none. Selection and reservation are atomic for
both paths. Each claim owns an immutable cursor-ordered snapshot. A claim
survives edits and removal until consumed, including when all its notes
expire. The board allows at most `max_batches` outstanding claims, each
bounded by one session's entry and payload limits. At capacity the caller
receives `AtCapacity` without reserving anything. No event backlog, snapshot
history or extra activity records for empty sessions accumulate. Queued
manual claims retain their selector alongside the snapshot until the worker
checks it. Dropping the board disconnects the wake sender and makes completion
a no-op.

A custom producer can ignore the selector. Before deriving a source or
reading media, the worker checks the actual namespace, session and every
entry topic against the original request. The same snapshot reference
supplies the reservation and inference inputs. A mismatch releases the
entire claim without acknowledging any version or suppressing future work.
Returning `None` means no match and gives a manual caller a null job ID
and zero captured entries. If the producer instead returns an empty claim
within scope, `Snapshot::source` rejects it permanently on either path.
No media, inference or database work starts for that claim.

Completion frees the slot and signals the worker to check for more work.
It applies only to surviving captured `(entry_id, version)` pairs and leaves
live data, TTL, LRU and sync cursors unchanged.

| Worker outcome | Batch operation | Eligibility of captured versions |
| --- | --- | --- |
| Durable commit | `acknowledge()` | Complete, excluded from all captures |
| Temporary release, cancellation or queue rejection | `release()` or drop | Available for automatic retry or manual flush |
| Final failure | `fail_permanently()` | Readable and available only for manual flush, excluded from trigger calculations and automatic batches |

A manual flush starts a new attempt with the same completion rules.
An edit always starts a fresh pending version.
Use source identities for idempotent ingestion if cancellation can occur
between durable commit and acknowledgement. See the [worker example](../feature-walkthroughs/multi-agent-memory-flows.md#flow-3-automatic-blackboard-summarization-into-long-term-memory).

---

## 2. Long-Term Internalization and Auto-Summarization (`tachikoma-rag`)

Long-term memory accepts knowledge from two sources: direct agent saves (`memory_save`) and asynchronous blackboard distillation (`ConsolidationWorker`).

```mermaid
sequenceDiagram
    participant Agent as MCP Agent
    participant MCP as tachikoma-mcp
    participant BB as tachikoma-blackboard
    participant Worker as ConsolidationWorker
    participant Models as tachikoma-models
    participant Blob as Local Blob Store
    participant PG as tachikoma-store-pg

    Agent->>MCP: blackboard_put(namespace, session, topic, key, content, attachments)
    MCP->>BB: put_cas(entry)
    BB-->>MCP: Ok(version, session_cursor)
    MCP-->>Agent: Version and scheduling flag

    BB-->>Worker: Coalesced wake (also poll on timer)
    Worker->>BB: capture(Automatic or scoped Flush)
    BB-->>Worker: Exclusive batch of eligible revisions
    Worker->>PG: Reserve scoped document and queued job
    Worker->>PG: Start attempt
    opt Media attachments present
        Worker->>Blob: Read and verify original handles
        Blob-->>Worker: Encoded images, PCM and RGB frames
    end
    Worker->>Models: summarize_blackboard(batch)
    Models-->>Worker: DistilledMemory with ordered source UUIDs
    Worker->>Worker: Validate sources and split Markdown recursively
    Worker->>Models: embed_documents(text, Consolidation)
    Models-->>Worker: Normalized vectors
    Worker->>PG: Replace document and passages and mark succeeded
    PG-->>Worker: Committed
    Worker->>BB: batch.acknowledge()
```

### Target ingestion stages

Direct multimodal saves, captions and media indexes below remain separate
from the implemented summary path.

1. **Media validation & blob persistence:** Validate MIME types, byte caps, audio duration (~5.5 min per 8K chunk window), and video frame limits before tensor allocation. Persist validated raw assets to the local content-addressed blob directory (keyed by SHA-256) before writing PostgreSQL metadata.
2. **Media description (blog §1.1):** Invoke the in-process multimodal LLM (`Summarizer::describe_media`) to turn charts/tables into Markdown and generate precise textual descriptions/transcripts (`media_caption`) for images, audio, and video.
3. **Recursive Parent-Child chunking (blog §1.2–§1.3):** Split documents along structural boundaries (headings, paragraphs, lists) with configurable overlap into larger `parent_chunks` and smaller `child_chunks`. Record `chunk_order`, `overlap_prefix_len`, and `heading_path` on every child chunk.
4. **Full-modality embedding (blog §1.4):** Encode pure-text chunks with the `title: {heading_path|none} | text: {content}` prefix and non-text/mixed chunks without text task prefixes via full-modality `EmbeddingGemma 2` into unified L2-normalized 768-dim vectors.
5. **Lexical pre-tokenization (blog §2.2):** Tokenize combined `heading_path + content + media_caption` in Rust using a CJK + Latin tokenizer so mixed Chinese/English queries receive accurate BM25 scoring.
6. **Atomic replacement (blog §3.3):** Upsert by `(namespace, source_id)` inside a single PostgreSQL transaction. When `content_hash` changes, old `parent_chunks` and `child_chunks` for that document are replaced atomically, preventing orphaned vectors or stale lexical entries.

### Backpressure and Failure Handling
The [RAG worker](../../crates/tachikoma-rag/src/consolidation.rs) receives
coalesced wakes on a one-slot Tokio channel and scans every second.
`Policy::max_batches` bounds all claims, including queued manual requests,
inference and backoff. A second limit of 16 bounds the manual handoff queue.
The scanner owns admitted requests even if a client disconnects. A transient
reservation error releases the batch after a one-second pause. A rejected
source (unrepresentable data, index size or source kind conflict) leaves
the captured versions available only for manual flush. This also covers
boards populated outside MCP. No job exists until reservation commits.

Each attempt resolves originals through `MediaResolver`. Images retain their
encoded bytes. The media adapter reuses its WAV and YUV4MPEG parsers for
normalized interleaved PCM and RGB8 frames. Model limits can reject a
valid original. Process one media-bearing entry or up to 32 adjacent text
entries per inference request. Both summary and document embedding requests
have a 32-item and 32,768-byte text limit. Count allocated string capacity,
including namespace and session on every summary batch, topic, key, author,
content and tags on each note, and heading and body on every passage.
The model processor measures the formatted chat input, media and completion
allowance. On a typed context overflow, bisect text groups at entry boundaries
and process the left branch first under the same job and attempt. A single
oversized revision fails the job without replay or partial publication.
Other invalid inputs never trigger splitting. Match the returned UUIDs in
order and use the snapshot's immutable versions. Join the generated sections into one document.
Both writers share recursive splitting, vector checks and atomic publication.
The runtime schedules summary generation and its document batches at background
priority. Each of the two model stages has a ten-minute deadline. No board
lock or database transaction spans inference.

Invalid, unsupported or oversized originals fail the job on the first
resolution error. The captured revision stays readable and eligible for
manual flush. A new revision can trigger consolidation automatically.
Busy workers and storage errors remain retryable.

A retryable failure records a diagnostic and `retry_at` in `retry_pending`.
Back off for 250 ms and then 500 ms, retaining the same claim and job.
PostgreSQL checks the owning backend PID and start time, expected attempt
number and current job state on each transition. A retry can start only
when the database clock reaches `retry_at`. An early owner waits for the
remaining interval. An inactive start cannot authorize a failure update.
A late result from an older attempt cannot publish or stop a newer one.
A third failure ends automatic retries. Both writers contain model panics
within the affected job. If an update fails or publication is uncertain,
[reconcile the same receipt](../../crates/tachikoma-rag/src/jobs.rs).
The conditional failure update preserves committed success and deletion.
A confirmed failure from `UPDATE RETURNING` settles the claim immediately.
For an unchanged row or uncertain write, read the durable state. Repeat unresolved
status checks and conditional updates with delays from 100 ms to five
seconds. Keep the slot occupied through lock timeouts without new inference.
Only confirmed success acknowledges the captured versions. A confirmed
failure leaves [manual recovery](#consolidation-triggers) available.

When the PostgreSQL driver exits, both workers stop accepting work and
cancel outstanding operations. A lost session cannot resolve an uncertain
commit. Dropping the claim makes the live versions eligible again without
acknowledging them. On reconnect the store fails unfinished receipts left
by dead owners and preserves committed ones. Recapturing the same committed
snapshot reuses its receipt. A process restart loses the live payload.

---

## 3. PostgreSQL + `pgvector` + BM25 Storage Schema (`tachikoma-store-pg`)

### Implemented text storage

[Production startup and verification](../feature-walkthroughs/postgres-memory.md)
use the existing `shakespeare_demo` schema. PgStore serializes migrations in a
transaction. Version 1 extends the unversioned documents, passages and jobs,
retains receipts and backfills legacy parents.
Version 2 adds stored columns derived from the same passage row, a
`vector(768)` HNSW inner-product index and a pg_textsearch BM25 index.
This retains the original float arrays at the cost of duplicate vector storage.
Version 3 applies to both modes. A pinned checkpoint identifies a production
database and requires normalized embeddings. Production startup checks the
pinned checkpoint, extensions and existing passage models before versioned
DDL or token updates. Version 3 preserves whitespace
outside the indexed slices and rebuilds all earlier tokens, including long
ASCII identifiers and context-sensitive Greek lowercase forms. Migration
processes 128 rows at a time ordered by document ID and position. A failed
page rolls back the entire upgrade.

[Version 4](../../crates/tachikoma-store-pg/src/v4.sql) adds document
`source_kind`, job kind, source descriptors and retry time. Existing rows
default to `direct_save` and `direct_ingest`. A summary source uses
`blackboard:summary:` followed by a SHA-256 digest of the namespace,
session and ordered revision descriptors. A [read-only source](../../crates/tachikoma-core/src/consolidation.rs)
borrows one snapshot and checks order, unique entry IDs and attachment
ownership. Every attachment must belong to the snapshot namespace before
serialization, reservation or media access. The wire descriptor omits
the private namespace. A mismatch suppresses automatic recapture of the
whole batch and returns a generic error without the descriptor.
The source digest uses fixed field order for each record, including nested
attachments, and preserves both array orders. The revision digest covers
all entry fields, including the volatile body, tags and expiry.
The trigger does not affect identity. The [reservation](../../crates/tachikoma-store-pg/src/reserve_summary.sql)
compares the complete citation object on conflict and returns only a job
UUID. A manual retry after failure reserves a new job on the same document.
Before first publication, competing reservations can have separate receipts.
Only one can publish. A subsequent identical capture returns the successful
receipt. The store rejects a collision across source kinds or revisions. Job receipts
and searchable document metadata retain the exact entry UUIDs, versions,
topics, keys, authors and attachment descriptors. Inside the publication
transaction, `jobs.sources` replaces caller-supplied summary citations.
Strip `sources` from summary passages before insertion so the right side of
the metadata merge cannot replace the reserved citations. Direct saves keep
their original passage-over-document precedence. Raw live text stays volatile.
Startup verifies each native index against its table, access method,
column, operator class and readiness. A mismatched index stops startup.
The search module binds one set of eligibility predicates for all modes.
Only the demo keeps an exact vector snapshot, keyed by namespace, filters
and checkpoint and built from already filtered rows.
The extension-free demo owns an exclusive session lock for its exact cache.
Production sessions share a lock and read PostgreSQL directly. To upgrade
to version 7, the migration transaction also needs the exclusive lock.
An active older writer prevents the upgrade. After two seconds the transaction
rolls back. Disconnect old writers and retry. Version 7 sessions may coexist.
After migration the service caps database lock waits at one second and keeps
shorter configured limits.

The [direct worker](../../crates/tachikoma-rag/src/direct.rs) owns reservations,
ordered ingestion and reconciliation. After basic field checks, `Memory`
asks the queue for an admission handle backed by one of 16 write slots.
Saturation rejects the save before any file work. The full runtime path
rejects more than four attachments with `MEDIA_PAYLOAD_TOO_LARGE` before
charging per-attachment layout costs or checking the database clock.
Remaining saves with attachments check the text layout on a blocking
worker, then ask PostgreSQL to check any bounded
validity interval. Neither step holds a media permit. This leaves both
media workers available to resolve originals for previously accepted jobs.

After the database check releases the connection, a blocking worker validates
and publishes the attachments in one operation. The adapter checks each
original's encoder budget once and retains the immutable batch and media
permit through publication. Each blocking operation owns the queue handle
until it exits, even after caller cancellation. A failed check releases the
handle without creating a job. A blocking worker failure returns
`STORAGE_ERROR` without forwarding the panic payload to MCP. The host's
Rust panic hook runs before the task join and may write to stderr.
Adapters should keep sensitive data out of panic messages.

Only the queue can consume the handle to submit a reservation. After handoff
the worker reserves the document by namespace and source and completes the
accepted write even if the client disconnects. Up to 16 receipts can reconcile
concurrently without replaying inference. A filled reconciliation stage
eventually applies backpressure to the same write queue. The payload stays
in memory. Startup fails abandoned jobs by checking the owning
PostgreSQL session. A worker can replace only an older generation of the
reserved ID. It updates the document, swaps the passages and records success
in one transaction. Deletion locks that same document, cancels outstanding
jobs, removes passages and deletes the reservation. Completed receipts keep
their original UUID. Recreating the source allocates a new UUID.

The [shared tokenizer](../../crates/tachikoma-core/src/lexical.rs) uses
Jieba search mode with the default dictionary and HMM. It includes dictionary
subwords, skips punctuation-only tokens, lowercases terms and filters exact
matches in the Chinese list from `stop-words`. Non-CJK alphanumeric runs
containing non-ASCII letters retain whole-word casing. Long terms split
at UTF-8 boundaries within 1,000 bytes. Ingestion and migration tokenize
the heading and body separately and retain repeated terms. Queries deduplicate
terms. A query containing only stop words has no lexical hits. Embedding and
reranking still receive the original query. The native path encodes each term
as one ASCII word for the simple parser, including in C-locale databases.
Both routes restrict candidate eligibility by namespace, JSON containment,
all requested tags and optional source and document IDs before cutoff.
Native BM25 statistics cover the whole index. Demo BM25 statistics cover
the filtered corpus. HNSW retrieval is approximate. A short candidate pool
or a tied cutoff triggers an exact filtered PostgreSQL inner-product query.
Tied rows sort by source bytes and numeric position.

For implicit text, RAG segments Markdown headings, retaining their hierarchy.
Only headings indented by up to three spaces count. Backtick and tilde
fences protect code comments from heading detection.
It recursively chooses paragraph, line (including list items), sentence,
word or scalar boundaries. Parent regions are disjoint. Child overlap stays
inside a parent and shrinks when needed to fit the next word. The splitter
and overlap calculation allow boundaries between CJK characters before
Jieba analyzes each resulting passage.
UTF-8 byte offsets refer to the input and overlap counts
Unicode scalars. Explicit spans keep their caller-supplied byte ends,
heading paths, metadata and validated overlaps. Existing rows without
original offsets return null offsets. Each logical parent consists of
ordered passage rows. RAG supplies each child's parent heading and join
separator at ingestion. The store reads selected (parent ID, revision) pairs
and strips overlap during assembly. Only explicit spans insert a newline
between adjacent non-overlapping passages. Within each implicit parent,
the next child retains skipped whitespace as a literal prefix and the last
child retains trailing whitespace as a suffix. Wholly blank parents contribute
no hits or context. This keeps each reconstructed body within the configured
parent limit in Unicode scalars. Hit offsets still refer to the original
input bytes, including any omitted windows in the count.

Before building passages or invoking the encoder, RAG validates document
titles and individual Markdown headings up to 1,024 UTF-8 bytes and full
heading paths up to 4,096 bytes. It preflights implicit offsets with a
shared path per section and checks explicit spans before copying titles.
The 64 MiB preparation budget charges the source byte length once and,
per child, 4,096 bytes for descriptors and a vector, the parent title
length, and 32 times the combined heading and child byte lengths including
overlap. Text spans, implicit chunks and media children spend the same
budget. On receiving each caption, RAG charges the document title as both
parent title and heading, plus the caption body and child overhead, before
building terms or requesting the native vector.
It excludes request metadata, allocator overhead and model workspace.

Before publishing an attachment or reserving a job, the
[save path](../../crates/tachikoma-rag/src/ingest.rs) runs the same layout
checks on the input text and charges the minimum possible media cost
including a one-byte caption per original. Each text child must fit the
32,768-byte encoder limit with its actual heading path and overlapping text.
Native inputs carry no heading or caption. The queue stores only the request
and original handles. The worker rebuilds the layout and charges actual
caption lengths. A budget failure that depends on model output fails the
job before replacement. Text-only layout failures keep their existing
asynchronous job errors. A failed job cannot safely delete a published
original because other handles may still reference it.

### Durable media and resource lifetime

[Version 5](../../crates/tachikoma-store-pg/src/v5.sql) defaults existing
passages to text without changing their tokens, vectors or IDs. Composite
foreign keys bind a media child to its document and asset in one namespace.
The catalog checks the namespace hash and digest against the URI. The
[writer](../../crates/tachikoma-store-pg/src/assets.rs) inserts assets in
digest order after the job owner, attempt and document generation checks.
Concurrent saves share the unique namespace and hash pair. The next SQL
statement sees committed winners and checks URI, byte size and MIME before
linking each child. Replacement, new links and job success commit together.
A rollback restores the old revision, including its original links.

[Direct ingestion](../../crates/tachikoma-rag/src/ingest.rs) enqueues compact
handles after publication. It reopens one verified original at a time.
The shared runtime produces Markdown and a separate native vector. Text spans
and implicit chunks retain their positions. Each subsequent media passage has
its own parent, null text offsets, zero overlap and caption as both content
and `media_caption`. BM25 indexes heading and caption as two separate
runs with the same tokenizer as text passages. The [v7 migration](../../crates/tachikoma-store-pg/src/migration.rs)
rebuilds text and media token arrays once, preserving child IDs, original
links, offsets and vectors. Text reranking sees the caption. Parent expansion checks the revision and escapes the caption just
like text. Only selected media passages expose references. Summary provenance
remains in the immutable receipt and the corresponding document metadata.

A failed reservation, cancelled request, failed worker or lost process may
leave a published file without a catalog entry. Replacement and deletion
retire links only. Catalog rows and immutable files may still be referenced
by other documents, live notes, summary citations or previously issued URIs.
Only committed passages can produce hits. The directory quota includes
unlinked files. Back up the blob root with the database. Reclaim space
offline only after stopping writers and checking all retained references
including external clients. There is no automatic garbage collection.

### Target schema for the full multimodal service

The following schema is a design sketch. The deployed schema above
uses `passages` for children and grouped parents and `jobs` for receipts.
All durable relational metadata, Parent-Child chunks, dense embeddings, BM25 lexical tokens, and asynchronous job records live inside a single PostgreSQL database. Large binary media payloads live outside PostgreSQL in the content-addressed blob store and are referenced transactionally via `media_assets`.

```sql
CREATE TABLE documents (
    document_id     UUID PRIMARY KEY,
    namespace       TEXT NOT NULL,
    source_id       TEXT NOT NULL,            -- caller key or "blackboard:{session}:{batch}"
    source_kind     TEXT NOT NULL,            -- 'direct_save' | 'blackboard_summary'
    title           TEXT NOT NULL,
    agent_id        TEXT,
    tags            TEXT[] NOT NULL DEFAULT '{}',
    metadata        JSONB NOT NULL DEFAULT '{}',
    content_hash    TEXT NOT NULL,
    valid_from      TIMESTAMPTZ NOT NULL DEFAULT now(),  -- reserved for future bitemporal/graph evolution
    valid_until     TIMESTAMPTZ,
    recorded_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (namespace, source_id)
);

CREATE TABLE media_assets (
    asset_id        UUID PRIMARY KEY,
    namespace       TEXT NOT NULL,
    modality        TEXT NOT NULL,            -- 'image' | 'audio' | 'video'
    mime_type       TEXT NOT NULL,
    byte_size       BIGINT NOT NULL,
    sha256          TEXT NOT NULL,
    storage_uri     TEXT NOT NULL,            -- local content-addressed blob URI
    duration_ms     INTEGER,
    width           INTEGER,
    height          INTEGER,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (namespace, sha256)
);

CREATE TABLE parent_chunks (
    parent_id       UUID PRIMARY KEY,
    document_id     UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    namespace       TEXT NOT NULL,
    parent_order    INTEGER NOT NULL,
    heading_path    TEXT NOT NULL DEFAULT '',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    UNIQUE (document_id, parent_order)
);

CREATE TABLE child_chunks (
    chunk_id            UUID PRIMARY KEY,
    parent_id           UUID NOT NULL REFERENCES parent_chunks(parent_id) ON DELETE CASCADE,
    document_id         UUID NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    namespace           TEXT NOT NULL,
    chunk_order         INTEGER NOT NULL,
    overlap_prefix_len  INTEGER NOT NULL DEFAULT 0,
    heading_path        TEXT NOT NULL DEFAULT '',
    modality            TEXT NOT NULL DEFAULT 'text',  -- 'text' | 'image' | 'audio' | 'video' | 'mixed'
    asset_id            UUID REFERENCES media_assets(asset_id) ON DELETE SET NULL,
    content             TEXT NOT NULL,
    media_caption       TEXT,                          -- LLM-generated text surrogate for BM25 & rerank
    contextual_prefix   TEXT,                          -- reserved for optional Contextual Retrieval
    lexical_tokens      TEXT NOT NULL,                 -- Rust CJK + English pre-tokenized text
    embedding           vector(768) NOT NULL,          -- L2-normalized EmbeddingGemma 2 vector
    embedding_model     TEXT NOT NULL,                 -- e.g. "embeddinggemma-2-full:768"
    UNIQUE (document_id, chunk_order)
);

CREATE TABLE memory_jobs (
    job_id          UUID PRIMARY KEY,
    namespace       TEXT NOT NULL,
    job_kind        TEXT NOT NULL,            -- 'direct_ingest' | 'blackboard_consolidate'
    status          TEXT NOT NULL,            -- 'queued' | 'running' | 'succeeded' | 'retry_pending' | 'failed'
    document_id     UUID REFERENCES documents(document_id) ON DELETE SET NULL,
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    error_message   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

### Indexing Strategy
- **Dense vectors:** `pgvector` HNSW index on `child_chunks (embedding vector_ip_ops)`. Because `EmbeddingGemma 2` vectors are L2-normalized, inner product (`<#>`) is monotonically equivalent to negative cosine similarity with lower compute cost.
- **Full-text BM25:** Native PostgreSQL BM25 index on `child_chunks (lexical_tokens)` via `pg_textsearch` (`USING bm25`) or ParadeDB `pg_search` (`USING paradedb`), fed by Rust-side CJK + Latin tokenization so Chinese and English terms share consistent tokenization at both index and query time.
- **Metadata & provenance:** GIN indexes on `documents (metadata jsonb_path_ops)` and `documents (tags)`, plus B-tree indexes on `(namespace, source_id)` and `(namespace, recorded_at DESC)`.
- **Vector compatibility guard:** `child_chunks.embedding_model` records the active embedding checkpoint and dimension to detect mismatches before query execution or during future migrations.

---

## 4. Agent-Driven Retrieval and Context Assembly (`tachikoma-rag`)

Calling agents control **which tier** (`scope`) and **which strategy** (`mode`) to invoke, matching [blog §3.2](https://blog.b1indsight.dev/posts/2026_rag/#32-agent自检索) so exact identifier lookups never trigger vector search.

```mermaid
sequenceDiagram
    participant Agent as MCP Agent
    participant MCP as tachikoma-mcp
    participant BB as tachikoma-blackboard
    participant RAG as tachikoma-rag
    participant Models as tachikoma-models
    participant PG as tachikoma-store-pg

    Agent->>MCP: memory_query(scope, mode, query_modality, query, query_attachments, enable_query_captioning, filters, top_k, rerank)
    MCP->>RAG: execute_query(req)

    opt media query
        RAG->>RAG: validate and decode through ModelMedia
        opt captioning enabled without companion text
            RAG->>Models: describe_media(Query)
            Models-->>RAG: text surrogate or failure
        end
    end
    par Short-term lookup (live scope and text available)
        RAG->>BB: query_entries(namespace, session, query, filters)
        BB-->>RAG: BlackboardHits
    and Long-term lookup (when scope is long_term or both)
        alt mode == metadata_exact
            RAG->>PG: query_metadata_exact(filters, top_k)
            PG-->>RAG: ParentHits
        else mode == lexical_bm25 | vector | hybrid
            alt media hybrid with lexical terms
                par Native encoding
                    RAG->>Models: embed_query(media)
                    Models-->>RAG: Normalized 768-dim query vector
                and Lexical search
                    RAG->>PG: BM25(terms, filters, limit)
                    PG-->>RAG: Lexical children
                end
            else other routes
                opt mode includes BM25
                    RAG->>PG: BM25(terms, filters, limit)
                    PG-->>RAG: Lexical children
                end
                opt mode includes vector
                    RAG->>Models: embed_query(modality_input)
                    Models-->>RAG: Normalized 768-dim query vector
                end
            end
            opt vector available
                RAG->>PG: Vector search(vector, filters, limit)
                PG-->>RAG: Dense children
            end
            opt both routes active
                RAG->>RAG: rrf_fuse(k=60) -> Top-50 child candidates
            end
            opt rerank == true and text query available
                RAG->>Models: rerank(text_query, child_texts_and_captions, top_k) [jina-reranker-v3.5]
                Models-->>RAG: RelevanceScores -> Top-K child hits
            end
            RAG->>PG: parents(namespace, selected parent IDs and revisions)
            PG-->>RAG: Complete parent text and captions
            RAG->>RAG: parent_child_dedup + overlap_stitch + ascending_tail_format
        end
    end

    RAG-->>MCP: QueryResponse(blocks, formatted_context, media_attachments, degraded_flags)
    MCP-->>Agent: MCP tool result
```

### Routing Matrix

| `mode` | `query_modality` | Retrieval paths executed | Reranking (`jina-reranker-v3.5`) |
| --- | --- | --- | --- |
| `metadata_exact` | `text` | PostgreSQL metadata/tag/ID filter only | Skipped (deterministic match) |
| `lexical_bm25` | `text` | PostgreSQL BM25 over `lexical_tokens` | Optional when `rerank: true` |
| `vector` | `text` / `image` / `audio` / `video` / `mixed` | Full-modality `EmbeddingGemma 2` -> `pgvector` `<#>` | Runs if text query present; skipped with `rerank_skipped_reason` on pure non-text query unless `enable_query_captioning: true` |
| `hybrid` | `text` (or `mixed` with text) | Metadata filter + BM25 Top-50 + `pgvector` Top-50 -> RRF (`k=60`) Top-50 | Single-pass listwise over child text + `media_caption` surrogates -> Top-K (default 20) |
| `hybrid` | Pure `image` / `audio` / `video` | Native cross-modal `pgvector` Top-50 (plus BM25 if `enable_query_captioning: true` generates a text query) | Skipped with `rerank_skipped_reason: "non_text_query_without_text_surrogate"` unless `enable_query_captioning: true` |

[Query preparation](../../crates/tachikoma-rag/src/media.rs) sends only
the original media parts to the dense encoder. Companion text or generated
captions supply the lexical terms and the optional reranking query.
For media hybrid requests, BM25 can finish and release the store lock
while the encoder runs. Vector search uses the same connection after both
complete. A database error cancels the pending call. A model error still
allows lexical fallback. Text queries keep their lexical-first order.
Without either, `both` skips live lexical matching and uses the same filtered
durable vector path as `long_term`. Intentional bypass reports
`non_text_query_without_text_surrogate` without degradation. A failed
opt-in caption additionally reports `query_caption_unavailable`. A native
embedding failure without a lexical route returns `INFERENCE_ERROR`.
With a surrogate, hybrid fallback and reranker failure preserve the existing
score trace and reasons.

### Dual-tier text results

For `scope: "both"`, RAG looks up live matches in the requested namespace
and nonblank session while searching the same namespace's durable passages.
Metadata filters restrict both durable routes before scoring. Live notes
use lexical coverage. The text service requires enabled models for vector,
hybrid or reranked queries and limits these requests to 50 results.

The shared runtime ranks the whole candidate pool in one listwise call.
Charge the query and candidate string capacities against 32,768 bytes.
Copy exact text into compact strings when only spare capacity exceeds the
limit. The selected adapter checks borrowed originals before shortening.
Preserve the complete query. When clipping, remove leading whitespace
before ordering by byte length and reserve one nonblank character per
candidate before sharing the remaining bytes, shortest first.
Each UTF-8 prefix ends at a character
boundary. The [runtime](local-models-and-mcp.md#b-text-only-jina-reranking)
can shorten the excerpts further to fit the formatted token budget.
Only the model sees excerpts.
Original passages and trace IDs stay aligned with the returned scores.
By default, model errors or invalid scores preserve the previous ranking and report
`reranker_unavailable`. The synchronous evaluation fixture keeps full inputs.

`Memory::query_with_evidence` takes the same `tachikoma_core::QueryRequest`
from MCP and offline evaluation. It wraps the existing `Query` and an
optional `min_rerank_score`. A supplied minimum must be finite and applies
only to long-term hybrid text with reranking. RAG applies
it to successful rerank scores after both filtered routes and before
the global cutoff, parent expansion and MCP attachment projection.
The response retains the candidate trace. The accompanying
`EvidenceStatus` is `Accepted` for surviving blocks and `Insufficient`
for no survivors, including an empty pool. Any inference degradation
takes precedence and returns `Unavailable` with empty evidence. Errors
propagate normally. `None` returns no decision and powers the existing
`Memory::query` contract. See [calibration and trade-offs](../feature-walkthroughs/logseq.md#withhold-weak-evidence).

RAG checks every candidate's internal save revision before merging lexical
and vector evidence. Conflicting revisions of one document, or a selected
revision that disappears before parent expansion, fail the query with
`STORAGE_ERROR`. Retry against the current data. The first parent (including the single explicit-span
parent) uses the document UUID. Later parent IDs derive from the document
UUID and zero-based parent order. Re-saving the same layout preserves IDs.
Live notes have no parent.

Plain `lexical_bm25` without reranking pools both tiers by raw score.
A note with full coverage can win the only slot over a BM25 hit below 1.
For tied durable scores, both PostgreSQL before `LIMIT` and RAG before
the global cutoff compare source IDs bytewise, then positions numerically.
Live notes use their entry ID as the key with position zero. Increasing
`top_k` preserves the best-first prefix, including positions 2 and 10.

For vector, hybrid or reranked requests with `scope: "both"`, sort each
tier separately, then take durable rank 1, live rank 1, durable rank 2, live rank 2
and so on, skipping exhausted lists. Stop at one global `top_k` and
return the selected child hits best last. A combined block's `score` is
`1 / (60 + merged rank)`, counting from one. Its passage trace retains
the original `tier_score` and one-based `tier_rank` alongside any retrieval
and reranking evidence. Single-tier queries retain their original scores.
Parent expansion keeps the best citation per parent in context.

### Post-Rerank Aggregation and Cache-Friendly Formatting (blog §2.5)
1. **Parent-Child deduplication:** Map selected child chunks to their `parent_id`, deduplicating multiple hits under the same parent while retaining the highest child score for that parent.
2. **Adjacent overlap stitching:** When neighboring chunks from the same document appear in the result set, strip overlapping prefix characters (`overlap_prefix_len`) and stitch them in `chunk_order`.
3. **Delimiter framing and tail-weighted ordering:** Wrap each returned passage in fixed metadata delimiters (`<memory_block tier="..." doc_id="..." parent_id="..." score="..." source="..." heading="...">...</memory_block>`) and sort blocks in **ascending relevance order** so the highest-scoring context sits at the tail—leveraging LLM recency attention without invalidating prompt prefix caches.
4. **Original media passthrough:** Any hit linked to `media_assets` includes its `media_attachments[]` reference/payload alongside the text block so the calling agent can inspect the original diagram, image, audio, or video directly.

### Reserved Evolution Hooks
- **Contextual Retrieval (blog §1.3):** `child_chunks.contextual_prefix` is reserved to store prefix-cached document background summaries in a subsequent feature without schema migration.
- **Knowledge Graph (blog §3.3):** `documents.valid_from`, `valid_until`, and `recorded_at` preserve bitemporal semantics so a Graphiti-style entity/relation layer can attach cleanly after v1.
- **Automated Evaluation (blog §3.1):** Retrieval trace fields (candidate IDs, RRF ranks, rerank scores, and degradation flags) support downstream evaluation of statement-level recall, rank-aware precision, and answer relevance.

## Related Documents

- [Architecture Overview](./overview.md)
- [Local Full-Modality Models and MCP Contract](./local-models-and-mcp.md)
- [Multi-Agent Memory Feature Walkthroughs](../feature-walkthroughs/multi-agent-memory-flows.md)
