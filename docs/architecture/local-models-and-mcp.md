# Local Full-Modality Models and MCP Contract

This document defines the module boundaries for `tachikoma-core` traits, the in-process full-modality model runtime (`tachikoma-models`), and the Streamable HTTP MCP server interface (`tachikoma-mcp`).

## 1. Core Cross-Module Contracts (`tachikoma-core`)

`tachikoma-core` owns all shared types and async traits so storage, RAG orchestration, model runtimes, and MCP handlers remain decoupled and testable.

```rust
#[derive(Clone, Copy, Debug)]
pub enum MemoryScope {
    ShortTerm,
    LongTerm,
    Both,
}

#[derive(Clone, Copy, Debug)]
pub enum RetrievalMode {
    MetadataExact,
    LexicalBm25,
    Vector,
    Hybrid,
}

#[derive(Clone, Copy, Debug)]
pub enum MediaModality {
    Image,
    Audio,
    Video,
}

pub struct MediaAssetRef {
    pub asset_id: AssetId,
    pub modality: MediaModality,
    pub mime_type: String,
    pub storage_uri: String,
    pub byte_size: u64,
}

```

The scope and asset types above describe the integration target. The implemented
[model contract](../../crates/tachikoma-core/src/models.rs) lives separately in
`tachikoma_core::models`. Share an `Arc<dyn ModelRuntime>` across workers.
The caller resolves each asset and supplies owned modality parts in order.
A summary batch pairs each `Entry` snapshot with its own attachments and includes
the namespace and session ID. The runtime has no store, blackboard or job handle.

| Operation | Input and scheduling | Successful result |
| --- | --- | --- |
| `embed_query` | One `ModalityInput`, interactive | One normalized vector |
| `embed_documents` | 1–32 inputs, `DocumentSource::DirectSave` for saves or `DocumentSource::Consolidation` for background work | Vectors in input order |
| `rerank` | Query string and 1–125 candidate strings, interactive | Finite scores in input order |
| `describe_media` | One media part and optional hint, `CaptionPurpose::Query` for interactive work or `CaptionPurpose::DirectSave` for ingestion | Markdown caption and extracted tags |
| `summarize_blackboard` | 1–32 entries, background | Title, Markdown, tags and exact input UUIDs |

Keep candidate IDs alongside the strings, apply top-k after scoring, and skip
text ranking for pure media queries without a text surrogate. Persist the
configured `model_id()` with vectors and use a distinct ID when the embedding
checkpoint or framing changes. These routing and persistence steps belong to
the integrating caller.

## 2. In-Process Full-Modality Local Model Runtime (`tachikoma-models`)

Enable `pyo3` and call [`FullModels::load`](../../crates/tachikoma-models/src/full.rs)
once with trusted local Transformers directories. The [offline walkthrough](../feature-walkthroughs/local-omni-inference.md)
covers dependencies, configuration and the runnable smoke test. The [resident process](../feature-walkthroughs/resident-mcp.md) uses this
runtime for both writers and all clients. For Shakespeare evaluation,
`LocalModels::load`
keeps its synchronous `TextModels` interface and text cache identity. Both
loaders share one process-wide reservation. A concurrent load returns `Busy`
until initialization fails or the previous worker finishes releasing its
models, even if the startup caller cancels. Share the loaded handle.

### A. Full-modality EmbeddingGemma 2

The worker loads the text, vision and audio components together on CPU at
BF16 or FP32. The pinned text evaluation package includes all three sets
of weights. Its tokenizer is paired with the Transformers EmbeddingGemma 2
processor, Gemma 4 image processor and audio feature extractor, and
EmbeddingGemma 2 video processor. The runtime checks the expanded 8,192-token
window, mean-pools non-padding positions in FP32, L2-normalizes, and verifies
768 finite components and unit length.

Only pure text gets `task: search result | query: {query}` or
`title: {title} | text: {content}` with `none` for a missing title. Mixed
inputs preserve their part order with native placeholders. Adjacent text
fragments form one string for reserved-token validation. Supply JPEG, PNG
or WebP bytes, interleaved float PCM, or RGB8 frames with dimensions and source
fps. Rust selects the first frame in each populated second. Only selected
frames, their source indices, the source frame count and timing cross into
Python. Both processors use the whole source second as the frame label,
preserving gaps below 1 fps. The embedding processor uses up to 140
tokens per frame. The worker applies EXIF orientation, composites transparent
pixels onto white and scales 16-bit grayscale PNGs across the full 8-bit
range. It retains only RGB pixels. It resamples audio to
mono 16 kHz. It pads 10 ms clips to 161 samples so the first analysis window
is valid. Image budgets are 70, 140, 280, 560 or 1,120 tokens.

### B. Text-only Jina reranking

The verified `jina-reranker-v3.5` package (CC-BY-NC-4.0) bundles its
Qwen3 backbone and projector in the same safetensors file. Both runtime
paths pin the local modeling code and config hashes and reject a local
`custom_generate` entry before loading any Jina implementation. Both reject
Qwen turn delimiters, end-of-text tokens and Jina embedding markers in the
query or any candidate before formatting the prompt. Both Jina adapters
inspect the original text in Rust, including tails beyond the excerpt.
The full runtime checks borrowed strings before queue admission and checks
the actual excerpts again before inference. Other runtimes can accept
these literal markers through the default `validate_rerank_text` hook.
The full path uses
that revision's prompt and marker positions, checks the formatted token
count against `rerank_tokens` and obtains cosine scores from one listwise
forward pass. On overflow, halve Unicode candidate prefixes and measure
the new prompt with the same tokenizer. Keep the full query, list order
and markers. Stop when the prompt fits or each candidate is down to one
nonblank character. Report a context error if that minimum cannot fit.

### C. Local instruct generation

A configured Transformers Gemma 4 instruct checkpoint with vision, audio
and a chat template processes attachments directly. The runtime rejects
tokenizer control strings in user-supplied text before rendering the chat
template, including in entry fields and caption hints. It reserves
space for the configured completion after counting the formatted prompt
with expanded media placeholders. Overflow raises `ContextLimit` across
the Python and Rust boundary. A fitting request uses greedy
generation, decodes only new tokens and validates a single JSON object
(optionally fenced as JSON). Unknown fields, blank required text and invalid
tags fail the operation. For summaries, the model supplies only the title,
Markdown and tags. Rust verifies that snapshot IDs are unique before admission
and fills `source_entry_ids` in snapshot order after validating the completion.
UUIDs consume no completion tokens.

### D. Inference resource governor

A [dedicated thread](../../crates/tachikoma-models/src/scheduler.rs) owns
initialization, decoding, preprocessing and inference. One slot serializes
all three models. The bounded queue dispatches interactive work first,
then saves, then background consolidation. Ties preserve submission order.
Only the runtime assigns priority, using the operation and its caller workflow.
Documents re-enter the dispatch queue individually so a query can run
between documents. Continuous queries can delay background work.

The scheduler also limits outstanding requests to queue capacity plus one.
One reservation covers the whole batch through delivery, including remaining
inputs, accumulated results and unread replies while the caller is suspended.
Cancellation removes queued work immediately. Active work keeps its reservation
until the worker finishes. Either admission or enqueue can return `Busy`.

The runtime reserves a configured workspace plus 17 MiB per outstanding
request for media, text, container allocations and results. Before loading,
it uses the pinned Transformers resolver for both standard single files and
indexed shards. It rejects filename and configuration overrides, distributed
checkpoints and adapters. Keep the local directories immutable during startup.
The worker constructs model shapes on the PyTorch meta device and checks each
safetensors package against them, allowing tied heads to share their source
matrix. After loading it checks actual parameter and buffer sizes. This
controls admission. Allocator overhead and peak activation memory depend on
the host and inputs. Size the workspace accordingly.

Rust checks item counts separately from allocated buffer sizes. MIME, duration
and frame limits apply before admission. The worker checks WebP canvas headers
against the remaining pixel budget before opening the decoder. PNG chunks
including those after pixel data must pass length and CRC checks. One request
allows 16 million image pixels and 1 MiB of PNG ancillary chunks and inflated
metadata. Document batches carry both remaining counts between dispatches.
The worker caps decompression, retaining only raw EXIF and XMP text profiles
until it applies orientation. It scales low-bit grayscale transparency keys
to match the decoded samples. For RGB16 transparency, TorchVision reads
the checked PNG at full precision to distinguish colors with identical
high bytes. It checks sample values, visual token budgets and exact
prompt lengths before the corresponding expensive operations. `ModelError` distinguishes
invalid input, overload (`Busy`), startup, worker, inference and output failures.
Only explicit validation and decoder errors become `Invalid`. Unexpected
Python exceptions during inference stay `Inference`. Callers own backoff and retry decisions.

---

## 3. Streamable HTTP MCP Server Contract (`tachikoma-mcp`)

`tachikoma-mcp` uses the official Rust MCP SDK (`rmcp`) mounted over `axum` Streamable HTTP so multiple concurrent agents connect to the single daemon process.

All constructors keep rmcp's Host checks and allow one HTTP origin derived
from the actual listener address, including the assigned port. The path is
independent of this policy. Native clients can omit `Origin`. See the
[connection examples](../feature-walkthroughs/resident-mcp.md#start-and-connect).

### MCP Tool Surface

| MCP Tool | Purpose | Key Input Fields | Key Output Fields |
| --- | --- | --- | --- |
| `blackboard_put` | Create or CAS-update a short-term entry | `namespace`, `session_id`, `topic`, `key`, `agent_id`, `content`, `attachments[]?`, `tags[]?`, `ttl_seconds`, `expected_version` | `entry_id`, `version`, `session_cursor`, `expires_at`, `consolidation_scheduled` |
| `blackboard_sync` | Pull incremental or filtered blackboard updates | `namespace`, `session_id`, `since_cursor`, `topic?`, `tags[]?`, `limit` | `entries[]`, `next_cursor`, `has_more` |
| `blackboard_delete` | Delete a short-term entry | `namespace`, `session_id`, `topic`, `key`, `expected_version?` | `deleted`, `session_cursor` |
| `blackboard_flush` | Manually trigger auto-summarization for a session | `namespace`, `session_id`, `topics[]?` | `job_id`, `entries_captured` |
| `memory_save` | Directly ingest a text or multimodal document | `namespace`, `source_id`, `title`, `agent_id`, `content`, `attachments[]?`, `tags[]?`, `metadata?`, `valid_from?` | `job_id`, `document_id`, `status` |
| `memory_query` | Agent-routed query across short-term and/or long-term tiers | `namespace`, `session_id?`, `scope`, `mode`, `query_modality?` (default `text`), `query?`, `query_attachments[]?`, `filters?`, `top_k`, `rerank?` (default `false`), `min_rerank_score?`, `enable_query_captioning?` | `blocks[]` (ascending relevance), `formatted_context`, `media_attachments[]`, `evidence_status?`, `degraded`, `degradation_reason?`, `rerank_skipped_reason?` |
| `memory_delete` | Remove a long-term document and its chunks | `namespace`, `document_id?`, `source_id?` | `deleted_documents`, `deleted_chunks` |
| `memory_job_status` | Query async ingestion or summarization job state | `job_id` | `status`, `job_kind`, `document_id?`, `attempt_count`, `retry_at?`, `error?`, `sources?` |

**[Consolidation](memory-and-rag.md#backpressure-and-failure-handling).**
A true `consolidation_scheduled` means the board sent a wake or found one
already queued. A closed receiver returns false even if the daemon still
holds a worker handle. Live puts and reads continue after backend loss.
Thresholds determine when a job is actually created. Only the two runtime
constructors enable this. Passive profiles return false and reject
flush with `CONSOLIDATION_DISABLED`. Flush accepts a nonblank namespace and
session and optional exact topic names. Omit topics to select all eligible
revisions. An empty array selects none. An empty capture returns
`{"job_id":null,"entries_captured":0}`. Capacity is checked before selection.
A successful nonempty capture returns after PostgreSQL reserves the job.
Use its UUID to poll. The job kind is `blackboard_consolidate` or
`direct_ingest`. Summary hits carry the original descriptors in
`metadata.sources.entries[].attachments`. Direct media children use the
same indexes as text and return [original references](#attachment-input-contract).

Runtime-enabled puts reject U+0000 in namespace, session, topic, key or
agent ID before publishing media. PostgreSQL cannot persist those fields.
A permanent source rejection on flush returns `INVALID_INPUT`. A direct
save targeting a summary source in the same namespace also returns
`INVALID_INPUT`. Other database failures retain `STORAGE_ERROR`.

Dropping `Daemon` closes the listener and lets accepted calls and jobs drain
while the Tokio runtime remains active. Only an explicit force signal
cancels handlers and summary tasks. Use `Daemon::stop` to wait for cleanup
and check its result. The default local media adapter keeps its temporary
directory alive through the last handler, batch or blocking file operation.
Explicit stop reports incomplete cleanup if a file operation still owns
the directory. Caller-provided directories remain under caller control.

`Daemon::stop` closes the listener and allows five seconds for HTTP and both
workers to drain. At the deadline MCP signals every active tool handler,
including requests waiting on interactive models. A weak HTTP factory
prevents idle connections from retaining the store. MCP aborts the direct
writer and signals the scanner to close admission, cancel all summary
tasks and join them. A shared two-second cleanup deadline covers handler
and worker exit, failure of remaining reservations on the same backend,
database closure and outstanding inference. `PgStore::close` also enforces a
two-second limit when used alone. It checks that dispatched PostgreSQL commands
have completed and sends a protocol cancellation for a stalled command
before failing its own queued, running and retrying jobs. Before reporting success, the store
waits for PostgreSQL to confirm release of this session's advisory locks
and for the connection driver to exit. Other production writers keep
their shared locks. A lost connection leaves remote unlock unconfirmed,
even when the local driver has exited. Shutdown reports incomplete in that
case or on cleanup timeout. The next startup checks owner liveness again.

Synchronous text embedding and reranking can continue inside a blocking
thread after cancellation. Each call retains its model reference until it
exits. FullModels shares one scheduler and set of weights across service
views. The daemon's direct and consolidation views share a shutdown
tracker. Each dispatch uses just the tracker of the submitting view.
A queued cancellation drops its guard immediately. A dispatched operation
holds the guard through native return or panic even when the reply is
abandoned. The last scheduler handle also tracks model destruction and
release of the process slot. Other users can keep their own handles open.
Shutdown uses the remaining cleanup time to wait for the daemon's work.
It reports incomplete shutdown if inference is still running or database
cleanup failed. Callers keep ownership of any shared model handles.
A new local model load can remain busy until the old call and all other
holders have released the model.

Standalone Rust callers should retain `memory.blocking_calls()`, stop new
submissions, finish or cancel callers, drop the memory handles and join the
writer. Await `drained()` on the returned tracker when present. It covers
blocking document validation, layout and publication as well as this
instance's tracked inference. A different `Memory` using the same weights
gets its own tracker. Custom runtimes that detach work must implement
`ModelRuntime::tracked` and keep a guard on the actual operation through
completion. The default assumes that dropping the future stops the work.
The tracker cannot observe independent tasks started by a custom adapter.

**[Live text sync](../feature-walkthroughs/blackboard-sync.md).** Omitted tags default to an empty list. Sync combines exact topic equality with all requested tags, case-sensitively. A positive limit defaults to 100. If further matches exist, resume after the last returned entry. Otherwise `next_cursor` covers the session through all skipped entries, including on an empty page. For conditional writes, use the version returned for that entry. Versions can skip numbers and are unique within a session until restart. Delete without a version is unconditional. Missing notes have version zero and return `deleted: false` on an unconditional delete. Blank fields or tags, TTL outside the [board limits](memory-and-rag.md#eviction-and-attachment-bounds) and oversized notes return `INVALID_INPUT`.

### Durable text tools

[Indexed memory](../feature-walkthroughs/postgres-memory.md) accepts optional
`tags`, `valid_from` and `valid_until` on `memory_save`. Times are RFC 3339.
The start defaults to recording time. An explicit start must precede the
end, including for historical intervals. When a save has attachments but
no explicit start, an already expired end returns `INVALID_INPUT` before
publication. `LongTermStore::valid_interval` uses the same typed timestamp
parameters and PostgreSQL clock as replacement. The driver converts each
instant to whole microseconds relative to 2000-01-01 UTC. Two endpoints
that coincide at this precision fail the strict comparison. Omitting the
end skips the interval query. The statement releases the connection before
media validation acquires a worker permit. PostgreSQL checks the actual
recording time again at commit, so a deadline can still expire during
attachment processing or inference. Validity is provenance
for future temporal retrieval and does not exclude results. Long-term hits expose
`agent_id`, `source`, `tags`, validity and `recorded_at` separately from
merged document and passage metadata. They also report parent ID, parent
order, one-based passage position, byte offsets and overlap length.

Use any combination of `filters.metadata`, `filters.tags`,
`filters.document_id` and `filters.source_id`. IDs are exact and tags are
case-sensitive. Metadata-only requests require a nonempty filter.
For `memory_delete`, send a namespace and exactly one nonblank source ID
or document UUID. Invalid selector combinations return `INVALID_INPUT`.
Counts cover committed documents and child passages. A missing document
or cancelled first save returns two zeroes. Live notes are unaffected.

### Attachment Input Contract

Use `attachments` on `blackboard_put` and `memory_save`, or
`query_attachments` on `memory_query`. Durable media operations require
`Daemon::with_runtime`, `Daemon::production_with_runtime` or `Daemon::production_at`.
Each object requires `mime_type` and exactly one string field, `base64`
(standard padded alphabet) or `uri` (a store-issued
`blob:sha256:<namespace-sha256>-<original-sha256>` in lowercase hex).
No paths or network access. The namespace must match the request.
Sync omits empty attachments and returns `mime_type`, `uri` and original
length `bytes` for each handle in input order. Send only MIME and URI
when reusing a handle. A put replaces the entire attachment list.

Accept at most four inputs, 128 KiB decoded per inline input, 32 MiB per
original and 32 MiB total counting duplicates. The HTTP transport has its
own 4 MiB request limit. Dimensions must be positive, at most 8,192 per
axis and 8,388,608 pixels per image or frame.

| MIME | Accepted profile |
| --- | --- |
| `image/jpeg` | One JPEG still ending at EOI |
| `image/png` | One static PNG ending at IEND |
| `image/webp` | Simple single VP8 or VP8L WebP, without extended canvas |
| `audio/wav` | Little-endian RIFF WAVE with 16-byte PCM fmt, 16-bit mono or stereo at 8–96 kHz, optional LIST/JUNK and one final data chunk, up to 330 seconds |
| `video/x-yuv4mpeg` | YUV4MPEG2 with W, H, F and Ip in order, even dimensions, 1–120 fps, at most one positive pixel aspect ratio or `A0:0` for unknown, C420, C420jpeg or C420mpeg2, plain FRAME lines, at most 120 frames. Optional `XCOLORRANGE=FULL` or `XCOLORRANGE=LIMITED` once, default limited. Reject conflicting or unknown range declarations. |

For `memory_save` and `memory_query`, the adapter checks inline bytes and
reused local URIs against the same model limits before publication, job
creation, PCM/RGB conversion or inference. Each saved original has its own
encoder request. Query attachments share one budget. Each request allows
up to 16 MiB of encoded image bytes and MIME strings, decoded f32 PCM and
RGB frames combined. Still images share 16 million pixels and 1 MiB of
PNG ancillary data including inflated profiles and text.
[PNG preflight](../../crates/tachikoma-media/src/png_metadata.rs) scans through
IEND before pixel decoding, checks CRCs and keyword separators, and bounds
zlib output by the remaining allowance plus one detection byte. The
[shared fixtures](../../fixtures/png-metadata.json) exercise both the adapter
and the independent model decoder.

Passive imports and blackboard puts use the same streaming checks with a
64 MiB metadata ceiling per PNG, matching the adapter's decoder allowance.
They can retain a valid PNG whose metadata exceeds the model limit.
Reattaching a local URI repeats the checks for the receiving operation.
Exceeding the 1 MiB PNG metadata budget on a durable save or query returns
`MEDIA_PAYLOAD_TOO_LARGE` with limit `png_metadata`. Malformed chunks return
`UNSUPPORTED_MEDIA_FORMAT`.

For model input, audio must be 16–48 kHz and 10 ms to 30 s per clip, up to
60 s combined. Video must be at least 8 by 8 and yield at most 32 sampled
frames combined. Failure of a format or budget check rejects the entire
input batch.

**Resolving an existing handle.** Direct ingestion and summary workers use
`LocalMedia::resolve` to check the namespace, digest and length of a stored
original. The resolver validates still images again, including the 1 MiB
PNG metadata ceiling. It parses WAV and Y4M using the storage profiles above
and converts their payloads to PCM and RGB. A storage-valid 4 by 2 clip can
therefore resolve successfully. The [runtime](../../crates/tachikoma-models/src/full/input.rs)
rejects that clip at admission. It independently checks audio rate and
duration, video geometry and frame counts, and actual buffer capacities.
The model worker also enforces the image budgets and processor context.
A live attachment can pass storage validation and still fail consolidation.

A save containing U+0000 in a document field, tag, span heading or nested
metadata key or value returns `INVALID_INPUT` before publishing any original
or reserving a job. The [shared query entry point](../../crates/tachikoma-rag/src/validation.rs)
returns `INVALID_INPUT` for blank namespaces, zero `top_k` or U+0000 in
query text, source ID, tags or nested filter metadata keys and values.
Namespace and session ID also reject U+0000 except on a purely local
`short_term` text query using `lexical_bm25` without attachments, captioning,
reranking or filters. The passive board compares the entire scope exactly.
Queries with scope `both` or `long_term` enforce the database restriction before
attachment processing, captioning, encoding or database access. Incompatible routes still return
`INVALID_QUERY_ROUTING` and database failures return `STORAGE_ERROR`.

Use `image`, `audio`, `video` or `mixed` for `query_modality`. All inputs
must match the named kind unless using `mixed`. Supply one to four inputs,
`vector` or `hybrid`, a durable scope and `top_k` from 1 to 50. Omit
`query` for native retrieval. A companion query takes precedence over
`enable_query_captioning`, which defaults to false. Query inputs never
publish files. Each selected media child contributes one `media_attachments`
entry containing `doc_id`, `passage_id`, `asset_id`, `modality`, `mime_type`,
`bytes` and `uri`. Only MIME and URI are needed to reuse it.

Resolution holds one media worker permit from the namespace and identity
checked read through conversion. It decodes signed little-endian PCM and
uses the declared BT.601 range when converting 4:2:0 frames to RGB8.

Before loading models, the binary runs `LocalMedia::check_writable` on
a blocking worker. Both the probe and publication open a separate lock
handle relative to the same pinned directory and hold its exclusive
lock through staging and cleanup. The quota scan counts all files,
including any abandoned stages.

The [media adapter](../../crates/tachikoma-media/src/lib.rs) admits two
blocking operations per shared instance. A validated batch retains its
permit through publication or drop. Transient queries reuse the validated
image and share immutable image, PCM and RGB buffers between captioning and
embedding. The final buffer owner releases the batch permit, even when a
cancelled caller leaves a model worker running. Reads verify the digest and enforce
the caller's byte ceiling. Complete validation and board preflight precede
publication. The final atomic board write repeats version and capacity checks.
See the [operator walkthrough](../feature-walkthroughs/blackboard-sync.md#share-original-media)
for import, restart and retention.

### Structured Error and Degradation Semantics

| Code / Flag | Trigger Condition | Caller-Visible Behavior |
| --- | --- | --- |
| `CONFLICT_VERSION_MISMATCH` | `blackboard_put` / `blackboard_delete` `expected_version` does not match current version | Write rejected; response includes `{ expected, actual }` so caller can sync and retry. |
| `INVALID_INPUT` | Ambiguous input or missing, malformed or foreign URI | Supply exactly one source in the current namespace. |
| `MEDIA_BUSY` | Both media permits in use | Retry later (`retryable: true`). |
| `STORAGE_ERROR` | Unreadable or inconsistent storage | Check the private directory and original integrity. |
| `UNSUPPORTED_MEDIA_FORMAT` | Unsupported MIME type or unparseable media header | Rejected synchronously before storage or inference. |
| `MEDIA_PAYLOAD_TOO_LARGE` | Attachment exceeds inline RAM cap, blob byte limit, audio duration, or video frame cap | Rejected with `limit` and `max`, including for count, pixel and storage quotas. |
| `INVALID_QUERY_ROUTING` | Incompatible parameters (e.g., `mode: "lexical_bm25"` with no text query and `enable_query_captioning: false`) | Rejected synchronously with actionable routing guidance. |
| `JOB_QUEUE_SATURATED` | Bounded ingestion/consolidation queue full under heavy load | `memory_save` / `blackboard_flush` returns retryable error; `blackboard_put` still succeeds and re-triggers consolidation later. |
| `INFERENCE_ERROR` | Query encoding fails or yields an invalid vector in vector mode | Returns `stage: "embedding"`. Requests requiring models on a model-free server still fail routing. |
| `degraded: true` + `degradation_reason` | Hybrid query encoding or requested reranking fails | By default, `embedding_unavailable` retains BM25 candidates for optional reranking and `reranker_unavailable` preserves prior ranking. With a minimum score both withhold evidence. The trace and ordered failure reasons remain available. |
| [`evidence_status`](../feature-walkthroughs/logseq.md#withhold-weak-evidence) | `min_rerank_score` supplied on reranked long-term hybrid text | `accepted` permits context use. `insufficient` and `unavailable` return empty blocks, context and attachments. Other routes reject the option. |
| `rerank_skipped_reason` | Pure non-text query executed without text surrogate or `enable_query_captioning` | Not an error (`degraded: false`); explicitly tells the agent that native cross-modal vector scores were returned without text reranking. |

## Related Documents

- [Architecture Overview](./overview.md)
- [Memory Tiers, Storage, and RAG Pipeline](./memory-and-rag.md)
- [Multi-Agent Memory Feature Walkthroughs](../feature-walkthroughs/multi-agent-memory-flows.md)
