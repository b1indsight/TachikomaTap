# Multi-Agent Memory Feature Walkthroughs

This walkthrough guides reviewers through TachikomaTap's five core user-facing flows from trigger to observable outcome, including concurrency conflicts, backpressure, retries, and graceful degradation.

## Shakespeare text demo

Follow the [setup instructions](../../README.md#run-the-shakespeare-demo)
and run `cargo run --example shakespeare`. This executable subset of flows
1, 2 and 4 starts its own PostgreSQL cluster and chooses a free loopback
port. The full-system prerequisites below apply only to the planned flows.

1. The reader publishes a note. The editor sees it once via incremental
   sync. A stale write fails with `CONFLICT_VERSION_MISMATCH`, leaving the
   original note at cursor 1. Another session sees nothing.
2. The reader queues [three excerpts](../../crates/tachikoma-mcp/examples/shakespeare/corpus.rs)
   through `memory_save` and polls `memory_job_status` before querying.
   The editor searches with `rerank: false`. The best matches are Hamlet
   for `sleep perchance`, Macbeth for `murder sleep` and Romeo and Juliet
   for `rose sweet`. The highest-scoring block appears last in the context.
3. A combined search shows the live note and two saved passages with tier
   labels. Searching both tiers for `sleep` with one slot returns the note
   at its raw score of 1. A metadata filter selects only Macbeth with
   `query_modality` and `rerank` omitted. An unrelated word and a different
   namespace return no hits. Hybrid routing is rejected.
4. After the daemon restarts, both clients reconnect. The blackboard starts
   at cursor 0 and all three searches still pass before any new writes.
   Saving Hamlet again yields one hit. Replacing it under the same source
   removes the previous match for `perchance` and makes `arrows` searchable.

The [behavior test](../../crates/tachikoma-mcp/examples/shakespeare/main.rs)
runs this same scenario with `cargo test --example shakespeare`. A failed
check, failed ingestion or timeout exits with an error. The temporary
cluster lasts only for this run.

## Full-play retrieval evaluation

See the [measured results](shakespeare/README.md) for quality at three
cutoffs, question-type breakdowns, query latencies and individual rankings.

Run [the benchmark script](../../scripts/evaluate-shakespeare.sh) using
the [README prerequisites](../../README.md#evaluate-all-37-plays).
The preparation step checks the [XML manifest](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/plays.sha256)
and [model hashes](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/models.sha256).
The source is the [Moby text in Jon Bosak's XML edition](https://www.ibiblio.org/xml/examples/shakespeare/).
The evaluation uses all 37 plays, with no additional copies of the smoke
test passages.

1. Convert 750 scenes and 21 other sections into ordered speech spans.
   A reader sends each section to `memory_save`. Check the IDs and embedding
   counts reported by `memory_job_status`. All 31,014 speeches must be present.
   Repeated lines retain their individual locations. A citation such as
   `hamlet:8:19` identifies the XML file, one-based section and speech.
   Each hit includes the section title, speaker list and play-relative
   dialogue lines. The original spelling and punctuation are retained.
   The play, act, scene and speaker form the child heading for both
   retrieval paths. Neighboring speeches stay out of each embedding.
2. Compare filtered vector hits and parent context across a daemon restart.
   Then run the [160 questions](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/questions.tsv)
   without play, speaker or scene filters. Each play contributes one quotation,
   two paraphrases and one two-speech prompt. Twelve further prompts cross
   play boundaries. The server never receives the labels.
3. Warm each server route once and issue 160 sequential Streamable HTTP
   requests per route. Each requests five hits. The evaluator checks for
   missing model scores or degradation and reverses the best-last MCP blocks
   once. Query timing includes parent lookup and context delivery.
   Model startup, ingestion and offline scoring are outside query timing.
4. During hybrid reranking, compare the intact prompt with a client-side
   [split and merge](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/decompose.rs).
   For example, “Who murders sleep, and who wonders what dreams may follow
   death?” yields two independent searches. The English rules recognize
   repeated question words after “and”, coordinated targets after “find”,
   “identify” or “locate”, and “compare … with …”. Double-quoted text
   remains intact. Neither labels nor other questions guide the split.
   Keep the first five distinct IDs when alternating the two lists by rank,
   starting with the left list. Each subquery has its own reranker scores.
   A failed or degraded subquery invalidates the run. Time both sequential
   requests plus split and merge. Unsplit questions reuse the baseline
   response and its measured time plus the split check.
5. Check the two levels of output in `retrieval.jsonl`. Each recorded server
   response carries the ranked child hits and a `context` string. The
   [scorer](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/score.py)
   checks full section text, title, order, winning passage ID, parent ID
   and score. A repeated scene appears once, even when several of its
   speeches are hits. Split requests return two independent contexts.
6. Inspect `summary.json` for aggregate and per-type metrics. For each
   method, `context_at_5` gives the mean number of distinct parents of
   the five final hits, the mean share of facts supported anywhere in
   those parents and the median UTF-8 size of the received contexts.
   Split requests count bytes from both responses, including discarded
   hits. Only parents of retained hits earn coverage credit.
   Keep this separate from credit for the exact selected IDs. `rankings.tsv`
   contains the five best-first IDs per method in question order. The full
   `report.json` includes per-question hits, candidate traces, extractive
   answers, citations, gold evidence, latencies and metrics at 1, 3 and 5.
   For split questions, inspect `subqueries` for the two original lists
   and traces, or [splits.tsv](shakespeare/splits.tsv) for the subquery
   text and paired statement recall at five.
   The PostgreSQL cluster is discarded after the run. Identical document
   batches can reuse cached vectors. Queries are embedded live.

To rescore an existing run after checking the frozen labels, use Python 3.12.

```sh
evaluation=crates/tachikoma-mcp/examples/shakespeare/evaluation
python3 -m unittest discover -s "$evaluation"
cargo test --example shakespeare --features models evaluation::decompose
python3 "$evaluation/score.py" "${SHAKESPEARE_DATA:-target/shakespeare}"
```

The [deterministic MCP test](../../crates/tachikoma-mcp/examples/shakespeare/passage_tests.rs)
injects model failures and reverses a top-one decision to verify the order
of candidate selection and reranking. It checks heading-only matches,
parent deduplication, Unicode overlap removal, escaping and preservation of
the previous parent after a failed save. It also checks namespace isolation,
metadata filters, idempotent saves and removal of stale vectors.

For the plain BM25 cutoff, run `cargo test --example shakespeare lexical_ties`.
The fixture saves twelve identical passages and queries both tiers with
and without models. Read the hits best first by reversing the returned
blocks. The first two positions are 1 and 2 for each tested limit, and
position 10 follows position 9 whenever both are returned.

### Dual-tier query with fixture models

Run `cargo test --example shakespeare passage_tests` with PostgreSQL tools
on PATH. The [fixture tests](../../crates/tachikoma-mcp/examples/shakespeare/passage_tests.rs)
exercise the [Scenario C text request](../feature-record/dual-tier-hybrid-search-inference-errors.md#acceptance-demo)
without downloading models.

1. The reader and editor share a note. Search both tiers with a Hamlet
   filter. At two slots the note precedes the reranked dream speech.
   At one slot the speech wins. Check the stable parent ID, the full scene
   at the tail and the absence of Macbeth from the trace.
2. Switch sessions to exclude the note or namespaces to exclude all hits.
   Omitting the required session fails routing.
3. Inject an encoder failure or malformed vector. Observe BM25 evidence and
   explicit degradation in hybrid mode and `INFERENCE_ERROR` in vector mode.
   Compare a failed rerank with reranking disabled. Both candidates retain
   their scores, ordering and fusion evidence. Failure of both model stages
   preserves the lexical hit and both reasons.
4. Replace the scene between lexical and vector search. The reader gets a
   storage error and can retry without consuming mixed-revision evidence.

## Shared Starting Conditions

- One `tachikoma-tap` Rust daemon is running with Streamable HTTP MCP enabled (`http://127.0.0.1:8787/mcp`).
- All three local models are preloaded in server process memory:
  - Full-modality `EmbeddingGemma 2` (740M: text + vision + audio, BF16/FP32, L2-normalized 768-dim).
  - Strictly text-only `jina-reranker-v3.5` (Qwen3-0.6B backbone + `projector.safetensors`).
  - Local multimodal summarization and media-description LLM.
- PostgreSQL is reachable with `pgvector` and a native BM25 index enabled; the local content-addressed blob directory is writable.
- The pure in-process blackboard starts empty.
- Concurrent MCP agents (`agent-planner`, `agent-debugger`, `agent-reviewer`) connect under `namespace = "tachikoma-repo"`, `session_id = "sess-42"`.

---

## Flow 1: Real-Time Multi-Agent Context Sync on the In-Process Blackboard

- **Trigger:** `agent-debugger` discovers an operational fact and publishes it to the live session blackboard; `agent-reviewer` pulls incremental updates.
- **Steps:**
  1. `agent-debugger` invokes `blackboard_put` with `(namespace: "tachikoma-repo", session_id: "sess-42", topic: "pgvector-index", key: "hnsw-metric", expected_version: 0, ttl_seconds: 1800)`.
  2. `tachikoma-mcp` validates payload and inline attachment byte limits, then delegates to `tachikoma-blackboard::put_cas`.
  3. `tachikoma-blackboard` stores version `1`, increments `session_cursor` to `1`, and emits a non-blocking consolidation evaluation check.
  4. `agent-reviewer` invokes `blackboard_sync` with `since_cursor: 0`.
- **Success criteria:**
  - `blackboard_put` returns `{ entry_id, version: 1, session_cursor: 1, expires_at }` in memory latency without waiting for PostgreSQL or model inference.
  - `blackboard_sync` returns the version-`1` entry and `next_cursor: 1`; a subsequent call with `since_cursor: 1` returns an empty entry list.
- **Failure and edge outcomes visible to callers:**
  - **Concurrent write conflict:** if `agent-planner` submits `blackboard_put` on the same key with `expected_version: 0`, the call fails with `CONFLICT_VERSION_MISMATCH { expected: 0, actual: 1 }`; version `1` remains intact until the caller syncs and retries with `expected_version: 1`.
  - **Oversized inline attachment:** attaching a raw video or multi-MB image inline fails synchronously with `MEDIA_PAYLOAD_TOO_LARGE` before entering blackboard RAM.
  - **Daemon restart:** restarting `tachikoma-tap` wipes all blackboard state; `blackboard_sync(since_cursor: 0)` returns empty entries with `next_cursor: 0`, while already-internalized PostgreSQL memories remain intact.

---

## Flow 2: Direct Multimodal Memory Save and Transactional Document Replacement

- **Trigger:** `agent-planner` invokes `memory_save` with a Markdown design note and an attached PNG architecture diagram (or 16 kHz audio memo).
- **Steps:**
  1. `tachikoma-mcp` validates MIME type, byte/duration/frame bounds, and metadata schema, then enqueues a `direct_ingest` job in `memory_jobs` and returns `{ job_id, document_id, status: "queued" }`.
  2. `tachikoma-rag` persists the raw PNG to the local content-addressed blob directory and records its metadata (`sha256`, `storage_uri`, dimensions) for `media_assets`.
  3. The local multimodal LLM runs `describe_media` to produce a Markdown description/table extraction (`media_caption`).
  4. `tachikoma-rag` performs recursive Parent-Child chunking on the Markdown text (tracking `heading_path`, `chunk_order`, `overlap_prefix_len`), prepares child chunks for both text and the attached diagram, pre-tokenizes CJK + Latin terms into `lexical_tokens`, and embeds all child chunks in one unified 768-dim space via full-modality `EmbeddingGemma 2` (text chunks with `title: ... | text: ...`; diagram chunk without text task prefix).
  5. `tachikoma-store-pg` commits `documents`, `media_assets`, `parent_chunks`, and `child_chunks` in a single PostgreSQL transaction, replacing any previous chunks for `(namespace, source_id)` if `content_hash` changed, and marks `memory_jobs.status = "succeeded"`.
- **Success criteria:**
  - `memory_job_status(job_id)` transitions `queued -> running -> succeeded` with the committed `document_id`.
  - Re-saving the same `source_id` with identical content is idempotent; re-saving updated content replaces prior chunks atomically without leaving stale vectors or BM25 entries.
- **Failure and retry outcomes visible to callers:**
  - **Invalid media input:** unsupported MIME types or oversized assets fail synchronously at `memory_save` with `UNSUPPORTED_MEDIA_FORMAT` or `MEDIA_PAYLOAD_TOO_LARGE` (no job created, no blob written).
  - **Queue saturation:** if the bounded ingestion queue is full, `memory_save` fails synchronously with `JOB_QUEUE_SATURATED` so callers can back off.
  - **Transient storage or inference failure:** the worker marks the job `retry_pending` with bounded exponential backoff; once attempts are exhausted, `memory_job_status` reports `status: "failed"` with `error` diagnostics and no partial document rows committed.

---

## Flow 3: Automatic Blackboard Summarization into Long-Term Memory

### Run the two-client checks

Use the server tools from the [text demo](#shakespeare-text-demo) and put
`psql` on PATH. Each [behavior test](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests.rs)
starts a private cluster and uses deterministic inference. The second command
also needs the [native extensions](postgres-memory.md).

```sh
cargo test --locked --example shakespeare consolidation_tests
cargo test --locked --example shakespeare consolidation_tests -- --ignored
```

The default demo keeps automatic work disabled. For a persistent service,
prepare a dedicated indexed database, a persistent asset directory and the
[offline runtime](local-omni-inference.md). The operator entry point can pass
the same runtime used by text retrieval into the daemon.

```rust
use std::{num::NonZeroUsize, path::Path, sync::Arc, time::Duration};
use tachikoma_core::models::ModelRuntime;
use tachikoma_mcp::{Daemon, LocalMedia, Policy};

async fn start(database: &str, assets: &Path, models: Arc<dyn ModelRuntime>)
    -> anyhow::Result<Daemon>
{
    let media = Arc::new(LocalMedia::open(assets, Default::default())?);
    let policy = Policy {
        count: NonZeroUsize::new(8),
        tokens: NonZeroUsize::new(2048),
        idle: Some(Duration::from_secs(60)),
        pre_expiry: Some(Duration::from_secs(15)),
        max_batches: NonZeroUsize::new(2).unwrap(),
    };
    Daemon::production_with_runtime(database, models, media, Default::default(), policy).await
}
```

For a private extension-free PostgreSQL database use `Daemon::with_runtime`
with the same arguments. Keep the returned daemon alive and connect two MCP
clients to `daemon.url`. Follow the [acceptance calls](../feature-record/durable-blackboard-consolidation.md#acceptance-demo).

1. Put a decision from the first client. The second client can sync it
   immediately. Flush the database topic before the idle window expires.
   Expect one captured revision and a job UUID. Poll `memory_job_status`
   until the job succeeds, then repeat the flush for a zero count.
2. Query both tiers. Find the live entry and a `blackboard_summary` hit.
   Compare `metadata.sources` with the job's `sources`. A note with
   [attachments](blackboard-sync.md#share-original-media) retains the same
   ordered URIs and byte counts. An edit during inference keeps its own
   version eligible. The first job cites only the captured revision.
3. Put eight new notes in the same session or leave one untouched for
   60 seconds. Poll a long-term query for their summary. The one-second
   scan covers quiet sessions. Namespaces scope retrieval. Session IDs
   scope capture and identify sources within a namespace.
4. In `retry_budget_manual_recovery_and_new_version`, an invalid source
   list puts the job into `retry_pending` twice. During the first backoff,
   flush the same text in another namespace. It succeeds while the original
   entry still consumes all three injected failures. Three failures leave the
   note readable. The next explicit flush creates a fresh job against the
   same document. If every slot is occupied, retry after a job finishes.
5. Call `daemon.stop().await?` and restart with the same database, model
   ID and assets. The live feed starts empty. Search still finds committed
   summaries. A job interrupted by shutdown or owner loss reports failure.

The [failure regressions](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/regressions.rs)
hold a real job row across two lock timeouts. After release, expect a failed
receipt at zero attempts and a successful independent edit. Keeping that
lock through shutdown instead produces a cleanup error and startup recovery.
Another case stalls a query through the grace period and acquires the
private store lock from a separate connection before restarting the daemon.
The [ownership cases](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/ownership.rs)
try to publish from another connection, start a retry early, claim it from
the wrong backend after its deadline and submit stale work after the owner
starts the next attempt. Check that only the owner changes the receipt.
Even when that writer supplies incorrect document and passage citations,
the hit must match the reserved revisions. Repeating a successful reservation
returns the same job UUID. A forced key collision must leave the binding
intact. Restart after owner loss and check recovery without affecting live
owners.

Run the [lifecycle cases](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/lifecycle.rs)
with the same PostgreSQL prerequisites.

```sh
cargo test --locked --example shakespeare -- --include-ignored lifecycle:: ownership:: boundaries:: blocked_text_inference
cargo test --locked -p tachikoma-models --features pyo3 native_completion
cargo test --locked -p tachikoma-core --test summary_source
```

- Keep a v3 writer connected. The upgrade must roll back, old SQL must
  still work, and two v4 sessions must open together after disconnecting
  the writer. Check one version change and identical historical receipts.
- Supply a foreign attachment at the end of a two-entry snapshot. Both
  trigger paths must prevent reservations and media reads. Repeat with
  local handles and verify publication. For the same source ID vector,
  run `cargo test -p tachikoma-core --features serde_json/preserve_order --test summary_source`
  in a disposable checkout because optional dependencies can change the lockfile.
- Terminate the owning PostgreSQL backend during a save and a flush.
  Both workers must exit within two seconds. Reopen the store and check
  committed history, interrupted receipts and the released revision.
- After a backend disconnect, wait until flush returns `STORAGE_ERROR`.
  A new note must be readable with `consolidation_scheduled=false`.
  Expect `stop` to report an unconfirmed unlock. Reopen the database and
  verify an earlier successful receipt. With two indexed stores, closing
  one must leave the other store's shared lock in place.
  Check false in passive mode and true on a live or coalesced wake.
- Have a custom producer ignore namespace, session and topic filters.
  First select both topics and verify a single committed snapshot. Then
  try an empty topic list and a partially matching batch. Expect a released
  claim, no additional jobs, no media reads and no inference.
- Return an empty claim in the requested session, including for `topics=[]`.
  Both capture paths must suppress automatic retry. With no claim, the same
  flush must return a null job ID and zero entries.
- Drop the daemon after receiving a job UUID and pausing a separate query.
  Wait for the listener to close, release both model calls and verify query
  success. Take the private lock from a separate connection and check that
  the original receipt succeeded on the first attempt.
- On a four-thread runtime, hold a summary destructor through forced
  shutdown. Release it inside the cleanup window and immediately acquire
  the private lock from another connection. Repeat beyond the deadline
  and expect an incomplete shutdown. After releasing the task, restart
  and check that the interrupted receipt is failed in both cases.
- Query literal Jina markers with a compatible test ranker. Check the
  original query, both passage markers and the scores on their trace IDs.
- Hold one receipt through repeated timeouts. An unrelated save must publish
  before the lock is released. After release the first receipt must settle.
- Disconnect during a locked reservation. Releasing the lock permits one
  replacement. Holding it through shutdown leaves the original intact and
  allows a new session to acquire the private lock.
- Block synchronous embedding past the shutdown deadline. Expect an
  incomplete-shutdown error, then release the call and reuse the model.
- Cancel queued and dispatched work on the real scheduler. Only dispatched
  work retains its guard until completion. Release the controlled panic
  and check shared runtime reuse and final slot release.
- Force formatted summary overflow. Check ordered entry splits within one
  attempt, one publication, and a terminal error for a single oversized note.
- Rank 50 long UTF-8 passages with `top_k=1`. Check one model call, scores
  for all original trace IDs and an unabridged winning block.

---

## Flow 4: Agent-Driven Exact Lookup and Dual-Tier Hybrid Text Query

- **Trigger:** `agent-reviewer` queries TachikomaTap via `memory_query`, choosing either deterministic metadata lookup or dual-tier hybrid RAG retrieval.

### Path A — Exact Metadata / ID Lookup (`mode: "metadata_exact"`)
- **Steps:** Agent calls `memory_query(scope: "long_term", mode: "metadata_exact", filters: { metadata: { ticket_id: "TT-104" } })`.
- **Success criteria:** `tachikoma-store-pg` resolves matching parent passages directly via indexed metadata filters without calling `EmbeddingGemma 2` or `jina-reranker-v3.5`.

### Path B — Dual-Tier Hybrid Text Query (`scope: "both", mode: "hybrid", query_modality: "text", rerank: true`)
- **Steps:**
  1. `tachikoma-rag` executes short-term blackboard lookup and long-term hybrid retrieval in parallel.
  2. Long-term retrieval encodes the text query with `EmbeddingGemma 2` (`task: search result | query: ...`), fetches BM25 Top-50 (over text + `media_caption`) and `pgvector` `<#>` Top-50 (over all modalities in the shared 768-dim space), and merges candidates via RRF (`k = 60`).
  3. `jina-reranker-v3.5` scores the merged Top-50 candidate texts and `media_caption` surrogates in one LBNL listwise pass and selects Top-K.
  4. `tachikoma-rag` maps child hits to parents (deduplicating repeated parent hits), stitches overlapping adjacent chunks using `overlap_prefix_len`, wraps each passage in `<memory_block ...>` delimiters, sorts blocks in **ascending relevance order (highest score at the tail)**, and attaches original `media_attachments[]` for any hit linked to `media_assets`.
- **Success criteria:**
  - Response clearly distinguishes `tier="short_term"` live blackboard entries from `tier="long_term"` internalized blocks.
  - Multimodal matches (e.g., Flow 2's PNG diagram) return both their text caption block and the original image attachment reference.
  - Highest-relevance block appears last in `formatted_context`.
- **Failure and degradation outcomes visible to callers:**
  - **Reranker runtime failure (e.g., OOM on oversized batch):** `tachikoma-rag` retries with a reduced candidate window or falls back to RRF ordering, returning `degraded: true` and `degradation_reason: "reranker_unavailable"` so the agent knows reranking did not run.

---

## Flow 5: Cross-Modal Non-Text Query (Image, Audio, or Video)

- **Trigger:** An agent calls `memory_query` with `scope: "long_term"`, `query_modality: "image"` (or `"audio"` / `"video"`), and a `query_attachments[]` item.
- **Steps:**
  - **Default path (`enable_query_captioning: false`, no companion `query` text):**
    1. `tachikoma-models` validates and normalizes the query media and encodes it directly via full-modality `EmbeddingGemma 2` (omitting text task prefixes).
    2. `tachikoma-store-pg` runs metadata-filtered `pgvector` `<#>` similarity search across all stored modalities (text, images, audio, video).
    3. Text-only BM25 and text-only `jina-reranker-v3.5` are skipped cleanly.
  - **Opt-in caption-assisted path (`enable_query_captioning: true` or companion `query` text supplied):**
    1. The local multimodal LLM generates a text surrogate for the query media (or uses the caller's companion text), enabling full BM25 + cross-modal `pgvector` RRF fusion and `jina-reranker-v3.5` listwise reranking.
- **Success criteria:**
  - Default path returns cross-modal hits with `degraded: false` and `rerank_skipped_reason: "non_text_query_without_text_surrogate"`.
  - Caption-assisted path returns hybrid + listwise-reranked results with `rerank_skipped_reason: null`.
- **Failure outcomes visible to callers:**
  - Calling `mode: "lexical_bm25"` with a pure non-text query and `enable_query_captioning: false` fails synchronously with `INVALID_QUERY_ROUTING`.

---

## Behavior Test Traceability (Planned)

| Walkthrough Flow | Target Implementation PR | Planned Behavior Test Suite |
| --- | --- | --- |
| Flow 1: Blackboard sync, CAS conflict, restart volatility | `feat/blackboard-and-mcp-core` | `crates/tachikoma-mcp/tests/blackboard_sync.rs` |
| Flow 2: Direct multimodal save & atomic replacement | `feat/postgres-hybrid-rag` | `crates/tachikoma-rag/tests/multimodal_ingest.rs` |
| Flow 3: Background LLM auto-summarization & retry | `feat/durable-blackboard-consolidation` | `crates/tachikoma-mcp/examples/shakespeare/consolidation_tests.rs` |
| Flow 4: Exact metadata & dual-tier hybrid text query | `feat/postgres-hybrid-rag` | `crates/tachikoma-rag/tests/hybrid_query.rs` |
| Flow 5: Cross-modal non-text query & reranker skip | `feat/local-model-runtime` + `feat/postgres-hybrid-rag` | `crates/tachikoma-rag/tests/cross_modal_query.rs` |

## Related Documents

- [Architecture Overview](../architecture/overview.md)
- [Memory Tiers, Storage, and RAG Pipeline](../architecture/memory-and-rag.md)
- [Local Full-Modality Models and MCP Contract](../architecture/local-models-and-mcp.md)
- [Feature Record: Multi-Agent Dual-Tier RAG Memory](../feature-record/multi-agent-rag-memory.md)
