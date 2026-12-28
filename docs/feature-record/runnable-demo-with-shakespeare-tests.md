# Runnable Shakespeare memory demo

**Goal**

Let two MCP clients share a reading note and retrieve individual Shakespeare
passages across a daemon restart. Measure how dense retrieval, rank fusion
and a learned reranker affect the evidence and answers returned for the same
questions. The [memory flows](../feature-walkthroughs/multi-agent-memory-flows.md)
remain text-only. The existing lightweight demo stays runnable without models.

## Plan

### Acceptance demo without model downloads

With Rust and PostgreSQL server tools on the path, run the following from the
repository root as an ordinary user.

```sh
cargo run --example shakespeare
```

The example starts a private, disposable PostgreSQL cluster and a loopback
Streamable HTTP server on an available port. Two independent MCP clients use
the same namespace and session. The example prints the actual returned passages,
their sources and the checks below, exits nonzero on a mismatch or timeout,
and stops its own services. It needs no existing database, model weights or
network access to fetch the corpus. A second run starts clean.

1. The reader publishes a note about sleep via `blackboard_put` with
   `expected_version: 0`. The editor sees version 1 once via `blackboard_sync`
   from cursor 0, then no changes from cursor 1. A stale create returns
   `CONFLICT_VERSION_MISMATCH` with expected 0 and actual 1. The original
   note and cursor survive. A different session cannot see the note.
2. The reader calls `memory_save` for three bundled, attributed English
   excerpts. Each has a stable source ID and play, act and scene metadata.
   Poll `memory_job_status` until each job succeeds before querying. Show
   the job error and stop if ingestion fails.
3. The editor sends this `tools/call` payload. Both Hamlet and Macbeth
   mention sleep. The extra term distinguishes the passage in Hamlet.

```json
{
  "name": "memory_query",
  "arguments": {
    "namespace": "shakespeare",
    "scope": "long_term",
    "mode": "lexical_bm25",
    "query_modality": "text",
    "query": "sleep perchance",
    "top_k": 2,
    "rerank": false
  }
}
```

The last and highest-scoring `<memory_block>` in `formatted_context` must
match the last item in `blocks`. Check the returned text and source against
these independent expectations, using a top-one limit for the other queries.

| Query | Expected best source | Passage contains |
| --- | --- | --- |
| `sleep perchance` | `hamlet-3-1` | To sleep, perchance to dream |
| `murder sleep` | `macbeth-2-2` | Macbeth does murder sleep |
| `rose sweet` | `romeo-and-juliet-2-2` | smell as sweet |

4. Repeat the sleep query with `scope: "both"`, the shared session and room
   for all hits. Show the live note and saved passages with distinct tier
   labels. An exact metadata lookup for Macbeth returns only its passage.
   An unrelated term or a different namespace returns no long-term hits.
5. Restart the daemon against the same database, reconnect both clients and
   repeat the reads before any writes. Sync returns no entries and cursor 0.
   The three source checks still pass. A behavior test also re-saves identical
   content and then replaces a passage under the same source ID, checking for
   duplicates and stale matches.

### Passage retrieval and evaluation

With the pinned local checkpoints and Python inference dependencies installed
as documented in the README, run the model-enabled example from the workspace.

```sh
cargo run --release --example shakespeare --features models -- --evaluate
```

1. Load a fixed English corpus from Hamlet, Macbeth and Romeo and Juliet.
   Include at least 60 separately addressable passages so the top-50 pool
   can miss relevant evidence. Include the original excerpts, adjacent
   speeches and similar distractors. Bundle edition attribution and preserve
   play, act, scene, speaker and line or passage offsets.
2. Send each scene through `memory_save`, wait for successful jobs, and
   query individual passages through `memory_query`. For example, compare
   the evidence for sleep in two plays with the following tool arguments.

```json
{
  "namespace": "shakespeare-eval",
  "scope": "long_term",
  "mode": "hybrid",
  "query_modality": "text",
  "query": "Who murders sleep, and who wonders what dreams may follow death?",
  "top_k": 5,
  "rerank": true
}
```

   The reference answer requires evidence from Macbeth 2.2 and Hamlet 3.1.
   Retrieving just one of those two facts earns half the statement recall.
   Record misses as measured outcomes. Never force either passage into the
   candidate list or assert that reranking must improve a score.
3. Run BM25, vector-only, hybrid and hybrid with reranking over identical
   questions and filters. Use at least 20 fixed questions covering quotations,
   paraphrases and multiple evidence passages. Freeze relevant passage IDs,
   acceptable supporting spans per reference claim and answer relevance
   labels before scoring. Keep all labels on the evaluator side.
4. Print a comparison table and write a machine-readable report with corpus
   and model revisions, questions, gold IDs, ranked hits, stage scores, cited
   answers, per-query metrics and macro averages. Capture warm query p50/p95
   latency separately from startup, ingestion and evaluation. Publish measured
   results and reproduction instructions with the walkthrough.
5. Restart against the same cluster and check stored vectors are reusable.
   Re-saving a scene must preserve passage identity without duplicates.
   Replacing it must remove stale text and vector candidates together. A
   failed embedding must leave the previous complete scene visible. Verify
   filters apply to both retrieval paths and reranking sees candidates
   beyond the final cutoff.

### Metric definitions

Use best-first unique passage IDs, reversing the MCP context order once.
Score the same ranking at K = 1, 3 and 5. Count missing slots as misses and
count each relevant passage or reference fact at most once. For answerable
questions with no hits, give zero credit and record an empty answer.

| Metric | Per-question calculation |
| --- | --- |
| Hit@K, Precision@K, Recall@K | Any relevant hit, relevant hits divided by K, and relevant hits divided by all gold passages |
| MRR@K | Reciprocal rank of the first relevant hit within K, zero if absent, averaged across questions |
| MAP@K | Sum of precision at relevant ranks divided by min(K, gold count), averaged across questions |
| nDCG@K | Binary gain discounted by log2(rank + 1), divided by ideal discounted gain |
| Statement recall@K | Fraction of reference claims supported by at least one retrieved gold evidence span |
| Extractive answer relevance@K | Fraction of returned answer statements labelled relevant to the question |

For answer evaluation, take the first complete sentence of each selected
passage in rank order, deduplicate and cite it. Use the same extraction rule
for all routes. Label sentence relevance independently of passage relevance.
Check every citation against its stored text. This measures the relevance of
an extractive answer, with no claim about generative model faithfulness.
Validate metric arithmetic with a small hand-ranked case including a missed
fact, a duplicate and an irrelevant first result. See the
[evaluation goals](../architecture/memory-and-rag.md#reserved-evolution-hooks)
and [RAG evaluation discussion](https://blog.b1indsight.dev/posts/2026_rag/).

### Cross-module interface and behavior

Use the [Rust module boundaries](../architecture/overview.md#module-map) and
the [MCP tool fields](../architecture/local-models-and-mcp.md#mcp-tool-surface).
The example owns the corpus and expectations. It talks to the same daemon as
other clients, with no direct database writes or play-specific server logic.

- `tachikoma-mcp` hosts the same five tools. The model-enabled daemon
  accepts long-term text `vector` and `hybrid` routes and `rerank: true`
  on ranked long-term searches. Metadata lookup bypasses inference.
  Unsupported combinations still return `INVALID_QUERY_ROUTING`.
  The lightweight profile and volatile blackboard retain their existing behavior.
- `tachikoma-core` defines `Embedder`, `Reranker` and passage store contracts.
  Extend long-term blocks with stable passage ID, parent ID, position and
  provenance. Trace lexical and vector ranks, fusion score and rerank score
  per candidate. Preserve `doc_id`, `source` and best-last formatted context.
- `tachikoma-models` runs the text path of
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
  and listwise [Jina Reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5)
  locally through an optional in-process Python binding. Pin dependencies
  and model revisions, review any custom model code before loading and
  keep weights outside Git. Document Jina's non-commercial license.
  Use the [documented prefixes and precision](../architecture/local-models-and-mcp.md#2-in-process-full-modality-local-model-runtime-tachikoma-models)
  and reject nonfinite or mismatched embeddings.
- `tachikoma-rag` splits each scene into ordered, non-overlapping speech
  passages before embedding. The scene is the parent. Each independently
  retrievable passage is a child. Preserve multiple hits from one scene for
  passage evaluation. Retrieve up to 50 per route, fuse by passage ID with
  reciprocal rank fusion (constant 60), then rerank up to 50 candidates
  before applying `top_k`. Report degradation on inference failure. The
  evaluator must fail visibly if a requested model stage did not run.
- `tachikoma-store-pg` commits the scene, passages, tokens, normalized
  768-dimensional vectors, model identity and job success atomically.
  Filter namespace and metadata before scoring. Compute BM25 over passages
  and exact inner products over PostgreSQL arrays for the small demo corpus.
  The private cluster starts clean, so this change needs no persistent
  schema migration. The [production index design](../architecture/memory-and-rag.md#indexing-strategy)
  remains unchanged.

Update the README, architecture overview and walkthrough together with
the implementation. Separate deterministic fixture checks from the full
checkpoint-backed measurement run.

### Rejected alternatives and reasons

- A search over files alone cannot demonstrate independent clients sharing
  live state or the different restart behavior of the two tiers.
- A three-passage corpus fits entirely inside the candidate pool. It cannot
  expose first-stage recall losses or distinguish several hits in one scene.
- Using lexical overlap as a substitute for either model would undermine
  the comparison of semantic retrieval and learned reranking.
- Requiring a native vector index would complicate disposable cluster setup.
  Exact scans provide a reproducible baseline but do not test HNSW speed or
  approximate recall. Keep model downloads optional for the original demo.
