# Runnable Shakespeare memory demo

**Goal**

Let two MCP clients share a reading note and retrieve individual Shakespeare
speeches across a daemon restart. Compare dense retrieval, rank fusion,
learned reranking and query decomposition across 37 plays. The
[memory flows](../feature-walkthroughs/multi-agent-memory-flows.md) remain
text-only. The three-excerpt demo stays available as a quick smoke test.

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

### Full-play evaluation corpus

Use all 37 plays in the [Moby Shakespeare XML collection](https://www.ibiblio.org/xml/examples/shakespeare/)
marked up by Jon Bosak. Keep the source attribution and the original English
spelling, punctuation and line order. Bundle the verified corpus or provide
a checksum-pinned download with a reusable local cache. Keep the three
smoke-test excerpts out of this index to avoid duplicating those speeches.

| Coverage of the pinned edition | Speeches | Dialogue lines | English words |
| --- | ---: | ---: | ---: |
| Hamlet | 1,138 | 4,014 | 29,559 |
| Macbeth | 649 | 2,385 | 16,436 |
| Romeo and Juliet | 841 | 3,093 | 23,905 |
| All 37 plays, including the three above | 31,014 | 107,791 | 811,350 |

Count each XML `SPEECH` once, including speeches with several speakers.
Count its `LINE` elements and match `[A-Za-z]+(?:['-][A-Za-z]+)*` in their
text after excluding inline stage directions. Preserve dialogue following
an inline direction. The SHA-256 of the source manifest is
`16bc159610ab57e2ad49c3f531d7bad64accb7cb8bf042ac398d03fdf2399d71`.
Reconstruct the manifest in the source directory with
`shasum -a 256 *.xml | LC_ALL=C sort -k2` using the original filenames.

Index one non-overlapping passage per speech. Keep each occurrence even
when a line repeats elsewhere. A stable citation identifies the play, act,
scene or special section, speech ordinal, speaker list and line range.
The 750 scenes contain 30,993 speeches. Include the other 21 speeches
directly under prologues, epilogues and inductions as well. Do not pad
the corpus by duplicating text or counting overlapping windows. Use play,
act and scene as the parent heading and append the speaker for each
child. Both BM25 and the document encoder use this path. The reranker
and citation checks still use the original speech.

### Passage retrieval and evaluation

With the pinned local checkpoints and Python inference dependencies installed
as documented in the README, run the model-enabled example from the workspace.

```sh
cargo run --release --example shakespeare --features models -- --evaluate
```

1. Verify the corpus manifest and send each scene or special section through
   `memory_save`. Wait for successful jobs. Before scoring, reconcile the
   source inventory with committed passage IDs and embedding counts from
   `memory_job_status` per section and per play. Require all
   31,014 passages to be searchable by both retrieval methods. Stop on
   missing, duplicated, truncated or unembedded speeches. Print coverage
   separately from the quality scores.
2. Query individual passages through `memory_query`. For example, compare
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
3. Run BM25, vector-only, hybrid, hybrid with reranking and its query
   decomposition variant on the same
   160 questions. For each play include one quotation, two paraphrases
   and one question requiring multiple speeches. Add 12 cross-play
   questions, including the sleep comparison. Search all 37 plays on
   every scored query without prefiltering by the expected play, scene
   or speaker. Freeze relevant passage IDs, supporting spans per reference
   claim and answer relevance labels before scoring. Keep all labels on
   the evaluator side. For the sleep comparison, search the two questions
   about murder and dreams separately and return at most five distinct
   passages total. Leave a single question or quoted line intact. Compare
   recall and latency with the intact prompt even when splitting hurts.
4. Print a comparison table and write a machine-readable report with corpus
   and model revisions, questions, gold IDs, ranked hits, stage scores, cited
   answers, per-play passage counts, per-query metrics, overall macro
   averages and breakdowns by question type. Capture warm query p50/p95
   latency separately from startup, ingestion and evaluation. Publish measured
   results and reproduction instructions with the walkthrough.
5. Restart against the same cluster and check stored vectors are reusable.
   Re-saving a scene must preserve passage identity without duplicates.
   Replacing it must remove stale text and vector candidates together. A
   failed embedding must leave the previous complete scene visible. Verify
   filters apply to both retrieval paths and reranking sees candidates
   beyond the final cutoff. When two hits share a scene, expect both in
   `blocks` and one complete scene in `formatted_context`. Even a single
   selected child returns the full parent there. The highest scoring
   child determines the parent's score and citation.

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
| Parent coverage at five | Fraction of reference claims with a supporting speech in any verified parent of the five final hits, excluding parents of discarded hits |
| Extractive answer relevance@K | Fraction of returned answer statements labelled relevant to the question |

For answer evaluation, take the first complete sentence of each selected
speech in rank order, using the full speech for a sentence fragment.
Deduplicate and cite the extracts. Use the same extraction rule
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
The example owns XML parsing, source attribution, the corpus inventory and
expectations. It talks to the same daemon as other clients, with no direct
database writes or play-specific server logic.

- `tachikoma-mcp` hosts the same five tools. The model-enabled daemon
  accepts long-term text `vector` and `hybrid` routes and `rerank: true`
  on ranked long-term searches. Metadata lookup bypasses inference.
  Unsupported combinations still return `INVALID_QUERY_ROUTING`.
  The lightweight profile and volatile blackboard retain their existing behavior.
- The demo client detects two coordinated English requests from the prompt
  alone. It sends each through the existing reranked hybrid MCP route and
  interleaves best-first hits by rank, keeping each passage once. Retain
  both traces and fail the run if either model path degrades. This leaves
  the server contract and single-query baselines unchanged.
- `tachikoma-core` defines `Embedder`, `Reranker` and passage store contracts.
  Accept an optional full `heading_path` per span, defaulting to the parent
  title. Accept `overlap_prefix_len` in Unicode characters, defaulting to
  zero. Verify the prefix matches the preceding sibling's suffix. Keep
  non-overlapping speeches separated by their original newline.
  Allow `memory_save` to carry ordered text span boundaries and provenance.
  Preserve single-passage saves when spans are absent. Extend long-term
  blocks with stable passage ID, parent ID, position and provenance.
  Trace lexical and vector ranks, fusion score and rerank score
  per candidate. Preserve `doc_id`, `source` and best-last formatted context.
- `tachikoma-models` runs the text path of
  [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2)
  and listwise [Jina Reranker v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5)
  locally through an optional in-process Python binding. Pin dependencies
  and model revisions, review any custom model code before loading and
  keep weights outside Git. Document Jina's non-commercial license.
  Use the [documented prefixes and precision](../architecture/local-models-and-mcp.md#2-in-process-full-modality-local-model-runtime-tachikoma-models)
  and reject nonfinite or mismatched embeddings.
- `tachikoma-rag` validates the spans, splits each scene or special section
  at those boundaries and embeds the passages in batches. Each section is
  a parent and each speech is a retrievable child. Preserve multiple hits from one scene for
  passage evaluation. Retrieve up to 50 per route, fuse by passage ID with
  reciprocal rank fusion (constant 60), then rerank up to 50 candidates
  before applying `top_k`. Report degradation on inference failure. The
  evaluator must fail visibly if a requested model stage did not run.
  After Top K, fetch only the selected parent revisions in one batch.
  Format each long-term parent once, in ascending best-child score order,
  stitching consecutive children without repeating declared overlaps.
  Live notes stay independent. Never mix a previous hit with a newer save.
- `tachikoma-store-pg` commits the parent, passages, tokens, normalized
  768-dimensional vectors, model identity and job success atomically.
  Filter namespace and metadata before scoring. Compute BM25 over passages
  and exact inner products over PostgreSQL arrays for the full corpus.
  The private cluster starts clean, so this change needs no persistent
  schema migration. The [production index design](../architecture/memory-and-rag.md#indexing-strategy)
  remains unchanged.

Update the README, architecture overview and walkthrough together with
the implementation. Separate deterministic fixture checks from the full
checkpoint-backed measurement run.

### Rejected alternatives and reasons

- A search over files alone cannot demonstrate independent clients sharing
  live state or the different restart behavior of the two tiers.
- A few dozen hand-picked excerpts leave most of the corpus inside the
  top-50 pool. Whole plays supply competing speeches, recurring imagery and
  similar wording across works without selecting distractors to fit the queries.
- Using lexical overlap as a substitute for either model would undermine
  the comparison of semantic retrieval and learned reranking.
- Requiring a native vector index would complicate disposable cluster setup.
  Exact scans provide a reproducible baseline but do not test HNSW speed or
  approximate recall. Keep model downloads optional for the original demo.
- Reusing the separately labelled paraphrases would supply information
  unavailable at query time. Text-only rules keep the experiment local
  and reproducible but miss implicit requests and ambiguous conjunctions.
- Embedding entire neighboring speeches blurs the target of each citation.
  Fetching the parent after ranking preserves child-level evaluation and
  gives the caller surrounding dialogue without indexing it repeatedly.
