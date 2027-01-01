# Logseq recursive chunking and evidence mapping

Measure how the [production splitter](postgres-memory-recursive-chunking.md)
affects retrieval of the [frozen Logseq evidence](logseq-retrieval-evaluation.md).
Keep the original judgments, split, model weights and retrieval policy fixed.
Service defaults, storage schema and the Shakespeare evaluation stay unchanged.

## Plan

### Acceptance demo

Use the [offline walkthrough](../feature-walkthroughs/logseq.md) environment
and a verified v2 snapshot. Run the three arms serially in fresh directories.

```sh
for arm in spans recursive-matched recursive; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" run --snapshot "$SNAP" --models "$MODELS" \
    --split dev --trial control --chunking "$arm" --name "chunks-$arm" || exit 1
done
for arm in recursive-matched recursive; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" replay --snapshot "$SNAP" --split dev \
    --trial control --chunking "$arm" --results "$C/logseq-chunks-$arm" \
    --control "$C/logseq-chunks-spans" --name "paired-$arm" || exit 1
done
```

For a synthetic page with two short bullets under one heading, a repeated
bullet under another and a long unbroken multibyte body, expect the first
two bullets to share a recursive child. One hit can cover both labels.
The repeated text at the other location earns no credit for either.
Only the expanded arm indexes the long body. A separate synthetic judgment
spanning two children is partial with one fragment, complete with both,
and counted once even if the fragments overlap. A returned parent can
complete that evidence only if its body covers the missing bytes.

On the frozen development set, check the spans control against the previous
44 questions, 38 positives and 49 required occurrences. Investigate any
departure from 41 complete at union, 38 after fusion, 36 after reranking and
37 in context before attributing differences to chunking. Trace the eight
original union misses through every stage in both recursive arms, including
new losses elsewhere. Publish aggregate results only. No holdout tuning.

### Cross-module interface and behavior

* The [offline adapter](../architecture/logseq-evaluation.md) accepts
  `--chunking spans|recursive-matched|recursive` on control runs and replay.
  Omitting the flag preserves existing commands, v1/v2 replay, selection
  digests and reports. No new freeze or label generation is required.
* The corpus adapter keeps the explicit saves for `spans`. For
  `recursive-matched` it clears spans on the exact same document bytes.
  For `recursive` it rebuilds bodies in source order from frozen blocks,
  including eligible bodies over 300 characters and long-only pages.
  Retain title, Markdown structure, scope metadata and source ancestry.
  Record exclusions such as empty, NUL or reserved text and account for
  every block. Fail on unexpected truncation or ingestion errors.
* The worker sends ordinary saves to [RAG](../architecture/memory-and-rag.md).
  Empty spans invoke automatic chunking with the default 4096 parent,
  768 child and at most 64 overlapping Unicode scalars within a parent.
  The splitter owns heading paths. Report changes from explicit ancestor
  headings as part of the matched comparison. Check receipts and embedding
  counts against actual stored passages in the disposable database.
* The adapter maps each frozen source, block ordinal and line to a half-open
  UTF-8 byte range in the submitted content or a skip reason. The worker
  exports the indexed child ranges, heading paths, overlaps and parent
  identities and ranges by revision. Verify slices and reconstructed bodies,
  including separators and suffixes. Record route ranks from the query
  trace, reranked candidates, ordered hits and distinct parents verified
  against the returned context. Keep layout inspection outside timed queries.
* Only the offline scorer resolves frozen gold IDs to source coordinates.
  For each question and stage, intersect selected ranges with each required
  original block body and union the intersections. Full coverage requires
  all body bytes, partial means some but fewer than all, and missing includes
  skipped evidence. Keep the full denominator. Exclude generated headings,
  metadata and separators from credit. Score actual parent bodies separately
  from child hits, including the single parent of an explicit-span save.
* Report complete, partial and missing counts and full recall for BM25@50,
  vector@50, their deduplicated union, RRF@50 (`k=60`), Jina@5 and context.
  Show each route's unique contributions, losses at each cutoff and gains
  or losses on parent expansion. Compare spans with matched first, then
  matched with expanded to isolate the corpus change.
* Bind new results to the verified manifest, ordered intents, split, arm,
  actual chunk settings, corpus, layout and retrieval configuration.
  Reject mismatched bindings, invalid ranges, inconsistent stage membership,
  reordered or incomplete rows, degradation and unexpected model calls.
  Keep all per-question data, mappings and logs in private ignored output.

### Rejected alternatives and reasons

Reimplementing the splitter or supplying predicted spans would bypass
production ingestion. Passage ordinals change with boundaries, text search
confuses duplicate occurrences and page membership rewards unrelated
siblings. Byte coverage provides an auditable lower bound even when another
passage expresses the same fact. Expanding the corpus in the only recursive
run would confound the effect of segmentation with newly indexed content.
