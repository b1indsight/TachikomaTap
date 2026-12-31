# Local document and long-term memory retrieval

Measure where supporting passages disappear from hybrid text results. Adopt
the smallest change that improves evidence recovery at five within the
existing reranking budget. Keep the current defaults if the evidence is
weak, costs grow materially or a safety or quality check fails.

## Plan

### Acceptance demo

Use the [offline evaluation](../feature-walkthroughs/logseq.md) with one
frozen v2 snapshot, the same verified local models and a fresh disposable
store per run. Also exercise the ordinary memory API with synthetic manuals.
Give two sections in the current edition identical child text and distinct
headings. Put stronger matches in an excluded edition and a separate namespace.

```json
{"name":"memory_query","arguments":{"namespace":"manuals","scope":"long_term","mode":"hybrid","query":"How do I reset the tide sensor?","filters":{"metadata":{"edition":"current"}},"top_k":5,"rerank":true}}
```

Today, a child ranked 51st on both routes cannot enter fusion. With enough
disjoint higher-ranked distractors and a depth of 100, its two contributions
can put it in the first 50. Use deterministic scores to verify this case and
that the reranker can select the child. In a separate context trial the
reranker can distinguish the two sections by heading. Only eligible child
IDs earn credit. An excluded hit must never reach the trace, reranker or
returned context. Replacing a document during retrieval must never mix
revisions. A failed embedding preserves lexical fallback and a failed
reranker preserves the prior order with the existing degradation reasons.

### Cross-module interface and behavior

* Keep [memory routing](../architecture/memory-and-rag.md#dual-tier-text-results),
  MCP requests, storage schema and model interfaces compatible. PostgreSQL
  applies explicit namespace, document, source, tags and metadata constraints
  before both cutoffs. Keep access, session, provenance, validity and revision
  boundaries intact. Leave live notes, lexical-only access without models,
  media and exact metadata queries unchanged.
* In the offline comparison, vary the hybrid retrieval depth per route
  (50, 100, 200) independently of the 50-passage fusion cutoff. Keep the
  same reciprocal rank scoring, ties and one listwise rerank. Separately
  compare body-only input with bounded heading and ancestor context already
  attached to the same child. Respect input limits and keep original
  passage text, IDs and revision-pinned parent expansion. Measure filtered
  cases separately. Use public synthetic distractors to isolate the effect
  of explicit prefiltering without relaxing real query scopes.
* The [evaluation adapter](../architecture/logseq-evaluation.md) owns run
  configuration and replay checks. Bind experimental traces to their
  settings, snapshot, split and ordered intents. Preserve strict baseline
  replay. Only the scorer sees judgments. Keep all private inputs, traces,
  outputs and diagnostics local in ignored directories. Publish aggregates
  and synthetic checks only.
* On development data, count evidence lost by route union, fusion and final
  ordering. Compare paired wins and losses, macro recall and completeness
  at five, hit rate, MRR, nDCG and scenario denominators. Include negative
  returns, earlier mentions, superseded evidence, filter leaks, candidate
  counts, model calls, input sizes and warm p50/p95 latency. Distinguish
  missing groups from zero errors.
* Prefer a single change improving recall without reducing completeness.
  Freeze the choice and settings before a paired baseline and candidate
  holdout run. Require a consistent gain, no boundary violations, no
  additional model calls and no material regressions in grouped quality,
  historical conflicts, negatives, latency or the Shakespeare regression.
  Report small samples and uncertainty. If no candidate qualifies, retain
  the baseline and document the comparison. Update the walkthrough with
  reproduction steps and the architecture page for any adopted behavior.

### Rejected alternatives and reasons

Increasing the shared pool constant also increases rerank cost and changes
request limits. Injecting whole parents can expose unrelated passages and
exhaust the text budget. Inferring scope or supersession from query wording
can hide valid history. Dataset-specific rules, extra generative calls and
remote inference would compromise generality or local operation.
