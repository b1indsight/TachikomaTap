# Abstention for reranked memory queries

Agents need a way to withhold weak retrieval results from their prompt.
Today even a question with no supporting passage can fill the entire
[Logseq top five](../feature-walkthroughs/logseq.md#reading-summaryjson).
Offer an explicit evidence cutoff for long-term hybrid text queries. Keep
ordinary search, indexing, model calls and the storage schema unchanged.
This decision concerns retrieval support. It cannot establish factual
entailment or generate an answer.

## Plan

### Acceptance demo

Save the [synthetic weather notes](../../crates/tachikoma-mcp/examples/logseq/fixture/pages/A.md)
in namespace `demo` with metadata `kind=pages`. Call `memory_query` with
the following arguments. Use a deterministic ranker for this contract demo.
The scores illustrate the boundary and do not prescribe a model threshold.

```json
{
  "namespace": "demo",
  "scope": "long_term",
  "mode": "hybrid",
  "rerank": true,
  "query": "Where is the Quartz7 serial number printed?",
  "filters": {"metadata": {"kind": "pages"}},
  "top_k": 5,
  "min_rerank_score": 0.4
}
```

* With the serial-number passage at 0.4 and all other children below it,
  expect `evidence_status: "accepted"`, that single child and its parent
  context. Do not pad the result with lower-scoring children.
* Ask when Quartz7's warranty expires. The page mentions the device but
  gives no warranty date. With a best score of 0.39, expect a successful
  response with the following fields, even though the trace has candidates.
  Expect the same outcome for an unrelated question below the cutoff or
  a filter matching no documents. Omitting the cutoff on the populated
  pool still returns the original ranked children.

```json
{
  "evidence_status": "insufficient",
  "degraded": false,
  "blocks": [],
  "formatted_context": "",
  "media_attachments": []
}
```

* Make the ranker return an incomplete score vector. Expect `unavailable`,
  empty evidence, `degraded: true` and `reranker_unavailable`. A storage
  failure remains a tool error. Neither is a successful abstention.

### Cross-module interface and behavior

* Add optional numeric `min_rerank_score` to the flat MCP arguments.
  Keep strict field validation and the existing Rust `Query` and
  `Memory::query(Query)` entry point. Provide a policy-aware RAG entry
  point alongside it, taking the same query and a finite minimum score.
  Both paths share routing and retrieval. Reject invalid thresholds and
  unsupported combinations explicitly. Limit the option to text,
  `long_term`, `hybrid`, `rerank: true`. Live notes, mixed tiers, pure
  media, metadata lookups and other ranking modes lack a common scale.
* [RAG](../architecture/memory-and-rag.md#dual-tier-text-results) owns
  the decision. Keep namespace and metadata restrictions on both routes.
  After successful reranking, admit children scoring at least the minimum
  before top K and parent expansion. Preserve best-last order, tie breaks,
  revision checks and the full diagnostic trace. Each selected parent
  may still contain neighboring text. An empty filtered pool needs no
  rerank call. A degraded embedding or rerank path takes precedence over
  emptiness and withholds fallback evidence for opted-in calls only.
* Return a typed decision alongside the RAG result. [MCP](../architecture/local-models-and-mcp.md)
  exposes it as `evidence_status` only for opted-in calls and derives
  attachments from surviving blocks. Only `accepted` permits context use.
  Keep diagnostics, degradation reasons and existing error codes. Legacy
  calls keep their response shape and fallback behavior. Update the tool
  description, architecture pages and [usage guide](../feature-walkthroughs/logseq.md)
  with these rules and a link to the end-to-end behavior test.

### Evaluation and acceptance

Extend the [offline evaluator](../architecture/logseq-evaluation.md) with
an optional cutoff bound to run selection and replay. For enabled runs,
save the decision and full rerank scores keyed by passage ID. Verify the
exact eligible prefix in best-first order up to five, including ties and
zero hits, against the requested cutoff in both ordinary and tree replay.
Keep full-length checks for legacy runs. Reject unexplained truncation,
extra hits, duplicates, foreign IDs, invalid scores, mismatched status or
context, incomplete candidate pools, broken run bindings and degraded
inference. Keep the dense-depth and model-cost checks for populated scopes.
Test empty filters through the service separately.

Use the existing synthetic smoke set for regression. Add reproducible
matched questions about present and absent facts, unrelated negatives,
paraphrases, filtered queries and multi-passage positives. Use independent
development examples to inspect best negative and required positive
scores. Choose the most restrictive cutoff preserving development Hit,
Recall and Complete at five and introducing no new false refusals. Check
whether it actually reduces false positives, including on close negatives.
Freeze the choice before measuring held-out cases. Report overlap and
misses even if no useful separation exists. Keep labels out of inference
and private graphs, weights and raw run artifacts out of the repository.

Compare disabled and enabled calls on identical frozen questions, filters,
model and candidate budgets separately for default spans and tree. Report
counts and rates for negatives returning any child and positives returning
none, plus macro Hit/Recall/Complete@5 over **all** positives, counting
abstentions as misses. For tree use full coverage of original evidence
occurrences by selected children. Report warm serial query p50/p95
including context assembly, sample sizes and model call counts. Verify
the real MCP path separately with deterministic boundary and failure cases.

### Rejected alternatives and reasons

* Always filling K feeds weak passages into prompts. Clearing only the
  formatted string leaves blocks and attachments available to the caller.
* Reciprocal rank fusion measures rank positions. Even unrelated lists
  have a first item. A relative gap can also penalize multiple good hits.
* A universal default would silently change existing searches. The
  [listwise runtime](../architecture/local-models-and-mcp.md#b-text-only-jina-reranking)
  scores depend on competing passages and clipping. The model interface
  guarantees finite values in candidate order, with no probability
  calibration. An explicit floor requires local calibration and may reject
  useful paraphrases or admit high-scoring material missing a key fact.
  A separate answer verifier would require another model contract and
  latency budget.
