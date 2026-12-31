# Dual-tier hybrid text search and inference failures

**Goal**

Deliver [Scenario C](multi-agent-rag-memory.md#scenario-c-agent-driven-self-routing-and-hybrid-retrieval)
for text clients, retaining the [model-free demo](runnable-demo-with-shakespeare-tests.md#acceptance-demo-without-model-downloads).
Blackboard lifecycle, schema changes, model loading, media and evaluation are outside this change.

## Plan

### Acceptance demo

Given a session note matching “sleep”, a saved Hamlet scene with two speeches
and a Macbeth distractor, use the text fixture with a reranker that prefers
the speech containing “dream”.

```json
{"name":"memory_query","arguments":{"namespace":"shakespeare","session_id":"reading","scope":"both","mode":"hybrid","query_modality":"text","query":"sleep","filters":{"metadata":{"play":"Hamlet"}},"top_k":2,"rerank":true}}
```

Expect a live note followed by the dream speech and its stitched parent at
the tail. At one slot only the best durable hit remains. Other sessions
cannot supply live hits. Filtered documents must stay out of the trace.
A failed query encoder leaves lexical evidence in hybrid mode and returns
an inference error in vector mode. A failed reranker preserves prior order.
A concurrent replacement must never combine different saves of one document.

### Cross-module interface and behavior

- [RAG](../architecture/memory-and-rag.md) combines session-scoped live
  matches with independently ranked long-term hits. Document filters and
  model inference apply only to durable passages. Plain lexical queries
  keep the demo's raw scores. Tied passages retain source and numeric
  position order across limits and model profiles. For vector, hybrid or reranked queries
  across both tiers, alternate by rank, durable first, and fill vacant
  slots from the remaining list. Keep original scores and ranks in trace
  and use reciprocal rank for the combined score. Apply one global top_k
  and present the best hit last.
- Long-term core Block and context gain parent_id equal to the stable
  doc_id. Revision stays internal. Keep child-level blocks, existing
  attributes, single-tier scores and the demo's model-free routing.
- [MCP](../architecture/local-models-and-mcp.md) defaults omitted query_modality
  to text and rerank to false for Scenario C. It reports INFERENCE_ERROR for
  vector encoding failures and explicit embedding_unavailable or
  reranker_unavailable degradation for successful fallbacks. Preserve both
  reasons if both stages fail. Storage errors remain separate.
- Extend the [walkthrough](../feature-walkthroughs/multi-agent-memory-flows.md)
  with fixture coverage of these outcomes.

### Rejected alternatives and reasons

Comparing raw note coverage with arbitrary model logits makes the cutoff
depend on score scale. Alternating sacrifices score margins across tiers
but preserves each tier's order. Deduplicating by passage ID alone can
merge stale lexical evidence with a new vector score. Reject conflicting
revisions before fusion, accepting a retry during replacement.
