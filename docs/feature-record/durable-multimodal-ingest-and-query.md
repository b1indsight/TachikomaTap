# Durable multimodal ingestion and cross-modal queries

**Goal**

Let agents save and retrieve original images, audio and video across restarts
through the existing runtime daemon. Keep live notes volatile, preserve the
text-only Shakespeare example and historical evaluation, and leave the resident
CLI to the next phase. This implements the [three media scenarios](multi-agent-rag-memory.md#001-load-full-modality-local-model-runtime-in-process-approved)
within [dual-tier integration](dual-tier-integration.md).

## Plan

### Acceptance demo

Start the runtime daemon with a private database, a persistent blob directory
and shared local models. Using two MCP clients, substitute an inline PNG and
poll the save job to completion before querying.

```json
{"name":"memory_save","arguments":{"namespace":"team","source_id":"design","agent_id":"planner","title":"Design","content":"# Notes\nReview the figure.","attachments":[{"mime_type":"image/png","base64":"<PNG>"}]}}
{"name":"memory_query","arguments":{"namespace":"team","scope":"long_term","mode":"hybrid","query":"diagram","top_k":5,"rerank":true}}
{"name":"memory_query","arguments":{"namespace":"team","scope":"long_term","mode":"hybrid","query_modality":"image","query_attachments":[{"mime_type":"image/png","base64":"<PNG>"}],"filters":{"source_id":"design"},"top_k":5,"rerank":true}}
```

Repeat with a WAV memo and a Y4M clip. Expect native vector and heading or
caption BM25 evidence, text rerank scores,
escaped caption context and original references tied to selected passages.
A pure media query must use filtered vectors alone with degraded=false and
rerank_skipped_reason=non_text_query_without_text_surrogate. Companion text
or enable_query_captioning=true enables hybrid retrieval and text reranking.
Check explicit diagnostics for caption, embedding and rerank failures.
Mix several originals in one query and verify session-scoped live results
when a text surrogate is available.

Reject malformed, mismatched, oversized, overlong and cross-namespace inputs
before publication, job creation or model execution. Exercise legacy migration,
restart, replacement, stale work, deletion, shared originals, summary citations
and model and transaction failures through the [durable walkthrough](../feature-walkthroughs/postgres-memory.md).
Failed revisions must leave the previous hits intact. Verify the model-free
demo and replay remain usable.

### Cross-module interface and behavior

Follow the [module map](../architecture/overview.md) and [MCP contract](../architecture/local-models-and-mcp.md).
Core defines wire inputs, validated handles, media limits and typed passage
evidence. MCP wires the same media adapter and scheduled runtime into direct
and consolidation flows. The adapter owns bounded decoding, verification and
namespace-scoped publication. Storage-only adapters can publish validated
originals without model operations. New saves check each original against
the model budget. Transient queries check all originals together. Both paths
apply these checks to inline bytes and local URIs. A checked document batch
retains its originals until publication or drop. Captioning and embedding
share immutable query buffers until the last owner releases them.

When a worker reopens a stored handle, the resolver verifies the original
and reapplies the PNG metadata ceiling. It parses WAV and Y4M under the
storage limits and converts them to PCM and RGB. The runtime enforces the
narrower audio, video and aggregate input limits on the resulting buffers.
See the [attachment contract](../architecture/local-models-and-mcp.md#attachment-input-contract).

[RAG](../architecture/memory-and-rag.md) preserves text chunking, adds one
separate parent and child per original and calls the runtime for unprefixed
native embeddings and Markdown descriptions. All children share one document
preparation budget. Attachment saves use bounded blocking work to check
the text layout, each encoder input and minimum media cost before
publication. The recording backend checks bounded validity intervals
using its own clock and precision. The worker charges actual caption sizes.
Media headings and captions feed BM25. Captions also
support reranking. Query media supplies the dense input even with companion text.
Only a usable surrogate enables lexical search and text reranking. A failed
optional caption can fall back to native retrieval with an explicit reason.

PostgreSQL upgrades existing passages as text, deduplicates asset metadata
by namespace and digest, and commits links with the guarded document revision
and job status. Replacement and deletion retire links. Retain immutable blobs
and their catalog records because other documents, live notes, receipts and
external URI holders may share them. Unlinked bytes cannot produce search
hits. Summary citations retain their captured entry and attachment identities.
Document storage quotas and offline cleanup responsibilities.

### Rejected alternatives and reasons

Caption-only embeddings lose native cross-modal recall. Appending captions to
the last text child changes its offsets and parent context. Publishing query
media wastes storage and exposes transient inputs. Eager file deletion cannot
account for live and external references. Retention trades disk space for
stable handles and requires operator-managed cleanup.
