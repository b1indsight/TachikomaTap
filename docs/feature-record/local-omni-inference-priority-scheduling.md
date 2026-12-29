# Local multimodal inference and priority scheduling

**Goal**

Provide the in-process model boundary for [dual-tier integration](dual-tier-integration.md)
and [amendment 001](multi-agent-rag-memory.md#001-load-full-modality-local-model-runtime-in-process-approved).
Leave media storage, job retries, blackboard snapshots, RAG routing and MCP wiring
to their respective owners.

## Plan

### Acceptance demo

With verified local EmbeddingGemma 2 and Jina packages, a local audio/vision
Gemma 4 instruct checkpoint and a sufficient memory budget, run in Tokio:

```rust
let models = FullModels::load(config).await?;
let picture = ModalityPart::Image { mime_type: "image/png".into(), bytes: png };
let vector = models.embed_query(ModalityInput {
    title: None, parts: vec![ModalityPart::Text("diagram".into()), picture.clone()],
}).await?;
let caption = models.describe_media(picture, None, CaptionPurpose::DirectSave).await?;
let scores = models.rerank("diagram".into(), vec![caption.caption_markdown]).await?;
let memory = models.summarize_blackboard(batch_with_attachments).await?;
```

Expect a finite unit vector of length 768, an indexed Markdown description,
one finite score in caller order and structured memory grounded in the supplied
entry IDs. Check text-only query and document framing, unprefixed mixed and
media inputs, 16 kHz mono audio, sampled video frames, ordered document results,
generation limits and rejected invalid model outputs. Reject excessive bytes,
pixels, duration, frames, unsupported media and context overflow before inference.

With one active job, queue a summary, a save and a query. The next dispatch
must run the query, then the save, then the summary. Check FIFO ties, bounded
admission, cancellation, worker failure and resource recovery without blocking
the async executor. Pause multiple document batches with replies outstanding.
Keep all retained inputs and results within the admission budget until each
receiver completes or cancels. An additional batch at capacity returns `Busy`.

### Cross-module interface and behavior

- Add an independent `tachikoma_core::models` async contract for ordered
  modality parts, resolved entry attachments, typed failures and validated
  results. Query embedding and text ranking are interactive, summaries are
  background work. Document callers identify direct saves or consolidation.
  Caption callers identify a query or a direct save. The runtime maps those
  operations to dispatch priorities.
- `tachikoma_models::FullModels::load(config)` preloads the three local
  safetensors packages via embedded Python. Share one resident budget and
  bounded blocking scheduler across handles. Reserve working memory and queue
  capacity, prioritize at job boundaries and expose overload to callers.
  Use BF16 or FP32, check model components and bound generation.
- Update the [model architecture](../architecture/local-models-and-mcp.md)
  and add a walkthrough for offline setup and behavior. Keep
  `LocalModels::load`, synchronous `TextModels`, the model-free demo, stored
  data and evaluation cache identity unchanged.

### Rejected alternatives and reasons

Extending the synchronous text path would require media dependencies for
text evaluation. Caption-only embeddings lose native cross-modal retrieval.
A shared FIFO semaphore lets queued consolidation delay live queries.
Strict priority can delay background jobs under sustained interactive load,
and already running kernels finish before the next dispatch.
