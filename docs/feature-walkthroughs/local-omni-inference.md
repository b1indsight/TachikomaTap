# Offline multimodal inference

For [daemon consolidation](multi-agent-memory-flows.md#flow-3-automatic-blackboard-summarization-into-long-term-memory), share one
[`Arc<dyn ModelRuntime>`](../architecture/local-models-and-mcp.md#1-core-cross-module-contracts-tachikoma-core).
The [acceptance demo](../feature-record/local-omni-inference-priority-scheduling.md#acceptance-demo)
runs without storage or an MCP session.

## Prepare the host

Use a 64-bit CPU host with Python 3.12 and sufficient RAM. Install the
[full dependencies](../../crates/tachikoma-models/requirements.txt) into an
isolated environment before running offline. From the workspace root:

```sh
uv venv --python 3.12 target/omni-env
export PYO3_PYTHON="$PWD/target/omni-env/bin/python"
uv pip install --python "$PYO3_PYTHON" -r crates/tachikoma-models/requirements.txt
export PYTHONPATH="$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
libdir=$("$PYO3_PYTHON" -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
export DYLD_FALLBACK_LIBRARY_PATH="$libdir:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
export LD_LIBRARY_PATH="$libdir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
```

Supply trusted local directories. The [evaluation manifest](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/models.sha256)
identifies the supported embedding and Jina revisions. Verify those files
before startup. The embedding weights must contain both media towers.
Use an audio-capable Gemma 4 instruct package such as E2B-it or E4B-it
in standard Transformers layout, with tokenizer, processor, chat template,
config and unquantized safetensors (`model.safetensors` or shards listed in
`model.safetensors.index.json`). Leave `transformers_weights`, `configuration_files`,
adapter configs and distributed checkpoint files out of these directories.
MLX quantized and GGUF files require separate conversion.

```sh
export TACHIKOMA_EMBED=/models/embed
export TACHIKOMA_RERANK=/models/rerank
export TACHIKOMA_INSTRUCT=/models/gemma-4-instruct
cargo test --locked -p tachikoma-models --features pyo3 --test offline -- --ignored --nocapture
```

## Follow the request

1. The [offline test](../../crates/tachikoma-models/tests/offline.rs) reads
   those paths into `FullConfig`. Applications pass paths directly. The example
   allows 22 GiB overall, reserves 4 GiB workspace, queues four requests and
   selects BF16, 280 image tokens, 256 completion tokens and 8,192 ranking
   tokens. Use FP32 where required and increase memory for the larger tensors.
2. Submit text, a red PNG, stereo PCM at 48 kHz and RGB frames at 2.5 fps.
   Check the 768-component mixed vector, then describe the image. Verify the
   reranker rejects a candidate containing a turn delimiter and returns two
   scores for the caption and an unrelated passage.
3. Summarize 32 entries, including the one with attached media. Expect a title,
   nonempty Markdown and tags within the 256-token completion. Rust attaches
   all 32 source UUIDs in snapshot order. Wording depends on the checkpoint.
4. Check overload and cancellation without large weights using
   `cargo test --locked -p tachikoma-models --features pyo3 --lib`.
   The [scheduler test](../../crates/tachikoma-models/src/scheduler.rs)
   holds one active call, fills the queue, releases a cancelled slot and
   checks dispatch order and recovery after a panic. The
   [paused batch test](../../crates/tachikoma-models/src/full/python.rs)
   stops four callers after their second document finishes. With three queue
   slots and one worker, a fifth batch must return `Busy` until a caller
   consumes its results or cancels. The public API test queues a document
   before a query and rerank while the worker is busy. The query and rerank
   run first for both document sources. The startup test cancels a load,
   retries while loading and during teardown, then verifies recovery.
5. For small single-file and sharded checkpoints, processor arguments,
   generation limits, cross-document image limits, 16-bit grayscale, EXIF
   and XMP rotation, transparency keys, fractional video timestamps in both
   processors, Jina hook rejection, score order and a
   token limit checked before the forward pass, run
   `PYTHONPATH=crates/tachikoma-models/src "$PYO3_PYTHON" -m unittest discover -s crates/tachikoma-models/tests`.

## Handle failures

- Leave room for all outstanding requests, including replies waiting for a
  receiver. Startup fails on missing or mismatched tensors, incompatible
  packages or insufficient budget. A full queue or exhausted reservations
  return `Busy` immediately. The text and full loaders also return `Busy`
  while a previous model set loads, runs or shuts down. Share the runtime
  and back off before retrying cancelled startup.
- Keep requests within 32 KiB of text, 16 MiB of media and 64 parts. Byte
  budgets count allocated buffer capacity. Logical counts use actual lengths.
  Outer vectors and nested collection allocations share a separate 512 KiB
  limit. Each call permits 16 million image pixels and 1 MiB of PNG metadata,
  counting ancillary chunks and decompressed bytes across all images in
  the batch. Submitting a new batch starts a fresh allowance.
  Supply at most eight normalized PCM clips of 10 ms
  to 30 s each (60 s aggregate, 16–48 kHz, mono or stereo). Supply at most
  256 RGB frames per clip and 32 sampled frames per request. Split longer
  inputs before submission. Expanded prompts must also fit the context window.
- Correct malformed image bytes, MIME mismatches and reserved chat tokens
  before resubmission. These return `ModelError::Invalid`. Inspect the
  configured chat template and backend on `ModelError::Inference`.
- Reject malformed output before committing any data. For document batches
  only a complete ordered result is returned. Keep the original job payload
  available for a bounded retry.
