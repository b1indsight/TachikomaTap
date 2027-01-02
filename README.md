# TachikomaTap
Shared external memory for multi-agent systems. Sync knowledge, tap context on demand.

## Run the Shakespeare demo

Use a current stable Rust toolchain and PostgreSQL server tools (`initdb`,
`pg_ctl` and `postgres` on `PATH`) on macOS or Linux. Run as a regular
user so PostgreSQL can start. The first build downloads Rust dependencies.

```sh
cargo run --example shakespeare
```

Two MCP clients share a reading note and index three bundled Shakespeare
passages. Watch `sleep perchance` rank Hamlet above Macbeth, then see which
memories survive a daemon restart. The example prints the retrieved text,
exits nonzero on a failed check and removes its private PostgreSQL cluster.
No existing database, search extension or model download is needed.

For a multi-passage save, `memory_query` returns individual matches in
`blocks` and the complete parent text once per source in `formatted_context`.
The strongest match appears last. A passage can carry a `heading_path`
for both BM25 and embedding, defaulting to the saved title.

For long-term hybrid text with reranking, try
[`"min_rerank_score": 0.02`](docs/feature-walkthroughs/logseq.md#withhold-weak-evidence)
to filter weak matches while prioritizing recall on the pinned model.
When using this cutoff, check `evidence_status` before using context.
Leaving the cutoff unset preserves ordinary search and degraded fallbacks.

Run the same end-to-end check with `cargo test --example shakespeare`.
See the [walkthrough](docs/feature-walkthroughs/multi-agent-memory-flows.md#shakespeare-text-demo)
for expected results and the [architecture](docs/architecture/overview.md#runnable-text-demo)
for the boundaries of this text-only implementation.

## Run the resident service

Follow the [operator walkthrough](docs/feature-walkthroughs/resident-mcp.md)
to provision PostgreSQL with vector and pg_textsearch, a private asset
directory, Python 3.12 and three trusted local model packages. With those
environment variables set, start one foreground process for all clients.

```sh
cargo run --locked -p tachikoma-mcp --features models --bin tachikoma-tap
```

Connect trusted local Streamable HTTP clients to `http://127.0.0.1:8787/mcp`
after the readiness message. The endpoint has no authentication. SIGINT
and SIGTERM start a bounded drain. Restart with the same database and assets
to retain committed documents and media. Live notes disappear on restart.
The [offline process test](docs/feature-walkthroughs/resident-mcp.md#verify-the-endpoint)
exercises this lifecycle without touching your service database.

## Try durable media retrieval

Run two HTTP clients against a disposable PostgreSQL cluster with fixture
models. The [walkthrough](docs/feature-walkthroughs/postgres-memory.md#save-and-query-original-media)
also covers native indexes and installed offline models.

```sh
cargo test --locked --example shakespeare multimodal_tests
```

## Run blackboard consolidation

Follow the [two-client walkthrough](docs/feature-walkthroughs/multi-agent-memory-flows.md#flow-3-automatic-blackboard-summarization-into-long-term-memory)
for automatic summaries, scoped `blackboard_flush`, job polling and restart.
The PostgreSQL tests use deterministic inference without model downloads.

## Evaluate all 37 plays

Install `uv` and `curl` alongside the tools above. From the repository root,
run the full benchmark as a regular user.

```sh
./scripts/evaluate-shakespeare.sh
```

The first run sets up Python 3.12 and downloads the [Moby plays in
XML](https://www.ibiblio.org/xml/examples/shakespeare/), [EmbeddingGemma
2](https://huggingface.co/google/embeddinggemma-2) and [Jina Reranker
v3.5](https://huggingface.co/jinaai/jina-reranker-v3.5) (about 2.5 GiB of
weights). Jina lists its model under CC BY-NC 4.0. The script checks file
hashes before loading the local checkpoints, including Jina's Python model
code. Inference uses Apple MPS when available and CPU otherwise.

The run compares BM25, vector search, reciprocal rank fusion, listwise
reranking and client-side query decomposition on 160 questions over 31,014
speeches. Each speech is indexed with the play, act, scene and speaker.
The benchmark checks the returned scenes against the original text and
reports parent coverage separately from exact speech recall.
Allow time for the initial embedding pass, 640 baseline MCP calls
and two more calls per split question. The script keeps the corpus,
models, document embedding cache, `summary.json`, `splits.tsv` and per-question
`report.json` under `target/shakespeare`. Set `SHAKESPEARE_DATA` to a
dedicated absolute directory to preserve them across `cargo clean`.
See the [measured results](docs/feature-walkthroughs/shakespeare/README.md)
and the [evaluation walkthrough](docs/feature-walkthroughs/multi-agent-memory-flows.md#full-play-retrieval-evaluation).

## Logseq retrieval evaluation

Use the [offline walkthrough](docs/feature-walkthroughs/logseq.md) to measure
long-term block retrieval with synthetic fixtures or a private frozen snapshot.
