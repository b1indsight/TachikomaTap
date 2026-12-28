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

Run the same end-to-end check with `cargo test --example shakespeare`.
See the [walkthrough](docs/feature-walkthroughs/multi-agent-memory-flows.md#shakespeare-text-demo)
for expected results and the [architecture](docs/architecture/overview.md#runnable-text-demo)
for the boundaries of this text-only implementation.
