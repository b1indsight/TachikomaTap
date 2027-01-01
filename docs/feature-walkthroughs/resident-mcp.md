# Run the resident MCP service

Use one `tachikoma-tap` per shared blackboard. All local agents connect to
the same Streamable HTTP URL. The server has no authentication or TLS.
Any process that can reach the listener can select any namespace. Namespace
filters isolate data by request, and job status uses only a job UUID.
Use a trusted single-user host. Do not publish the port through a LAN
proxy, tunnel or container port mapping.

## Prepare the host

Use a 64-bit macOS or Linux host, stable Rust, Python 3.12 and sufficient
CPU memory for all three models plus PostgreSQL. Follow
[offline model preparation](local-omni-inference.md#prepare-the-host) to
install the pinned packages, configure the shared Python library and
export `PYO3_PYTHON`, `PYTHONPATH`, `HF_HUB_OFFLINE=1` and these absolute
paths in the build and service environment.

| Required variable | Local package |
| --- | --- |
| `TACHIKOMA_EMBED` | EmbeddingGemma 2 with text, vision and audio weights |
| `TACHIKOMA_RERANK` | Jina reranker v3.5 with projector and reviewed local model code |
| `TACHIKOMA_INSTRUCT` | Audio-capable Gemma 4 instruct with processor, chat template and unquantized safetensors |

Use trusted packages and check their licenses. For the pinned embedding
and Jina directories under `models/`, run the following from the workspace
root with the parent of `models/` in `MODEL_ROOT`. Verify the separate
instruct package against its own trusted manifest.

```sh
manifest="$PWD/crates/tachikoma-mcp/examples/shakespeare/evaluation/models.sha256"
(cd "$MODEL_ROOT" && shasum -a 256 -c "$manifest")
export TACHIKOMA_MODEL_ID=embeddinggemma2-f9972ac2-omni-768
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
cargo build --locked -p tachikoma-mcp --features models --bin tachikoma-tap
```

`TACHIKOMA_MODEL_ID` is required. It names the embedding revision, framing
and dimensionality recorded by PostgreSQL. The operator supplies the ID.
Use a fresh database and re-index when the embedding identity changes.
Do not reuse an ID to bypass the checkpoint check.

## Initialize storage

Use a dedicated database with schema creation rights, private Unix socket
and the [native extensions](postgres-memory.md#connect-an-embedding-runtime)
installed in the matching PostgreSQL distribution. The connector uses
NoTls. Run as a regular OS user. This single-user example uses a new,
private PostgreSQL 17 data directory and disables TCP. Keep the absolute
socket path short enough for the OS. Reserve the directory for this
service. Only its owner should have access.

```sh
umask 077
state="$HOME/.local/share/tap"
mkdir -p "$state"
export TACHIKOMA_ASSETS="$state/assets"
mkdir -m 700 "$TACHIKOMA_ASSETS"
initdb -D "$state/pg" -U postgres -E UTF8 --no-locale --auth-local=trust --auth-host=reject
pg_ctl -D "$state/pg" -w -l "$state/postgres.log" \
  -o "-c listen_addresses='' -k . -p 5432 -c shared_preload_libraries=pg_textsearch" start
export TACHIKOMA_DATABASE="host='$state/pg' port=5432 user=postgres dbname=postgres"
psql -X -v ON_ERROR_STOP=1 -h "$state/pg" -p 5432 -U postgres -d postgres \
  -c 'CREATE EXTENSION vector; CREATE EXTENSION pg_textsearch'
```

For subsequent starts reuse the directory, start PostgreSQL if necessary
and restore both required variables. Skip initialization and extension
creation. Keep a credential-bearing connection string in a protected service
environment. Avoid command arguments, shell tracing and environment dumps.

For an existing deployment stop old writers, back up the database and
asset tree together, then start against the same paths. The store checks
extensions, index definitions and checkpoint identity and applies its
[transactional migrations](../architecture/memory-and-rag.md#implemented-text-storage)
through schema version 7 in `shakespeare_demo`. Follow the
[upgrade procedure](postgres-memory.md#upgrade-and-verify) for older demo
data. Failed migrations roll back. Restore the coordinated backup for a
downgrade.

## Start and connect

From the workspace root, with the six required variables and Python
environment above, run the built binary in the foreground.

```sh
"${CARGO_TARGET_DIR:-target}/debug/tachikoma-tap"
```

After validating configuration, the binary reserves the address. An occupied
port causes exit 98 before the asset check, model load or database migration.
Startup failure or cancellation releases the socket. The process starts
listening on that same socket and prints `Listening on http://127.0.0.1:8787/mcp`
only after the assets, shared models and indexed store are ready.

On Linux, cooperating instances in one network namespace reserve each
explicit IP and port with an abstract Unix datagram socket before the first
TCP bind. This prevents duplicate model loads even during a fast restart
with connections in `TIME_WAIT`. A competing launch exits with code 98
even if it uses another MCP path. The guard closes after `listen` succeeds
or when startup ends early. It creates no lock file. Different IPs, different
ports and embedded port-zero listeners are independent. Unrelated programs
can still compete for the TCP address.

Configure every MCP client for Streamable HTTP at the printed URL. Native
clients may omit `Origin`. Under the [MCP transport policy](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports#security-warning),
rmcp checks any supplied origin against the listener's HTTP scheme, literal
IP and port. Use `http://127.0.0.1:8787` for the default or `http://[::1]:8787`
for an IPv6 listener on that port. Omit the route, even for a custom path.
A mismatched origin returns HTTP 403. The SDK's Host restrictions also apply.

The process probes the opened asset directory on a blocking worker under
the same exclusive lock as media publication. An active writer can delay
startup. Failure to create, write, sync or remove the probe stops startup.
The binary uses the environment only. Missing optional settings use these
defaults. Empty or malformed values fail startup.

| Variable with `TACHIKOMA_` prefix omitted | Default | Meaning |
| --- | --- | --- |
| `LISTEN` | `127.0.0.1:8787` | Literal 127.0.0.1 or [::1] with a nonzero port |
| `PATH` | `/mcp` | Absolute route with nonempty ASCII letters, digits, hyphen or underscore in each segment |
| `PRECISION` | `bf16` | CPU BF16 or `fp32` with a larger budget |
| `MEMORY_BYTES`, `WORKSPACE_BYTES` | 23622320128, 4294967296 | 22 GiB model budget including queue payloads and 4 GiB workspace reservation, at least 1 GiB workspace |
| `QUEUE_CAPACITY` | 4 | 1–128 queued inference requests |
| `IMAGE_TOKENS` | 280 | 70, 140, 280, 560 or 1120 |
| `MAX_NEW_TOKENS`, `RERANK_TOKENS` | 256, 8192 | Generation 1–1024 and ranking 1–8192 |
| `SUMMARY_COUNT`, `SUMMARY_TOKENS` | 32, 4096 | Session thresholds in notes and estimated tokens |
| `IDLE_SECONDS`, `PRE_EXPIRY_SECONDS` | 300, 60 | Idle session or a tagged note nearing expiry |
| `MAX_BATCHES` | 2 | Positive outstanding consolidation batch limit |
| `PARENT`, `CHILD`, `OVERLAP` | 4096, 768, 64 | Unicode character budgets, strictly decreasing. Overlap can be zero |

Zero disables each of the four automatic triggers independently. Manual
flush remains available. The inference budget controls admission. Allow
extra memory for PostgreSQL, live notes, media and process overhead.
The [blackboard and storage limits](../architecture/memory-and-rag.md)
are separate. LocalMedia defaults to 8192 files and 1 GiB.

## Verify the endpoint

Use a fresh session and the [three tool calls](../feature-record/resident-mcp-daemon-and-acceptance.md#acceptance-demo)
from separate clients. Keep the same namespace and session throughout.

1. Have the writer call `blackboard_put`. Save the returned `entry_id`.
   The reader's first `blackboard_sync` should return that ID and `next_cursor=1`.
2. Have the planner repeat the put with version zero. Expect
   `CONFLICT_VERSION_MISMATCH`. Sync again with `since_cursor=1` and check
   that the page is empty and the cursor is still 1.
3. Have the planner call `blackboard_flush`. Poll `memory_job_status` with
   the returned `job_id` until `succeeded`. Check that
   `sources.entries[0].entry_id` matches the writer's ID. If the job fails,
   follow [recovery steps](#stop-and-recover) before retrying.
4. Run the [dual-tier query](../feature-record/dual-tier-integration.md#acceptance-demo)
   from the reader. Expect a `short_term` block and a `long_term` block
   whose `metadata.sources` matches the job's `sources`. Repeat the query
   in an unused namespace and expect an empty `blocks` array.

Run `cargo test --locked -p tachikoma-mcp --lib endpoint_tests` without a
database or model packages to check reservation, refusal of connections
before readiness and immediate reuse after release. On Linux the
[endpoint tests](../../crates/tachikoma-mcp/src/endpoint_tests.rs) also hold
the first socket in the reusable, pre-listen state during a second launch.

For end-to-end acceptance, run these commands from the workspace root.
Database tests start disposable clusters. Stop any resident service first
to free model memory. The first command uses deterministic model doubles,
including [retry and shutdown cases](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests.rs).
The second also needs native indexes and auto_explain. The last launches the
[actual executable](../../crates/tachikoma-mcp/tests/resident.rs) with
the local packages and a fresh private asset directory. Allow several minutes.
The suite checks MCP initialization with matching, missing and rejected
origins on an ephemeral port and a custom route. The binary test with empty
model packages checks that a port conflict takes precedence and that a
subsequent model failure releases the address. The offline process test
occupies the first port and expects the binary to exit with code 98
for a listener address in use. Only this failure permits the test to select
another port, up to three times. After readiness, restart must succeed on
the same address on the first attempt. The binary never changes ports itself.

```sh
cargo test --locked --example shakespeare
cargo test --locked --example shakespeare -- --ignored --test-threads=2
cargo test --locked -p tachikoma-mcp --features models --test resident -- --include-ignored --nocapture
```

The [admission tests](../../crates/tachikoma-mcp/examples/shakespeare/multimodal_tests/admission.rs)
also send 5 and 1800 identical PNGs with a 1024-byte title. Once a writer
slot is available, both requests return `MEDIA_PAYLOAD_TOO_LARGE` with
`limit=attachments` and `max=4` even if the database clock is unavailable.
No file, job or model call results. A full queue still returns
`JOB_QUEUE_SATURATED` first.

The process test lowers the automatic threshold to two, checks the captured
sources, saves a PNG with metadata and retrieves the original by URI after
restart. A pure image query skips text reranking. Replacing the document
removes its media hits and deleting it empties the filtered result.
For audio and video see the separate [multimodal exercise](postgres-memory.md#save-and-query-original-media).

### Local validation scope

The endpoint tests ran on macOS and in an isolated ARM64 Linux 6.18 guest.
An additional Linux check created `TIME_WAIT` on both loopback families,
held the reusable socket before listening and confirmed that a second
process received `AddrInUse`. Dropping the first reservation allowed an
immediate rebind. The Linux guest ran only the endpoint checks.

The macOS CPU run used PostgreSQL 17.7 with both extensions, Python 3.12,
the manifest-checked embedding and Jina packages and an installed BF16
Gemma 4 instruct package. The process test passed with manual and automatic
summaries, hybrid text search, PNG upload and URI reuse. It waited for
`100 Continue` on an MCP initialize request, sent SIGTERM and verified that
new connections stopped. It then sent the pending body and received the
matching successful MCP response before exit. Restart on the same address
showed an empty board and a completed flush receipt. SIGINT stopped the
second process. A separate launch used the default URL. Invalid queue
capacity, invalid database settings and an occupied port each failed before
readiness. With the asset lock held by another process, startup reserved
the address without accepting connections. SIGTERM released it without a
readiness line.

The [lifecycle fixture](../../crates/tachikoma-mcp/examples/shakespeare/consolidation_tests/lifecycle.rs)
used controlled inference to hold a running job during PostgreSQL session
loss and verified failure on reopen. Retry exhaustion also used a model
double. The real process run did not measure latency or exercise audio,
video, FP32 or multiple hosts. The [historical rankings](shakespeare/evidence.md)
were replayed without new inference or timing measurements.

## Stop and recover

Send SIGINT or SIGTERM directly to the binary. The listener closes and
[shutdown](../architecture/local-models-and-mcp.md) allows five seconds to
drain and two more to cancel, settle receipts and release the database.
Tokio shutdown waits up to one additional second for blocking tasks.
An unconfirmed drain or lost PostgreSQL session exits nonzero. Restart
after restoring database access. The next open fails unfinished jobs
whose owning backend has disappeared. Live notes and cursors reset.
Committed documents and originals survive. Poll old receipts before
resubmitting. To keep live decisions, flush and wait for success before
signalling. To stop the private cluster afterwards, run
`pg_ctl -D "$state/pg" -m fast -w stop`.

| Symptom | Action |
| --- | --- |
| No readiness line | Check the named variable, the writable asset root and port usage. The final directory must not be a symlink. |
| Local model startup failed | Check Python linkage, trusted package layout and budget. Run the [model-only test](local-omni-inference.md#prepare-the-host) for diagnostics. |
| PostgreSQL startup failed | Check the socket, role, preloaded pg_textsearch, both extensions, schema rights, checkpoint ID and old sessions. |
| `retry_pending` | Poll the same receipt through bounded backoff. On terminal failure fix inference or capacity and flush surviving notes again. |
| Missing media | Restore the matching asset tree. A database backup alone cannot restore original bytes. |
