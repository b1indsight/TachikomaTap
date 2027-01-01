# Offline Logseq evaluation

The [example](../../crates/tachikoma-mcp/examples/logseq) is a client of the
existing [memory API](memory-and-rag.md). It has no service endpoint.

* `corpus.py` opens a local graph read-only, parses bullet indentation and
  journal dates, and prepares one save per nonempty indexed document. The
  source snapshot retains block text, line numbers, zero-based ancestor
  indices and page references. Span ends count UTF-8 bytes. The searchable
  heading contains the title and up to three nearest ancestors clipped to
  60 characters each. Source IDs follow sorted inventory order and passage
  ordinals start at one. Reuse IDs only with the same manifest.
* `cases.py` samples evidence from that inventory before inference, partitions
  cases by source, and checks scope, witness text and dates. `evaluate.py`
  separates inputs from judgments, verifies SHA-256 digests, isolates the
  working directory and launches the worker.
* `main.rs` reuses the disposable Unix-socket PostgreSQL cluster helper.
  `PgStore::connect` uses the demo store without native search extensions.
  `Memory::save` receives explicit spans. Every receipt must match all IDs
  and embedding counts. A counting wrapper delegates inference to
  `LocalModels`. The worker receives documents, query intents and an opaque
  digest of the snapshot manifest hash and requested split. No answer keys
  enter the worker.
  It calls `Memory::query` with hybrid retrieval, reranking and long-term
  scope. It rejects degraded responses and incomplete reranking, reverses
  best-last blocks and records IDs, pools, timing and model calls. For v2 the
  worker records the selection digest, exact input intent, zero-based
  ordinal within the run and union size outside the timed query.
* `score.py` joins the checked question order with the frozen key after
  measurement. Replay checks the manifest and intents and requires one result
  per question. Version 2 checks the complete sequence of selection
  digests, ordinals and intents before scoring. Each trace must have
  unique IDs, correct pool sizes and top hits drawn from the reranked set.
  Keep the original results private and immutable. Digests
  detect accidental input changes and do not authenticate an untrusted run.

See the [walkthrough](../feature-walkthroughs/logseq.md) for boundaries and metrics.

## Offline hybrid comparisons

The MCP crate enables RAG's `retrieval-eval` feature through a development
dependency. The example selects one policy on its own memory instance before
ingestion. No trial setting enters the MCP request schema. The control uses
the original 50 results per route. A deeper trial changes only the two
store limits on hybrid text queries. The heading trial appends up to 160
Unicode characters of the child's existing heading path after the body for
listwise scoring. No extra parent or sibling reads occur. The same revision
checks, fusion cutoff, filters, passage IDs and final context assembly apply.

For trials, the selection digest includes the trial name after the split.
Each row records the worker's actual policy and UTF-8 input byte count.
The scorer checks the trial, pool bounds and model calls. On paired replay
it also validates the control against its own selection digest and the same
ordered questions before computing wins and losses. Historical v2 digests
and score reports remain unchanged when the trial flag is omitted.
