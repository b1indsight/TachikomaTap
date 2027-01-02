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
  By default, `Memory::save` receives explicit spans. Every receipt must match all IDs
  and embedding counts. A counting wrapper delegates inference to
  `LocalModels`. The worker receives documents, query intents and an opaque
  digest of the snapshot manifest hash and requested split. No answer keys
  enter the worker.
  It calls `Memory::query_with_evidence` with hybrid retrieval, reranking and long-term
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

The optional `--min-rerank-score` binds the cutoff to the selection digest
and chunking configuration. The worker records the decision and trace.
Both scoring paths reconstruct the eligible top five from complete finite
scores, breaking ties by source and numeric position. Only the exact
prefix with the matching decision passes. A filtered pool may be empty
only when the frozen inventory has no searchable children in that scope.
Both replay paths then require one embedding, zero rerank calls and,
for trials, zero reranker input bytes. Original runs keep their
full-length checks and bindings. Chunking reports also include per-question
`retrieval` metrics using full child coverage of each required occurrence.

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

## Offline chunking comparisons

The v2 control trial accepts an optional `--chunking` policy. The four
policies share frozen source order, query intents, metadata filters, weights,
route limits, fusion and reranking. No policy enters the service API.

| Policy | Submitted content | Save spans |
| --- | --- | --- |
| `spans` | Frozen indexed bodies | Original explicit spans |
| `recursive-matched` | Identical bytes | Empty |
| `recursive` | Same bodies plus eligible long blocks, including long-only pages | Empty |
| `tree` | Identical bytes to `recursive` | One node per eligible Logseq bullet |

`corpus.py` checks the frozen span ends and line numbers against each
original occurrence. It records source, zero-based block index, one-based
line, ancestor indices and either a half-open UTF-8 byte range in submitted
content or an exclusion reason. The normalized frozen text already omits
bullet indentation. Both recursive arms preserve the page title and Markdown
headings in that text. The [RAG splitter](memory-and-rag.md) determines
heading paths instead of using explicit per-bullet ancestor prefixes. The
matched comparison includes this change to the indexed headings.

The [tree adapter](../../crates/tachikoma-mcp/examples/logseq/corpus.py)
uses the frozen ancestor indices. It sizes subtrees from the leaves up,
including newlines. In source order each root gets its own context parent.
If a subtree exceeds 4,096 Unicode characters, the root body stands alone
and the same rule applies to each child subtree. Skipped nodes contribute
no body. If their branch has no enclosing parent, their children start
independent branches.

Each node has its own searchable text. Its heading starts with the page
title and includes up to three nearest ancestor excerpts of 60 characters
each, omitting empty, NUL and reserved-token excerpts. The document keeps
its kind and journal date. Node metadata records the original line, all
ancestor lines, branch root line and page references. Lineage is preserved
even when different branches contain identical text.

Only the `tree` worker opts into outline spans. The RAG splitter applies
its usual character budgets inside each node. A long node can produce
multiple children or parents. Overlap never crosses a node boundary.
Within one parent, neighboring nodes rejoin with the original newline
and share the first node's context heading. Replay verifies node byte
ranges, headings, metadata and parent boundaries against the stored layout.

`main.rs` verifies the save receipts against embedded rows in the private
PostgreSQL instance. After ingestion it exports positions, revisions,
headings, parent IDs and orders, byte offsets, overlap in Unicode scalars,
joiners and suffixes. Each measured row includes the actual trace and
formatted context. Export, validation and scoring are outside query timing.
Only the offline scorer joins the answer key to those artifacts.

`evaluate.py` binds each new run to the manifest, split, trial, arm, splitter
defaults and pinned model manifest. Replay checks file digests and rederives
the submitted corpus and coordinates. `evidence.py` checks indexed slices,
reconstructs each parent range and verifies the selected citations and
unescaped bodies in the response. It checks both route rankings, the RRF
cutoff, ordered reranked hits, scope and model calls before scoring. A
mismatch invalidates the comparison. Old runs lack these extra fields and
remain replayable with their original commands.

The scorer intersects each source occurrence with child and parent ranges
in the same document. It unions selected intersections per question and
required occurrence, counting each byte once. Complete coverage requires
the whole original body, partial requires a nonempty proper subset, and
missing includes skipped bodies. Generated headings and inter-block
separators cannot supply evidence. A single child can satisfy multiple
labels. Multiple children or parents can jointly satisfy one. The context
metric counts only bytes in the actual returned parents. An explicit save
has one parent containing all indexed bodies, while a recursive save can
have several independently returned parents.
