# Local Logseq retrieval baseline

Run from the repository root on Unix as an ordinary user. Use Python 3.12,
PostgreSQL server tools on PATH and the existing offline environment with
[these packages](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/requirements.txt).
Set `PYO3_PYTHON` to the absolute interpreter path and `MODELS` to the
trusted local directory containing `embed/` and `rerank/`. The runner checks
the [pinned files](../../crates/tachikoma-mcp/examples/shakespeare/evaluation/models.sha256)
and uses read-only model inputs. It does not provision models or access a running service.

## Synthetic smoke test

```sh
D=crates/tachikoma-mcp/examples/logseq
C=.cache/$(date +%F)
export PYO3_PYTHON
cargo build --release --locked --example logseq --features models
"$PYO3_PYTHON" -B -m unittest discover -s "$D"
"$PYO3_PYTHON" -B "$D/evaluate.py" freeze --synthetic --name demo
"$PYO3_PYTHON" -B "$D/evaluate.py" run --models "$MODELS" \
  --snapshot "$C/logseq-demo" --split all --name smoke
```

Expect eight synthetic cases, including an explicit replacement and a query
with no evidence. The [behavior tests](../../crates/tachikoma-mcp/examples/logseq/test_evaluation.py)
need neither weights nor PostgreSQL. The fixture tests plumbing with a tiny pool.
Keep its metrics separate from local-graph results.

## Private inventory and repeat runs

Use only an authorized local graph outside synced output directories. Supply
`LOGSEQ_MARKER_SUFFIX` privately as the last two components of the marker
filename separated by `++` and ending in `.transit`. The reader requires
one regular matching marker under `~/.logseq/graphs`. It decodes the name
without opening the marker. It reads only visible single-link regular Markdown
files directly inside pages and journals. It never follows symlinks or opens
references, URLs, attachments or nested directories. The parser handles
indented bullets, continuation lines and fenced code, with no markup execution.
Journal dates come from ISO filenames with underscores or hyphens.
The inventory includes skipped blocks. Indexing excludes blank blocks, bodies
over 300 characters, NULs and reserved-token prefixes.

```sh
"$PYO3_PYTHON" -B "$D/evaluate.py" freeze --limit 12 --name frozen
SNAP="$C/logseq-frozen"
"$PYO3_PYTHON" -B "$D/evaluate.py" run --models "$MODELS" \
  --snapshot "$SNAP" --name baseline --split dev
"$PYO3_PYTHON" -B "$D/evaluate.py" replay --snapshot "$SNAP" \
  --results "$C/logseq-baseline" --split dev --name check
cmp "$C/logseq-baseline/summary.json" "$C/logseq-check/summary.json"
```

Each name must be new. The CLI creates a private directory under the current
checkout's ignored date cache and prints only aggregates and the artifact
location. Logs, documents, questions, labels, vectors and individual results
must stay local. Never upload them, use CI for real data or paste diagnostics.
A short temporary symlink under the home directory allows the isolated
database socket to fit Unix path limits. Data stays in the run directory.
On failure inspect diagnostics privately, correct the cause and use a fresh
name. Do not edit an existing snapshot or patch partial runs.

For same-machine review, point `--snapshot` at the absolute frozen directory
in the originating checkout or copy the manifest and all four JSONL files into
another private ignored directory (mode 0700). Keep `snapshot.sha256`,
`intents.jsonl`, `results.jsonl`, `setup.json` and `summary.json` together for
replay with the original split. Rebuild the worker for each revision. Compare
the same snapshot and machine, with no regeneration or tuning on holdout.
Use `--split dev` (default) during development. Reserve `holdout` for a fixed
configuration. `all` also reports each partition separately.

## Snapshot versions and integrity

New freezes use v2. To reproduce an older aggregate, set `V1` and
`RESULTS` to the private v1 snapshot and run directories. Only an explicit
legacy replay accepts v1. It warns because old rows have no intent or
ordinal, so even a successful replay cannot establish that their order is
correct. Legacy mode requires a v1 manifest and exactly the original result
fields. It rejects v2 rows. Rebuild the worker and rerun any preliminary
v2 results without selection digests. Never backfill IDs or change versions
in place.

```sh
"$PYO3_PYTHON" -B "$D/evaluate.py" replay --legacy-v1 --split all \
  --snapshot "$V1" --results "$RESULTS" --name legacy
"$PYO3_PYTHON" -B "$D/evaluate.py" revise --from-v1 "$V1" --name revised
"$PYO3_PYTHON" -B "$D/evaluate.py" run --models "$MODELS" \
  --snapshot "$C/logseq-revised" --split dev --name revised-dev
```

Use the original selection in place of `all` for a single-split legacy run.
`revise` verifies v1 and writes an independent v2 directory using the same
corpus. It removes unsupported automatic decision pairs without refilling
slots or changing surviving evidence or splits. It narrows the wording
of ordered same-day ties. It never reopens the graph. A fresh freeze
performs a new selection and may differ.

Each v2 row includes the exact private intent, its position and a digest
binding the manifest to the requested split. Replay checks the entire
ordered sequence before scoring, including when two splits happen to
select the same intents. It rejects missing, extra, mismatched, duplicated
and reordered rows.
Candidate IDs must be unique within each list. The union must match the
recorded count, include at least the size of the dense pool (up to 50
in-scope blocks), and have at most 100 entries. Reranking covers up to 50
from the union and the result has the first five available hits. Missing
entries fail validation. These checks detect accidental mix-ups and cannot
authenticate deliberate rewrites.

## What the labels establish

The real set uses automatic Chinese templates, not human judgments. It favors
mixed-language prose containing Latin identifiers. The selector uses the
identifier as topic, excludes title matches on witnesses, avoids copying answer
clauses and reserves disjoint witness documents and topics. It rejects
near-duplicates at character four-gram Jaccard similarity of 0.65 or higher.
Within each scenario the second of every three accepted cases is held out.
The searchable corpus is shared. Source separation applies to annotated evidence.

* Exact lookup uses a unique topic. Semantic questions paraphrase a relation
  cue while retaining the topic. They do not test fully lexical-free recall.
* Two-occurrence topics test distinct blocks in one document or across
  documents. Each labeled block represents one required piece of evidence.
  Decision questions use the last decision cue and the previous distinct
  day's last mention. With no earlier mention they use the last later
  mention. Dates come from all matching journal blocks, including short
  and unindexed mentions. An unknown journal date or an unsuitable endpoint
  disqualifies the pair. Where a day has multiple mentions the query
  explicitly asks for the last relevant decision and the other day's last
  mention in top-to-bottom order. This requires one file per endpoint day
  with strictly increasing line numbers. Otherwise the case is excluded.
  Co-occurrence can misidentify the subject or relation.
* Latest mention tests the most recent dated occurrence. Earlier mentions
  can remain true. Only explicit replacements count as updates with expired
  evidence. The automatic selector does not infer invalidation.
* Metadata lookup requires an out-of-scope distractor and a unique in-scope
  occurrence. Negative queries ask for an explicit mention absent throughout
  the requested scope, including titles. This is a bounded absence claim.

## Reading summary.json

`n` counts cases and `positive` counts answerable ones. Missing metrics are
inapplicable. All ranking measures are macro averages over positives.
A match requires the exact passage ID. Adjacent blocks and expanded parent
context receive no credit. Equivalent unlabelled evidence can be missed.

* `union_recall` uses the union of lexical and vector trace IDs before fusion
  cutoff. `candidate_recall` uses the up-to-50 passages passed to Jina.
* At five, `hit` is any match, `recall` is the required fraction recovered,
  `complete` requires all facts, `mrr` uses the first match and `ndcg` uses
  binary gains with log2(rank + 1) discount and an ideal list capped at five.
* `latest` measures a current or latest hit. `expired` and `earlier` flag any
  old result at five for explicit updates and latest mentions respectively.
  Both can coexist with a hit. `filter_leak` checks any wrong-scope candidate
  on filtered queries. `false_positive` is any result on negatives. A top-k
  ranker has no explicit abstention threshold here.
* `p50_ms` and `p95_ms` use nearest ranks of serial memory calls after one
  warm-up. They include context assembly and exclude setup, indexing, RPC,
  serialization and scoring. Small groups have noisy tails. `embed` and
  `rerank` sum measured query API calls, not internal batches. Document
  and warm-up calls are recorded separately in `setup.json`.
