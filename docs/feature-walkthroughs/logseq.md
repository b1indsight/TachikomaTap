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
recorded count and contain at least as many entries as the dense search
returns (the smaller of the route depth and the number of in-scope blocks).
The original run, `control` and `heading` use 50 per route and allow up to
100 distinct candidates. For `depth100` and `depth200` the union limits are
200 and 400 respectively. All runs rerank the first 50 available candidates
and return the first five available hits. Missing entries fail validation.
These checks detect accidental mix-ups and cannot authenticate deliberate
rewrites.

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

## Compare hybrid retrieval on a frozen snapshot

Build the example as above. Set `SNAP` to the authorized final v2 directory
and `MODELS` to the verified local weights. Do not freeze new inputs between
runs. Each command needs a fresh output name. Use one idle machine and run
the following trials serially.

```sh
for trial in control depth100 depth200 heading; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" run --snapshot "$SNAP" --models "$MODELS" \
    --split dev --trial "$trial" --name "compare-$trial-dev" || exit 1
done
for trial in depth100 depth200 heading; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" replay --snapshot "$SNAP" --split dev \
    --trial "$trial" --results "$C/logseq-compare-$trial-dev" \
    --control "$C/logseq-compare-control-dev" --name "paired-$trial-dev" || exit 1
done
```

The [trial definitions](../architecture/logseq-evaluation.md#offline-hybrid-comparisons)
keep the final listwise budget at 50. Expect one query embedding and one
reranker call per question. Check `setup.json` for indexing and warm-up calls.
In each group, `pool` totals the deduplicated unions and `ranked` totals the
passages sent to the reranker. `input_bytes` sums raw query and candidate
UTF-8 bytes at that API, excluding formatting and tokenization. The three
`missed_*` totals count individual required passages first lost at union,
fusion cutoff and final top five. Paired `wins` and `losses` count answerable
questions with higher and lower recall at five. Ties include changes to
order alone. Use the rank metrics to check those changes.

Freeze the selected candidate, build and decision criteria before running
`--split holdout`. Measure only control and that candidate once with new
names. Replay the pair with the same split and trial. Never select another
candidate from these results. A failed binding, model or replay check
invalidates the comparison. Keep diagnostics private.

The [synthetic retrieval test](../../crates/tachikoma-mcp/examples/shakespeare/passage_tests.rs)
uses deterministic models and a disposable database. Run
`cargo test --locked --example shakespeare hybrid_trials` to check both
route depths against more than 200 matches and confirm that each trial
reranks exactly 50 passages. It also checks a rank-51 rescue, identical
children with different headings, and the effect of an explicit metadata
restriction with a second namespace present.

### Original baseline on the final v2 snapshot

The original run covered all 67 questions (44 development, 23 holdout).
Across the 58 answerable questions, the two routes together recovered
79.31% of required evidence on average. After fusion, 74.14% reached
the reranker.

| Hit@5 | Recall@5 | Complete@5 | MRR@5 | nDCG@5 |
| ---: | ---: | ---: | ---: | ---: |
| .7241 | .6897 | .6552 | .6026 | .6102 |

All nine questions without supporting evidence returned results. Each query
used one embedding and one reranker call. Warm p50/p95 were 515/817 ms.
The comparisons below use separate control runs for each split.

### Development comparison on the final v2 snapshot

The private inventory yielded 527 indexed documents and 5,674 child passages.
The development split had 44 questions, 38 answerable with 49 required
passages. An independent pre-change run and the instrumented control had
identical unions, reranked sets and ordered top five for every question.
The following values are macro averages over the 38 positives. Wins and
losses compare each trial to control on the same questions.

| Trial | Union recall | Fused recall | Hit@5 | Recall@5 | Complete@5 | MRR@5 | nDCG@5 | Wins / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | .8553 | .8158 | .7895 | .7632 | .7368 | .6864 | .6928 | — |
| Depth 100 | .9079 | .8421 | .8421 | .8158 | .7895 | .7390 | .7479 | 3 / 0 |
| Depth 200 | .9079 | .8553 | .8421 | .8158 | .7895 | .7566 | .7604 | 3 / 1 |
| Heading | .8553 | .8158 | .8158 | .7895 | .7632 | .6864 | .7073 | 1 / 0 |

Each run used 527 document calls, one warm-up, then 44 query embeddings and
44 listwise calls on 2,200 passages. Misses count evidence lost at union,
fusion and top five respectively. Timings are single-run measurements.
Development runs overlapped some builds and tests. The independent original
run measured 475/817 ms. Small timing differences cannot establish a speedup.

| Trial | Misses | Union total | Rerank bytes | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Control | 8 / 3 / 2 | 4,134 | 264,803 | 536 / 854 |
| Depth 100 | 5 / 4 / 1 | 8,254 | 257,653 | 492 / 722 |
| Depth 200 | 5 / 3 / 2 | 15,998 | 254,429 | 476 / 720 |
| Heading | 8 / 3 / 1 | 4,134 | 430,702 | 873 / 1,251 |

Both deeper pools raised recall on cross-page (2 cases, .75 to 1),
cross-block (8, .625 to .6875) and metadata (8, .75 to .875) questions.
The 200 trial also lost evidence on one cross-block query. Recall stayed
at 1 for semantic (8), .75 for exact (8), .5 for decision (1) and 2/3 for
latest mention (3). Heading alone recovered one more latest mention.
Earlier mentions appeared on all three latest queries except at depth 200
(2/3). No explicit updates were available. All 18 filtered queries respected
scope in every trial. All six negatives returned results in every trial.
The ranker still fills its top five even when there is no supporting passage.

Depth 100 was frozen for acceptance. It matched depth 200 on recall and
completeness with fewer candidates and no paired losses. Heading increased
input size and latency for a smaller gain. Acceptance requires improved
holdout recall, preserved completeness, no leaks or extra model calls and
no material regressions in group quality, conflicts, negatives, latency or
the Shakespeare check.

### Frozen holdout comparison

**Keep the original 50 per route.** The single paired acceptance run had 23
questions, 20 answerable with 26 required passages. Depth 100 improved the
union but lost more evidence at the fixed fusion cutoff. It failed the
recall criterion. No other trial was evaluated on holdout.

| Trial | Union recall | Fused recall | Hit@5 | Recall@5 | Complete@5 | MRR@5 | nDCG@5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Control | .675 | .600 | .60 | .550 | .50 | .4433 | .4534 |
| Depth 100 | .925 | .575 | .55 | .525 | .50 | .4667 | .4723 |

One cross-page question improved from half to full recall. One metadata
question lost its only hit, lowering that group's recall from 3/4 to 2/4.
The other 18 positives tied. Both runs recovered both latest mentions,
also returning earlier evidence once. There were no explicit updates.
All ten filtered cases respected scope and all three negatives returned
results. The benchmark has no abstention step and cannot measure expired
evidence here. The small groups and automatic labels limit generalization.

| Trial | Misses | Union total | Rerank bytes | p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| Control | 8 / 3 / 1 | 2,208 | 135,290 | 478 / 695 |
| Depth 100 | 2 / 9 / 1 | 4,393 | 131,110 | 477 / 681 |

Each holdout run made 527 document calls and one warm-up before the 23
query embeddings and 23 reranker calls on 1,150 passages. These measurements
use the offline text adapter and disposable PostgreSQL without native search
extensions. They do not establish latency or ranking for the resident model
scheduler, approximate indexes or live session memory.

### Default-route regression

The [Shakespeare replay](shakespeare/evidence.md) reproduced the archived
evidence report. A fresh run on 31,014 speeches and 160 questions matched
all eight overall quality measures at 1, 3 and 5 for each of the five
routes. Individual top-five lists differed from the historical archive on
zero BM25, zero vector, two hybrid, three reranked and three decomposed
cases. The archive is a historical reference, so these observations do
not isolate the cause of the list differences. This check exercises the
unchanged default policy.
