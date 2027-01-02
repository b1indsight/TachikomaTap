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

## Withhold weak evidence

By default, `memory_query` returns ranked search results even for weak
matches. To require a minimum score, use long-term hybrid text retrieval
with models enabled and send a finite `min_rerank_score`. Omit the field
to disable the cutoff. Explicit JSON `null` fails argument validation.
You can copy a `trace` rerank score back as an inclusive cutoff without
rounding it. Other routes reject the option with `INVALID_QUERY_ROUTING`.
For the pinned offline model, start with **0.02** when preserving evidence
is the priority. After saving
the [weather notes](../../crates/tachikoma-mcp/examples/logseq/fixture/pages/A.md)
in namespace `demo` with page metadata, try this MCP argument object.

```json
{
  "namespace": "demo", "scope": "long_term", "mode": "hybrid",
  "query": "Quartz7 的保修期到哪天？", "filters": {"metadata": {"kind": "pages"}},
  "rerank": true, "top_k": 5, "min_rerank_score": 0.02
}
```

Check for tool errors first. On a successful opted-in call, branch on
`evidence_status`. Never feed the diagnostic `trace` to the prompt.

| Status | Meaning and action |
| --- | --- |
| `accepted` | One or more children scored at least the minimum. Inspect the cited evidence before answering. Parent text can include adjacent material. |
| `insufficient` | No child passed, or the filtered search found nothing. Report insufficient evidence in this scope. |
| `unavailable` | Embedding or reranking degraded. Check `degradation_reasons` and retry or report the failure. |

Both non-accepted outcomes return empty `blocks`, `formatted_context` and
`media_attachments`. Omitting the minimum keeps the original response
without a status. A client requiring evidence should also withhold context
if the status is missing. The [MCP test](../../crates/tachikoma-mcp/examples/shakespeare/passage_tests.rs)
uses controlled scores to check equality, a missing warranty date, an
unrelated topic, filters and failures. Run
`cargo test --locked --example shakespeare -- abstain_before replay_trace_score`.

### Synthetic calibration and comparison

#### Checking the 0.02 cutoff

With the smoke-test environment and `demo` snapshot above, freeze the
[additional cases](../../crates/tachikoma-mcp/examples/logseq/abstention/cases.jsonl)
once. Run both layouts on each snapshot.

```sh
"$PYO3_PYTHON" -B "$D/evaluate.py" freeze --abstention --name pairs
for snapshot in pairs demo; do
  for arm in spans tree; do
    "$PYO3_PYTHON" -B "$D/evaluate.py" run --models "$MODELS" \
      --snapshot "$C/logseq-$snapshot" --split all --trial control \
      --chunking "$arm" --min-rerank-score 0.02 --name "$snapshot-$arm-002" || exit 1
  done
done
```

Both layouts retained every labeled child on all 21 answerable questions
(Hit, Recall and Complete@5 all 100%). They withheld context on 8 of 15
unanswerable questions. All seven questions about missing attributes of
known topics still returned results. For example, a matching product
name alone cannot establish a warranty date. Check the cited text.

We chose 0.02 after examining all 36 synthetic cases, including the
holdout. These results describe the same sample. Validate on fresh data
before relying on the cutoff for another corpus.

#### Original 0.335 calibration and comparison

Reuse the `pairs` and `demo` snapshots above. The additional fixture
has 12 development and 16 held-out questions with disjoint evidence
sources. Each split has equal numbers of positives and negatives. Half
the negatives ask for a missing attribute of a known topic. Keep the
existing eight questions separate as a regression check.

```sh
compare_abstention() {
  snapshot=$1
  split=$2
  arm=$3
  shift 3
  for variant in off on; do
    name="$snapshot-$split-$arm-$variant"
    if [ "$variant" = on ]; then set -- "$@" --min-rerank-score 0.335; fi
    "$PYO3_PYTHON" -B "$D/evaluate.py" run --models "$MODELS" \
      --snapshot "$C/logseq-$snapshot" --split "$split" --trial control \
      --name "$name" "$@" || return 1
    "$PYO3_PYTHON" -B "$D/evaluate.py" replay --results "$C/logseq-$name" \
      --snapshot "$C/logseq-$snapshot" --split "$split" --trial control \
      --name "$name-replay" "$@" || return 1
  done
}
compare_abstention pairs dev spans --chunking spans
compare_abstention pairs dev tree --chunking tree
compare_abstention pairs holdout default
compare_abstention pairs holdout tree --chunking tree
compare_abstention demo all default
compare_abstention demo all tree --chunking tree
```

The pinned offline Jina model returns listwise cosine similarities.
Rank fusion only measures positions. Neither score is a probability that
the question can be answered. On development spans and tree, the lowest
score needed to retain every labeled child was 0.33564. We froze 0.335,
the highest thousandth preserving all three development metrics without
new false refusals, before running the other sets. One missing duration
scored 0.469. Even this small set has overlapping scores.

Each cell shows cutoff off → on. False positives count negatives returning
any child. False refusals count positives returning none. Hit, Recall and
Complete at five are percentages over all positives, including refusals.
For tree, count only full coverage of an original occurrence by returned
children. Read `overall.all` for default spans and `retrieval` for chunking.

| Sample | Layout | False positives | False refusals | Hit / Recall / Complete @5 (%) | Warm p50 / p95 (ms) |
| --- | --- | --- | --- | --- | --- |
| Dev (12) | spans | 6/6 → 1/6 | 0/6 → 0/6 | 100 / 100 / 100 → 100 / 100 / 100 | 91.07 / 93.14 → 90.74 / 92.29 |
| Dev (12) | tree | 6/6 → 1/6 | 0/6 → 0/6 | 100 / 100 / 100 → 100 / 100 / 100 | 90.60 / 91.39 → 90.42 / 91.29 |
| Holdout (16) | default | 8/8 → 2/8 | 0/8 → 0/8 | 100 / 100 / 100 → 75 / 75 / 75 | 90.71 / 91.50 → 90.46 / 92.42 |
| Holdout (16) | tree | 8/8 → 2/8 | 0/8 → 0/8 | 100 / 100 / 100 → 75 / 75 / 75 | 90.83 / 92.60 → 90.39 / 91.57 |
| Smoke (8) | default | 1/1 → 0/1 | 0/7 → 1/7 | 100 / 100 / 100 → 71.43 / 50 / 28.57 | 84.35 / 85.18 → 84.71 / 85.23 |
| Smoke (8) | tree | 1/1 → 0/1 | 0/7 → 1/7 | 100 / 100 / 100 → 71.43 / 50 / 28.57 | 85.04 / 86.39 → 84.11 / 84.94 |

Both layouts rejected all four unrelated holdout negatives but admitted
two of four missing attributes. Two multi-fact positives retained only
a heading. Expanded tree parents contained the facts, yet the selected
children missed them. On the smoke set, the paraphrased pressure question
was refused and an update retained only the outdated time. Every measured
query used one embedding and one rerank call. Timings include context
assembly and exclude setup and MCP transport. These small samples cannot
establish a latency improvement or a safe global floor. Recalibrate on
representative development data when changing model, clipping, candidate
pool or corpus. The historical private graph was not rerun.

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
  on filtered queries. `false_positive` is any result on negatives.
  `false_refusal` is an empty result on positives.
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
keep the final listwise budget at 50. Expect one query embedding per
question. A populated pool uses one reranker call, even if every score
falls below the minimum. A filter with no searchable children skips
reranking and records zero input bytes. Check `setup.json` for indexing
and warm-up calls.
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
results. This baseline ran without abstention and cannot measure expired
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

## Compare chunking on identical questions

Use the same build, pinned weights and private output conventions as above.
For a synthetic run set `SNAP="$C/logseq-demo"` after the smoke-test freeze.
For measured development comparisons use the authorized v2 snapshot.
Run serially and use fresh names each time.

```sh
for arm in spans recursive-matched recursive tree; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" run --snapshot "$SNAP" --models "$MODELS" \
    --split dev --trial control --chunking "$arm" --name "chunks-$arm" || exit 1
done
for arm in recursive-matched recursive tree; do
  "$PYO3_PYTHON" -B "$D/evaluate.py" replay --snapshot "$SNAP" --split dev \
    --trial control --chunking "$arm" --results "$C/logseq-chunks-$arm" \
    --control "$C/logseq-chunks-spans" --name "paired-$arm" || exit 1
done
```

Use `--chunking tree` to keep Logseq outline branches separate. Compare
its standalone results with `recursive` for identical source text including
long blocks. The paired replay above always uses `spans` as the reference.
The [tree rules](../architecture/logseq-evaluation.md#offline-chunking-comparisons)
keep a page as one document, split oversized branches at child boundaries
and attach ancestor paths to the indexed nodes.

For example, on a page named `Notes`, these three nodes share one parent.
Each is independently searchable. The fourth node starts another parent.

```markdown
- Database
  - [[PostgreSQL]]
    - Enable the vector extension
- Travel
```

In `layout.jsonl` the third node has heading
`Notes / Database / [[PostgreSQL]]`, line 3, ancestor lines `[1, 2]` and
branch line 1. The second node carries the reference `PostgreSQL`.

Replay requires no inference. Omit `--control` for a standalone replay of
any arm. A changed split, arm, file digest, layout or stage trace invalidates
the result. Keep the entire run directory private. The [synthetic tests](../../crates/tachikoma-mcp/examples/logseq/test_evidence.py)
exercise duplicate text, Unicode overlaps, skipped blocks, shared children
and incomplete context. Run the optional end-to-end test with the release
worker and offline weights to verify actual headings, long-only pages,
multi-parent blocks and replay rejection.

```sh
LOGSEQ_TEST_MODELS="$MODELS" "$PYO3_PYTHON" -B -m unittest discover -s "$D"
```

Use [the coverage rules](../architecture/logseq-evaluation.md#offline-chunking-comparisons)
when reading `summary.json`. Each stage reports full, partial and missing
occurrences. Recall divides full occurrences by all required occurrences.
The previous hybrid trial tables used question-level averages. Route
`unique` counts full coverage absent from the other route. Union `combined`
counts evidence completed only by combining the routes. Union `lost` counts
all incomplete occurrences, then each stage reports changes relative to
its predecessor. Paired `changes` compare the same stage to explicit spans.

To audit a paired result locally, find entries in `coverage.jsonl` with
`control[gold].union` other than `full`. Read the corresponding
`facts[gold]` and `selected` sets. In `mapping.jsonl` look up that frozen
ID and inspect the clipped child and parent byte ranges. Use
`layout.jsonl` in the measured directory to check each child by source and
one-based position. Passage IDs are local to an arm. Never upload these
files, the original snapshot, model caches or diagnostics.

### Development comparison of chunking policies

The final v2 snapshot supplied the same 44 development questions, including
38 positives with 49 required occurrences. No holdout questions were run.
All three arms used BM25 and dense depths of 50, RRF with `k=60` and a
50-child cutoff, then one listwise Jina call for the top five. The control
reproduced the earlier run's exact missing occurrences at union, fusion and
top five when joined by question ordinal and original source location.

| Arm | Documents | Parents | Children | Original blocks indexed |
| --- | ---: | ---: | ---: | ---: |
| Explicit spans | 527 | 527 | 5,674 | 5,674 |
| Recursive, matched | 527 | 635 | 864 | 5,674 |
| Recursive, expanded | 531 | 692 | 1,279 | 6,035 |

The expanded corpus restored all 361 eligible bodies over 300 characters,
including four long-only pages. Of those bodies, 198 intersected multiple
children and 15 intersected multiple parents. Indexed child ranges covered
all bytes of each restored body. All arms excluded 146 empty blocks. The
frozen key only labels original indexed occurrences, so expansion measures
the effect of changed surroundings and competition for retrieval slots.
It cannot establish how well questions about the restored text would fare.

Each cell shows complete occurrences out of 49 and recall. None of the
required occurrences had partial coverage at any stage in these runs.

| Stage | Explicit spans | Recursive, matched | Recursive, expanded |
| --- | ---: | ---: | ---: |
| BM25@50 | 30 (61.2%) | 37 (75.5%) | 37 (75.5%) |
| Vector@50 | 36 (73.5%) | 29 (59.2%) | 30 (61.2%) |
| Union | 41 (83.7%) | 41 (83.7%) | 41 (83.7%) |
| RRF@50 | 38 (77.6%) | 40 (81.6%) | 39 (79.6%) |
| Jina@5 | 36 (73.5%) | 35 (71.4%) | 35 (71.4%) |
| Returned parents | 37 (75.5%) | 35 (71.4%) | 35 (71.4%) |

| Arm | BM25 only | Vector only | Missed by union | Lost at RRF | Lost at Jina | Parent gains / losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Explicit spans | 5 | 11 | 8 | 3 | 2 | 1 / 0 |
| Recursive, matched | 12 | 4 | 8 | 1 | 5 | 0 / 0 |
| Recursive, expanded | 11 | 4 | 8 | 2 | 4 | 0 / 0 |

With identical bodies, recursive chunking gained three union occurrences
and lost three. Two extra occurrences reached the reranker overall, but
five fell out of the top five at that step. The final context gained
three and lost five relative to spans. Expanding the recursive corpus
then gained one union occurrence and lost another relative to matched.
Two occurrences entered the final context and two left. Neither recursive
arm improved final coverage on these questions.

The eight original union misses followed four paths across the two
recursive runs. The breakdown counts occurrences without exposing queries.

| Count | Matched | Expanded |
| ---: | --- | --- |
| 4 | Missed both routes | Missed both routes |
| 2 | BM25 only, retained through context | BM25 only, retained through context |
| 1 | Both routes, dropped at Jina | Both routes, retained through context |
| 1 | Missed both routes | BM25 only, dropped at RRF |

As a check on the scoring rule, counting any same-page child in the union
would have added five false positives to spans and three to each recursive
arm. Each measured run used 44 query embeddings and 44 listwise calls.
The raw query and candidate inputs to Jina totaled 264,803 bytes for spans,
1,701,231 for matched and 1,752,121 for expanded. The larger children
substantially increased input size even with the same candidate limit.

### Development comparison with the Logseq outline

The original character-tokenized `tree` run used the same 531 documents as `recursive`, including the
361 restored long blocks. It produced 2,441 context parents and 6,222
searchable children. All children were confined to a single original node.
The table counts complete occurrences out of the same 49 on 38 positive
development questions. Six negative questions were also run.

| Policy | BM25 | Vector | Union | RRF | Jina | Context | Questions complete in context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Recursive, expanded | 37 | 30 | 41 | 39 | 35 | 35 | 27 |
| Tree | 28 | 36 | 41 | 37 | 35 | 37 | 29 |

Relative to the expanded recursive layout, the outline gained eight
vector occurrences and lost two. BM25 gained one and lost ten. The union
gained four and lost four. Parent expansion added two occurrences to the
reranked five. The final context matched the original explicit baseline's
total. All eight original union misses remained outside the tree union.
The frozen labels do not test retrieval of the newly included long blocks.

### Tree retrieval with Jieba search mode

The [shared tokenizer](../../crates/tachikoma-core/src/lexical.rs) now uses
`jieba-rs` 0.12.1 search mode with HMM and the 794-entry Chinese list from
`stop-words` 0.10.2. A fresh `--chunking tree` run on the same development
snapshot rebuilt the passage index and ran both models. All 6,222 children
and their parent assignments matched after accounting for generated IDs.
The vector rankings stayed identical for all 44 questions.

| Tree tokenizer | BM25 | Vector | Union | RRF | Jina | Context | Questions complete in context |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Character baseline | 28 | 36 | 41 | 37 | 35 | 37 | 29 |
| Jieba search with stop-word filtering | 48 | 36 | 49 | 49 | 44 | 47 | 36 |

BM25 retained every prior hit and added 20. Vector search supplied the
remaining occurrence. Jina's top five dropped five occurrences and parent
expansion recovered three. The final context preserved every prior hit.
These results measure coverage on identifier-based development questions.
They do not measure answer quality, abstention on negative questions or
generalization to free-form Chinese questions.
