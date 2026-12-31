# Verifying the Shakespeare results

The [published summary](summary.json), [rankings](rankings.tsv) and
[splits](splits.tsv) describe the original measured run. The
[evidence replay](evidence-replay.json) scores those rankings again with
the pinned XML and independent sentence judgments. It contains no new
timings or model outputs.

## Reproduce quality without inference

Run from the repository root with Python 3.12 and curl. The default cache
is `target/shakespeare`. Set `SHAKESPEARE_DATA` to reuse another cache.
Only missing plays are fetched. A checksum mismatch stops replay.

```sh
report=docs/feature-walkthroughs/shakespeare
mkdir -p target
scripts/evaluate-shakespeare.sh --replay > target/replay.json &&
  cmp target/replay.json "$report/evidence-replay.json"
```

[Replay](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/replay.py)
requires the original model and manifest revisions, question hash, coverage
and all five routes with overall and four per-type summaries. Missing
measurements, a p95 below the median, or incomplete summaries stop replay.
Replay verifies the per-play counts and ranking order, reconstructs
all 800 lists from the XML and checks every overall and per-type quality
metric at 1, 3 and 5 with the historical sentence labels. It also checks
parent counts and potential parent coverage at five. The output records the ranking and annotation digests
and the overall scores with the new labels. The comparison above also
detects reorderings that leave averages unchanged.

## Follow one claim from XML to answer

The [questions](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/questions.tsv)
keep their original order and passage gold sets. Each semicolon starts
another required fact. Commas separate alternative witnesses. The
[evidence table](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/evidence.tsv)
gives 212 witnesses for 209 facts across 160 questions. Question, fact,
section, speech and dialogue line numbers start at one. Both line endpoints
are inclusive and relative to the play. Count XML `LINE` elements inside
speeches, excluding stage directions but retaining their tails. In both
annotation tables, literal `\n` denotes a line break. The
[converter](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/prepare.py)
uses [Jon Bosak's Moby XML edition](https://www.ibiblio.org/xml/examples/shakespeare/)
and the [pinned hashes](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/plays.sha256).

For [question 149](rankings.tsv#L150), read Macbeth lines 653–654 and
Hamlet lines 1733–1736 in the [two witnesses](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/evidence.tsv#L189).
At five the intact reranking includes both locations. Splitting leaves
only Macbeth, so statement recall falls from 1 to 0.5. Hamlet's opening
sentence ends before the dreams passage. It earns no extract credit.

The [sentence table](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/extracts.tsv#L189)
pins the exact first sentence and a binary judgment for each labeled
question and speech pair. A positive extract must contain the requested
quotation or express the defining action or relationship for at least one
part of the prompt. A citation can identify the speaker, but later lines
cannot supply an action missing from the opening. A keyword alone earns
no credit. Unlisted pairs get zero credit. The historical rule
ends the sentence at the first period, question mark or exclamation mark
followed by whitespace. It takes the whole fragment otherwise. Identical
sentences retain the first citation. This is a sparse judgment set.

Of the 214 judgments, 204 are positive. For question 149 the opening of
`macbeth:9:20` stops at “Sleep no more!” before the voice names the murderer.
For [question 158](rankings.tsv#L159), `rich_iii:24:2` opens with “A horse!”
and only later offers a kingdom in exchange. Both openings score zero,
while both speeches still support their respective facts.

The new labels include two relevant openings outside the fixed passage
gold sets, identified while auditing the published rankings. In question
149, `macbeth:9:22` names Glamis as the murderer of sleep. In question
151, `merchant:1:18` compares the world to a stage. These retrospective
judgments affect only extract relevance. They do not demonstrate an
improvement in retrieval. The original `relevant_extracts` column remains
available for historical verification.

| Extract relevance | Historical @1 | Replay @1 | Historical @3 | Replay @3 | Historical @5 | Replay @5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 0.4750 | 0.4688 | 0.1854 | 0.1833 | 0.1144 | 0.1131 |
| Vector | 0.3375 | 0.3375 | 0.1552 | 0.1552 | 0.1081 | 0.1081 |
| Hybrid | 0.4688 | 0.4625 | 0.2167 | 0.2146 | 0.1431 | 0.1406 |
| Hybrid + Jina | 0.6625 | 0.6500 | 0.2542 | 0.2542 | 0.1629 | 0.1629 |
| With splitting | 0.6188 | 0.6062 | 0.2771 | 0.2771 | 0.1716 | 0.1716 |

For both reranked methods the changes cancel at three and five. All other
overall metrics match the [historical table](README.md#quality-by-cutoff).

## Verify actual responses

Rankings alone cannot establish what the server sent. To check citations,
parent text, byte counts, discarded split hits and recorded timings, use a
copy of the original trace. Keep the old outputs intact. Set `archive` to
the run directory. Missing XML files will be downloaded into the work directory.

```sh
evaluation=crates/tachikoma-mcp/examples/shakespeare/evaluation
report=docs/feature-walkthroughs/shakespeare
mkdir -p target
work=$(mktemp -d "$PWD/target/rescore.XXXXXX")
cp "$archive/sections.jsonl" "$archive/coverage.json" "$archive/retrieval.jsonl" "$work/"
if [ -d "$archive/bosak" ]; then
  cp -RL "$archive/bosak" "$work/"
fi
python3 "$evaluation/score.py" "$work" &&
  cmp "$work/rankings.tsv" "$report/rankings.tsv" &&
  cmp "$work/splits.tsv" "$report/splits.tsv"
```

This check used the following cached input digests (SHA-256). Both TSV
outputs matched byte for byte. The five overall quality summaries matched
the replay, and parent coverage, parent counts, median context bytes and
warm latency percentiles matched the original summary. Recomputing a
percentile from a trace reuses the original measurements.

| Input | SHA-256 |
| --- | --- |
| sections.jsonl | `2693c92ea11b03f95a79653a765b5c855c20ee16cccad02831e926b165e66195` |
| coverage.json | `5893d4f368513fca1cc44d7c496d99c0d06257b6b000b1b7206d7415f27f6a80` |
| retrieval.jsonl | `7c8fafad58d1caea330df502ca2ad21cd5696b65a480ded620e58f07842d24e4` |

The [scorer](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/score.py)
checks speech text, headings, typed positions, line and speaker metadata.
Each section maps to a unique long-term document ID throughout the trace.
Speeches in the same section share that ID. Raw responses, copied hits and
split rankings must carry finite numeric scores. Booleans are rejected.
Parent blocks must reproduce the original sections without unrelated
text around them. For split queries the scorer alternates left then right at
each rank, keeps the first occurrence of each speech and checks that the
first five distinct hits match the recorded merge in full. It matches original
lines at their labeled positions and checks every emitted sentence against
its cited speech. Inspect `report.json` for each question's evidence,
extract judgments, answers and scores. See the
[scoring tests](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/test_score.py).

## When to run the models

No new inference is needed for this label audit. Run
[`scripts/evaluate-shakespeare.sh`](../../../scripts/evaluate-shakespeare.sh)
without arguments for changed prompts, data, retrieval or model behavior,
fresh latency measurements, or new server responses when the trace is
unavailable. Follow the [setup instructions](../../../README.md#evaluate-all-37-plays).
Use a separate writable `SHAKESPEARE_DATA` directory. Reuse verified
`bosak/`, `models/` and `embeddings/embeddinggemma2-f9972ac2-v1/` there.
The last directory caches ordered document batches. Query embedding and
reranking still run live. A new run cannot recover missing historical timings.

[Preflight](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/benchmark.py)
rebuilds all 771 sections from XML and compares every prepared request in
order, including UTF-8 boundaries and metadata. Only the checked documents
and plain prompts reach the [Rust driver](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/mod.rs).
It requires each job to return the exact ordered passage IDs and one stored
vector per speech before probing the restart or measuring. These live job
checks require a running database. Offline replay cannot certify its state.
See the [input tests](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/test_corpus.py).
