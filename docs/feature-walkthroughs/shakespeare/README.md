# Shakespeare retrieval results

**Splitting coordinated queries raised Recall@5 from 68.85% to 72.92%.**
The client used the same hybrid retrieval and Jina models for each search.
It returned five distinct passages per question across both searches.
Hit@5 rose from 119 to 127 questions, while Hit@1 fell from 110 to 104.

## Query decomposition

The [English rules](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/decompose.rs)
split 36 of 37 same-play multi-speech questions and 10 of 12 cross-play
questions. All quotations and single-speech paraphrases stayed intact.
Of the [46 split prompts](splits.tsv), 15 gained a fact, two lost a fact
and 29 scored the same. Judgements were frozen, but the prompts were
visible during rule design. This comparison measures this question set.

| Same-play questions requiring two speeches | Intact | Split when detected |
| --- | ---: | ---: |
| Neither speech in top five | 20 | 12 |
| One speech in top five | 13 | 19 |
| Both speeches in top five | 4 | 6 |
| Total facts found out of 74 | 21 | 31 |

For those 37 questions, the union of lexical and dense candidates contained
37 of 74 target speeches before splitting and 51 after. Of the latter,
48 reached reranking and 38 made at least one top-five list. Alternating
the lists under the shared cutoff retained 31. A split uses two search
budgets, so the comparison holds output size fixed but increases compute.

- [Question 28](rankings.tsv#L29) gained the missing Titania passage.
  Each target ranked first for its own subquery.
- [Question 16](rankings.tsv#L17) lost the second fact. The right list's
  third result fell outside the five slots when alternating left first.
- [Question 149](rankings.tsv#L150) lost Hamlet. The split query about
  dreams omitted the word “sleep” and neither search retrieved the speech.
  [Question 32](rankings.tsv#L33) still missed both Hamlet speeches.

## Intact queries

Across 160 questions, hybrid retrieval followed by Jina placed relevant
evidence in the first five results for **119** questions. Hybrid alone did
so for 104. Reranking gained 18 hits and lost 3. The fused top-50 pool
contained relevant evidence for 131 questions. The reranker could not recover
the 29 cases where the pool lacked a labelled passage.

For [question 149](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/questions.tsv#L150),
the comparison of sleep in Macbeth and Hamlet, [hybrid search](rankings.tsv#L150)
placed Macbeth second and missed Hamlet at five. Jina moved the two
supporting speeches into first and second place. In the opposite direction,
[question 2](rankings.tsv#L3) lost the relevant Antony and Cleopatra speech
from third place after reranking.

## Quality by cutoff

Each row averages the same 160 questions over all 31,014 speeches. The
[question file](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/questions.tsv)
and [best-first rankings](rankings.tsv) use the same one-based question order.

| Method | K | Hit | Precision | Recall | MRR | MAP | nDCG | Statement recall | Extract relevance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1 | 0.4375 | 0.4375 | 0.3885 | 0.4375 | 0.4375 | 0.4375 | 0.3937 | 0.4375 |
| BM25 | 3 | 0.4938 | 0.1771 | 0.4458 | 0.4615 | 0.4203 | 0.4366 | 0.4469 | 0.1729 |
| BM25 | 5 | 0.5062 | 0.1113 | 0.4604 | 0.4643 | 0.4249 | 0.4436 | 0.4594 | 0.1072 |
| Vector | 1 | 0.3625 | 0.3625 | 0.3271 | 0.3625 | 0.3625 | 0.3625 | 0.3312 | 0.3563 |
| Vector | 3 | 0.5062 | 0.1771 | 0.4625 | 0.4271 | 0.3948 | 0.4202 | 0.4625 | 0.1729 |
| Vector | 5 | 0.5687 | 0.1188 | 0.5115 | 0.4411 | 0.4060 | 0.4416 | 0.5125 | 0.1156 |
| Hybrid | 1 | 0.4813 | 0.4813 | 0.4292 | 0.4813 | 0.4813 | 0.4813 | 0.4344 | 0.4813 |
| Hybrid | 3 | 0.6000 | 0.2125 | 0.5479 | 0.5292 | 0.4847 | 0.5114 | 0.5469 | 0.2083 |
| Hybrid | 5 | 0.6500 | 0.1413 | 0.5948 | 0.5404 | 0.4974 | 0.5326 | 0.5938 | 0.1344 |
| Hybrid + Jina | 1 | 0.6875 | 0.6875 | 0.6010 | 0.6875 | 0.6875 | 0.6875 | 0.6062 | 0.6687 |
| Hybrid + Jina | 3 | 0.7312 | 0.2708 | 0.6760 | 0.7063 | 0.6536 | 0.6717 | 0.6750 | 0.2583 |
| Hybrid + Jina | 5 | 0.7438 | 0.1650 | 0.6885 | 0.7091 | 0.6565 | 0.6768 | 0.6875 | 0.1577 |
| Hybrid + Jina with splitting | 1 | 0.6500 | 0.6500 | 0.5823 | 0.6500 | 0.6500 | 0.6500 | 0.5875 | 0.6312 |
| Hybrid + Jina with splitting | 3 | 0.7688 | 0.2896 | 0.7052 | 0.7042 | 0.6620 | 0.6840 | 0.7063 | 0.2792 |
| Hybrid + Jina with splitting | 5 | 0.7937 | 0.1813 | 0.7292 | 0.7101 | 0.6687 | 0.6952 | 0.7281 | 0.1746 |

## Hit@5 by question type

The last two columns show statement recall at five before and after splitting
with Jina. A hit on only one of two required speeches
earns full Hit@5 credit but only half the statement recall.

| Type | Questions | BM25 | Vector | Hybrid | + Jina | + Jina and split | Statement recall before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quotation | 37 | 1.0000 | 0.8378 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Paraphrase | 74 | 0.3243 | 0.5405 | 0.5811 | 0.7297 | 0.7297 | 0.7297 | 0.7297 |
| Multiple speeches | 37 | 0.3784 | 0.3243 | 0.3784 | 0.4595 | 0.6757 | 0.2838 | 0.4189 |
| Cross-play | 12 | 0.5000 | 0.6667 | 0.8333 | 0.9167 | 0.9167 | 0.7083 | 0.8333 |

## Wall-clock query latency

| Method | Questions hit at 5 | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| BM25 | 81 | 274.2 | 392.6 |
| Vector | 91 | 19.6 | 20.3 |
| Hybrid | 104 | 297.3 | 414.5 |
| Hybrid + Jina | 119 | 1325.0 | 2279.2 |
| Hybrid + Jina with splitting | 127 | 1418.0 | 2619.8 |

For the 46 affected prompts alone, median latency rose from 1,569 to
2,154 ms. Each split includes both sequential requests and merging.
The other 114 questions reuse the intact timing plus the split check.

Measured on Apple M5, 24 GiB RAM, macOS 26.6.2 and PostgreSQL 17.11.
This run used a Rust release build, Python 3.12 and PyTorch MPS with
BF16 weights. The four server routes ran once after a warm-up request.
Local build checks overlapped part of the hybrid-only baseline. The paired
reranking measurements ran sequentially. Times include HTTP, database work, live
query inference where applicable and response decoding. The vector path
reuses the last filtered vector matrix in RAM. These are warm timings on
one machine. They exclude setup, document embedding and scoring.

## How to read the scores

- Passage relevance uses a fixed, manually authored set of speech IDs.
  A semicolon separates required claims. Commas group alternative witnesses
  for the same claim. Unlabelled passages receive no credit, so plausible
  alternative answers can score as misses. Paraphrases and multi-speech
  prompts sometimes refer to the same speeches. This is a demonstration
  corpus with sparse judgements. Results may differ on unseen workloads.
- Hit measures whether there is any relevant passage. Precision divides
  relevant hits by K and recall by the gold passage count. MRR averages
  reciprocal first-hit rank. MAP averages precision at relevant ranks
  summed and divided by the smaller of K and the gold count. nDCG uses
  binary gains and log-base-two rank discounting. Empty lists score zero.
- The extractive answer takes the first sentence of each selected speech,
  or the entire fragment if there is no sentence boundary. Identical
  sentences count once. Extract relevance is the fraction of cited extracts
  marked relevant in the separate sentence labels. A later sentence may
  support a claim even when the first sentence does not. No generative
  model was graded for faithfulness or factual accuracy.

See the [walkthrough](../multi-agent-memory-flows.md#full-play-retrieval-evaluation)
for reproduction and the [machine-readable summary](summary.json) for
per-play coverage, model pins, file digests and all subgroup scores.
