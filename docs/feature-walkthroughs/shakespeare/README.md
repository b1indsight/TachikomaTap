# Shakespeare retrieval results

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

## Hit@5 by question type

The last column counts the share of distinct reference claims supported by
the top five reranked passages. A hit on only one of two required speeches
earns full Hit@5 credit but only half the statement recall.

| Type | Questions | BM25 | Vector | Hybrid | Hybrid + Jina | Reranked statement recall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quotation | 37 | 1.0000 | 0.8378 | 1.0000 | 1.0000 | 1.0000 |
| Paraphrase | 74 | 0.3243 | 0.5405 | 0.5811 | 0.7297 | 0.7297 |
| Multiple speeches | 37 | 0.3784 | 0.3243 | 0.3784 | 0.4595 | 0.2838 |
| Cross-play | 12 | 0.5000 | 0.6667 | 0.8333 | 0.9167 | 0.7083 |

## Wall-clock query latency

| Method | Questions hit at 5 | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| BM25 | 81 | 276.0 | 392.3 |
| Vector | 91 | 20.1 | 20.7 |
| Hybrid | 104 | 292.6 | 405.6 |
| Hybrid + Jina | 119 | 1270.5 | 2224.5 |

Measured on Apple M5, 24 GiB RAM, macOS 26.6.2 and PostgreSQL 17.11.
This run used a Rust release build, Python 3.12 and PyTorch MPS with
BF16 weights. Each route ran once after a warm-up request, with no
concurrent benchmark clients. Times include HTTP, database work, live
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
