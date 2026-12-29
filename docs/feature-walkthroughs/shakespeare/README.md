# Shakespeare retrieval results

**Returning complete sections exposed additional evidence on 12 of 160
questions after query splitting.** The selected speeches covered 72.19%
of claims on average. Their parent sections covered 77.50%. Exact
speech Recall@5 slipped from 72.92% to 72.29% with the new index.

The tables below retain the original measurements and judgments.
[Verify the evidence and replay the rankings](evidence.md) for independent
sentence judgments, their effect on three questions and the rerun procedure.

## Indexing the heading path

Each of the 31,014 speeches now has a path through its play, act, scene
and speaker. The adapter uses `unknown` for six speeches with no speaker.
BM25 indexes the path and the speech together. EmbeddingGemma 2 receives
the path as the title and the original speech as the text. Jina scores
the speech alone. The previous run at `573aaa7`
indexed only the dialogue for BM25 and used only the play title for
embeddings. Both runs use the same prompts, labels, models and speech IDs.

| Method | Previous Recall@5 | New Recall@5 | Previous Hit@5 | New Hit@5 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.4604 | 0.4792 | 0.5062 | 0.5563 |
| Vector | 0.5115 | 0.4688 | 0.5687 | 0.5250 |
| Hybrid | 0.5948 | 0.6135 | 0.6500 | 0.6875 |
| Hybrid + Jina | 0.6885 | 0.6979 | 0.7438 | 0.7750 |
| Hybrid + Jina with splitting | 0.7292 | 0.7229 | 0.7937 | 0.7875 |

Vector search gained 13 hits and lost 20 at five. Hybrid search gained
17 and lost 11. For [question 13](rankings.tsv#L14), the quoted speech
`com_err:8:33` fell from first to ninth in vector search. It stayed first
in BM25, ranked third after fusion and returned to first after Jina.

For intact prompts, the fused top 50 contained a labelled speech for 136
questions. Jina gained 20 top-five hits and lost six relative to fusion,
leaving 124 hits. Reranking could not recover the 24 questions with no
labelled candidate in the pool.

## Evidence in returned sections

After selecting the top five speeches, each server request returns the
complete dialogue of each distinct parent section in `formatted_context`.
The scorer verifies the text against the original section and checks the
best child's citation and score. Parent coverage credits a claim if any
labelled witness appears anywhere in those sections. Speech statement
recall credits only the five selected IDs. Both average across questions.

| Method | Speech statement recall | Parent coverage | Mean parents | Median bytes |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 0.4781 | 0.5531 | 4.58 | 46,899 |
| Vector | 0.4688 | 0.5906 | 4.27 | 43,347 |
| Hybrid | 0.6125 | 0.7000 | 4.38 | 42,251 |
| Hybrid + Jina | 0.6969 | 0.7469 | 4.61 | 43,399 |
| Hybrid + Jina with splitting | 0.7219 | 0.7750 | 4.62 | 53,091.5 |

For the 37 same-play questions requiring two speeches, splitting found
31 of 74 facts in the selected speeches and 42 in their parent sections.
For the 12 cross-play questions, both levels covered 20 of 24 facts.

Mean parents and coverage count distinct sections of the final five
hits only. For split questions, both server responses are checked
independently. Median bytes include all formatted text and delimiters
received for each question, including both responses before the merge.

## Query decomposition

The [English rules](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/decompose.rs)
split 36 of 37 same-play multi-speech questions and 10 of 12 cross-play
questions. All quotations and single-speech paraphrases stayed intact.
Judgements were frozen, but the prompts were visible during rule design.
Each split uses two independent search budgets and merges the best-first
lists alternately, keeping five distinct speech IDs.

Of the 46 split questions, 11 gained evidence, 4 lost evidence and 31 had
the same statement recall at five.

| Same-play questions requiring two speeches | Intact | Split when detected |
| --- | ---: | ---: |
| Neither speech in top five | 15 | 13 |
| One speech in top five | 17 | 17 |
| Both speeches in top five | 5 | 7 |
| Total facts found out of 74 | 27 | 31 |

Across the 37 same-play questions, lexical and vector search together
found 49 of the 74 target speeches with intact prompts and 58 with
splitting enabled. Of those 58, fusion kept 55 for Jina, 36 reached
at least one top-five list and 31 survived the final merge.

- [Question 16](rankings.tsv#L17) recovered both speeches from *The Comedy
  of Errors*. The left search ranked `com_err:4:49` second and the right
  search ranked `com_err:11:21` first. The merged list kept both.
- For [question 28](rankings.tsv#L29), the left search ranked
  `dream:3:13` 45th by vector similarity. It missed the BM25 top 50
  and ranked 76th after fusion, outside Jina's input. The selected
  speech `dream:3:38` brought the same scene into the context.
- For [question 32](rankings.tsv#L33), the left search recovered Polonius's
  speech at rank two. The right search ranked `hamlet:19:53` 21st by
  vector similarity, 41st after fusion and 38th after Jina. Its first
  hit was the preceding speech `hamlet:19:52`. The returned churchyard
  scene therefore included the gravedigger's answer even though the five
  selected IDs missed it.
- [Question 149](rankings.tsv#L150) kept Macbeth but lost Hamlet after
  splitting. The intact ranking placed Hamlet third. The left search
  returned Hamlet fifth, outside its three slots in the merged list.
  The right search ranked Hamlet 38th by vector similarity and 74th
  after fusion. None of the five retained hits pointed to Hamlet's scene.

The intermediate ranks above come from each subquery's `trace` in
`report.json`. Sort by descending score, breaking ties by passage ID.
See [the two search strings per question](splits.tsv).

## Quality by cutoff

Each row averages the same 160 questions over all 31,014 speeches. The
[question file](../../../crates/tachikoma-mcp/examples/shakespeare/evaluation/questions.tsv)
and [best-first rankings](rankings.tsv) use the same one-based question order.

| Method | K | Hit | Precision | Recall | MRR | MAP | nDCG | Statement recall | Extract relevance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 1 | 0.4875 | 0.4875 | 0.4104 | 0.4875 | 0.4875 | 0.4875 | 0.4156 | 0.4750 |
| BM25 | 3 | 0.5312 | 0.1917 | 0.4646 | 0.5062 | 0.4437 | 0.4635 | 0.4656 | 0.1854 |
| BM25 | 5 | 0.5563 | 0.1213 | 0.4792 | 0.5119 | 0.4476 | 0.4710 | 0.4781 | 0.1144 |
| Vector | 1 | 0.3438 | 0.3438 | 0.3083 | 0.3438 | 0.3438 | 0.3438 | 0.3125 | 0.3375 |
| Vector | 3 | 0.4625 | 0.1604 | 0.4073 | 0.3948 | 0.3557 | 0.3789 | 0.4094 | 0.1552 |
| Vector | 5 | 0.5250 | 0.1113 | 0.4688 | 0.4092 | 0.3714 | 0.4054 | 0.4688 | 0.1081 |
| Hybrid | 1 | 0.4750 | 0.4750 | 0.4073 | 0.4750 | 0.4750 | 0.4750 | 0.4125 | 0.4688 |
| Hybrid | 3 | 0.6375 | 0.2250 | 0.5635 | 0.5437 | 0.4816 | 0.5174 | 0.5625 | 0.2167 |
| Hybrid | 5 | 0.6875 | 0.1512 | 0.6135 | 0.5547 | 0.4960 | 0.5405 | 0.6125 | 0.1431 |
| Hybrid + Jina | 1 | 0.6813 | 0.6813 | 0.5917 | 0.6813 | 0.6813 | 0.6813 | 0.5969 | 0.6625 |
| Hybrid + Jina | 3 | 0.7375 | 0.2687 | 0.6667 | 0.7094 | 0.6427 | 0.6646 | 0.6656 | 0.2542 |
| Hybrid + Jina | 5 | 0.7750 | 0.1700 | 0.6979 | 0.7175 | 0.6501 | 0.6783 | 0.6969 | 0.1629 |
| Hybrid + Jina with splitting | 1 | 0.6375 | 0.6375 | 0.5698 | 0.6375 | 0.6375 | 0.6375 | 0.5750 | 0.6188 |
| Hybrid + Jina with splitting | 3 | 0.7688 | 0.2896 | 0.6990 | 0.7000 | 0.6547 | 0.6780 | 0.7000 | 0.2771 |
| Hybrid + Jina with splitting | 5 | 0.7875 | 0.1800 | 0.7229 | 0.7041 | 0.6611 | 0.6883 | 0.7219 | 0.1716 |

## Hit@5 by question type

The last two columns show statement recall at five before and after splitting
with Jina. A hit on only one of two required speeches
earns full Hit@5 credit but only half the statement recall.

| Type | Questions | BM25 | Vector | Hybrid | + Jina | + Jina and split | Statement recall before | After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Quotation | 37 | 1.0000 | 0.6757 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Paraphrase | 74 | 0.2973 | 0.5135 | 0.5541 | 0.7162 | 0.7162 | 0.7162 | 0.7162 |
| Multiple speeches | 37 | 0.5676 | 0.3784 | 0.5676 | 0.5946 | 0.6486 | 0.3649 | 0.4189 |
| Cross-play | 12 | 0.7500 | 0.5833 | 0.9167 | 1.0000 | 1.0000 | 0.6667 | 0.8333 |

## Wall-clock query latency

| Method | Questions hit at 5 | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| BM25 | 89 | 403.7 | 613.0 |
| Vector | 84 | 20.6 | 21.6 |
| Hybrid | 110 | 427.5 | 650.8 |
| Hybrid + Jina | 124 | 1421.2 | 2177.2 |
| Hybrid + Jina with splitting | 126 | 1503.0 | 2693.0 |

For the 46 affected prompts alone, median latency rose from
1,580 to 2,156 ms. Each split includes both sequential requests and merging.
The two responses together carried a median of 86,481 context bytes.
The other 114 questions reuse the intact timing plus the split check.

Measured on Apple M5, 24 GiB RAM, macOS 26.6.2 and PostgreSQL 17.11.
This run used a Rust release build, Python 3.12 and PyTorch MPS with
BF16 weights. The four server routes ran once after a warm-up request.
The paired reranking measurements ran sequentially. Times include HTTP,
parent reconstruction, database searches, live query inference where
applicable and response decoding. The vector path
reuses the last filtered vector matrix in RAM. These are warm timings on
one machine. They exclude setup, document embedding and scoring.
The timed build deduplicated by document ID. The final implementation
uses the committed revision to detect concurrent replacements. Every
document had one revision during measurement.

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
