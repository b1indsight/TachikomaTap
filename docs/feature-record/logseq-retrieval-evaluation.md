# Logseq retrieval evaluation

Evaluate local knowledge lookup and long-term memory against frozen block evidence.
Keep retrieval, service settings and the Shakespeare regression corpus unchanged.

## Plan

### Acceptance demo

Follow the [offline walkthrough](../feature-walkthroughs/logseq.md). A fresh
synthetic freeze produces separate query and evidence files. A measured run
reports retrieval quality, evidence completeness, conflicting versions, scope
violations, false positives and warmed resource costs per scenario and split.
Changed inputs must fail verification. Version 2 also rejects swapped,
duplicated, incomplete or wrong-split results. Decisions cannot skip a
short or unindexed mention. Same-day questions specify the ordering when
the evidence is unambiguous. A separate revision preserves the original snapshot
and surviving split assignments. The synthetic tests include a case
where a ranked hit satisfies only one of two required facts.

### Cross-module interface and behavior

The [evaluation adapter](../architecture/logseq-evaluation.md) supplies ordinary
text saves and long-term queries to the existing memory API. Only the scorer
receives the answer key. No database migration or service configuration is needed.

### Rejected alternatives and reasons

Generating labels from retrieved passages would reward the current ranker.
Scoring whole pages would count unrelated siblings as answers. Frozen block IDs
instead give a stricter, auditable lower bound, at the cost of missing unlabelled
equivalent evidence. Recent mentions alone cannot establish supersession.
