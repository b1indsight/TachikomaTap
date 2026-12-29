# Reproducible Shakespeare evidence

**Goal**

Let readers audit each fact, extract and citation in the [full-play benchmark](runnable-demo-with-shakespeare-tests.md#passage-retrieval-and-evaluation).
Reject incomplete inputs before measuring. Preserve the existing demo,
search behavior, MCP contracts and published measurements.

## Plan

### Acceptance demo

With the pinned plays cached under `$SHAKESPEARE_DATA/bosak`, run

```sh
scripts/evaluate-shakespeare.sh --replay
```

Rebuild the speeches and replay the five published rankings without models.
For question 149, verify the sleep and dreams lines separately. A speech
can support a fact even when its opening sentence is irrelevant. The
intact top five should support both facts and the split top five only one.
Reject a changed witness, a citation with the right ID but wrong text, or
a missing ranking. The live evaluation must also reject duplicated,
missing or truncated sections and incomplete embedding jobs before timing
any questions. See the [walkthrough and results](../feature-walkthroughs/shakespeare/README.md).

### Cross-module interface and behavior

The example's Python preparation owns the pinned XML conversion. Validate
the complete ordered save requests against that source and give Rust
only validated requests and the ordered prompts. Rust checks the
committed passage identities and vector counts before querying the
[existing retrieval paths](../architecture/memory-and-rag.md).

The offline evaluator owns frozen claim witnesses (speech, dialogue
interval and original text), independent opening-sentence judgments and
scoring. Verify the returned speeches and actual parent contexts before
crediting their evidence. Publish label revisions, provenance and replay
instructions alongside the historical report. Preserve existing question
order, alternatives, metric names and ranking format. Distinguish scores
recoverable from IDs and XML from measurements requiring the original
trace or a fresh model run.

### Rejected alternatives and reasons

ID membership alone cannot detect a missing line. Totals alone can hide
a duplicated passage replacing another. Repeating inference for an
unchanged ranking introduces new timings and cannot reproduce the exact
recorded responses. Keep replay and live validation separate.
