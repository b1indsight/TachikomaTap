"""Score block IDs against independent evidence, exposing aggregate metrics only."""

import math
from collections import Counter, defaultdict
from statistics import fmean

from cases import SCENES

TRIAL_DEPTH = {"control": 50, "depth100": 100, "depth200": 200, "heading": 50}
TOTALS = {
    "embed",
    "rerank",
    "pool",
    "ranked",
    "input_bytes",
    "missed_union",
    "missed_fusion",
    "missed_top5",
    "wins",
    "losses",
}


def passage_order(key):
    """Match RAG's source and numeric passage position tie break."""
    source, position = key.rsplit(":", 1)
    return source, int(position)


def validate_rerank(result, minimum):
    """Explain every short list from a complete, finite set of rerank scores."""
    trace = result["trace"]
    scores = {
        key: t["rerank_score"]
        for key, t in trace.items()
        if t["rerank_score"] is not None
    }
    if (
        trace.keys() != set(result["pool"])
        or scores.keys() != set(result["ranked"])
        or any(
            type(s) not in (int, float) or not math.isfinite(s) for s in scores.values()
        )
    ):
        raise ValueError("Invalid rerank scores")
    ordered = sorted(scores, key=lambda key: (-scores[key], passage_order(key)))
    if minimum is not None:
        ordered = [key for key in ordered if scores[key] >= minimum]
        status = "accepted" if ordered else "insufficient"
        if result.get("evidence_status") != status:
            raise ValueError("Inconsistent evidence status")
    if result["hits"] != ordered[:5]:
        raise ValueError("Invalid rerank cutoff")


def validate_trace(result, kinds, metadata, trial, minimum=None):
    """Validate child IDs, stage containment and model costs before scoring."""
    pool, ranked, hits = (result[name] for name in ("pool", "ranked", "hits"))
    if (
        len(pool) > 2 * TRIAL_DEPTH.get(trial, 50)
        or len(ranked) != min(50, len(pool))
        or (
            minimum is None
            and (len(hits) != min(5, len(ranked)) or "evidence_status" in result)
        )
        or any(
            not isinstance(ids, list) or len(set(ids)) != len(ids)
            for ids in (pool, ranked, hits)
        )
        or not set(hits) <= set(ranked) <= set(pool) <= kinds.keys()
        or not math.isfinite(result["ms"])
        or result["ms"] < 0
    ):
        raise ValueError("Invalid retrieval trace")
    if not pool:
        scope = metadata.get("kind")
        if scope not in ("pages", "journals") or scope in kinds.values():
            raise ValueError("Unexpected empty candidate pool")
    if minimum is not None or "trace" in result:
        validate_rerank(result, minimum)
    row = {key: result[key] for key in ("ms", "embed", "rerank")}
    if any(
        type(result[k]) is not int or result[k] != expected
        for k, expected in (("embed", 1), ("rerank", int(bool(pool))))
    ):
        raise ValueError("Invalid model call counts")
    if trial:
        size = result["input_bytes"]
        if type(size) is not int or (size <= 0 if pool else size != 0):
            raise ValueError("Invalid trial costs")
        row.update(
            pool=len(pool), ranked=len(ranked), input_bytes=result["input_bytes"]
        )
    if metadata:
        row["filter_leak"] = int(any(kinds[i] != metadata["kind"] for i in pool))
    return row


def retrieval_metrics(hits, matched, required):
    """Count empty positives as false refusals and ranking misses."""
    if not required:
        return {"false_positive": int(bool(hits))}
    return {
        "false_refusal": int(not hits),
        "hit": int(matched > 0),
        "recall": matched / required,
        "complete": int(matched == required),
    }


def score(label, result, kinds, metadata, *, trial=None, minimum=None):
    """A hit must be a ranked evidence block. Credit each required fact once."""
    gold = set(label["gold"])
    row = validate_trace(result, kinds, metadata, trial, minimum)
    pool, ranked, hits = (result[name] for name in ("pool", "ranked", "hits"))
    row.update(retrieval_metrics(hits, len(gold.intersection(hits)), len(gold)))
    if not gold:
        return row

    if trial:
        union = gold.intersection(pool)
        selected = gold.intersection(ranked)
        row.update(
            missed_union=len(gold - union),
            missed_fusion=len(union - selected),
            missed_top5=len(selected.difference(hits)),
        )
    positions = [i for i, item in enumerate(hits, 1) if item in gold]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(5, len(gold)) + 1))
    row.update(
        union_recall=len(gold.intersection(pool)) / len(gold),
        candidate_recall=len(gold.intersection(ranked)) / len(gold),
        mrr=1 / positions[0] if positions else 0,
        ndcg=sum(1 / math.log2(i + 1) for i in positions) / ideal,
    )
    if label["scene"] in ("latest_mention", "update"):
        row["latest"] = row["hit"]
        row["expired" if label["scene"] == "update" else "earlier"] = int(
            bool(set(label["old"]).intersection(hits))
        )
    return row


def aggregate(rows):
    """Use only applicable denominators, nearest-rank percentiles and call totals."""
    result = {"n": len(rows)}
    if not rows:
        return result
    values = defaultdict(list)
    for row in rows:
        for key, value in row.items():
            values[key].append(value)
    ms = sorted(values.pop("ms"))
    result["positive"] = len(values.get("hit", []))
    for key, items in values.items():
        result[key] = sum(items) if key in TOTALS else round(fmean(items), 5)
    for p in (50, 95):
        result[f"p{p}_ms"] = round(ms[math.ceil(len(ms) * p / 100) - 1], 2)
    return result


def verify_sequence(inputs, results, selection):
    """Check all bindings before scoring. Only verified v1 inputs pass None."""
    for ordinal, ((intent, _), result) in enumerate(zip(inputs, results, strict=True)):
        if selection is None:
            if set(result) != {"hits", "pool", "ranked", "ms", "embed", "rerank"}:
                raise ValueError("Expected original v1 result fields")
        elif (
            result.get("selection") != selection
            or type(result.get("ordinal")) is not int
            or result["ordinal"] != ordinal
            or result.get("intent") != intent
            or type(result.get("pool_count")) is not int
            or result["pool_count"] != len(result["pool"])
        ):
            raise ValueError("Detached or truncated result")


def report(
    sources, inputs, results, *, selection, trial=None, control=None, minimum=None
):
    """Keep scope-specific denominators separate and reject incomplete runs."""
    if trial is not None and (trial not in TRIAL_DEPTH or selection is None):
        raise ValueError("Invalid trial")
    verify_sequence(inputs, results, selection)
    if control is not None:
        if not trial or trial == "control":
            raise ValueError("Expected a candidate trial")
        control, control_selection = control
        # A paired comparison must pass every standalone control replay check.
        report(
            sources,
            inputs,
            control,
            trial="control",
            selection=control_selection,
            minimum=minimum,
        )
    kinds = {
        row["id"]: source["kind"]
        for source in sources
        for row in source["blocks"]
        if "id" in row
    }
    scope_counts = Counter(kinds.values())
    groups = defaultdict(lambda: defaultdict(list))
    for i, ((intent, label), result) in enumerate(zip(inputs, results, strict=True)):
        # A successful dense search fills the requested depth with in-scope IDs,
        # even when the lexical route produces no matches.
        scope = intent["metadata"].get("kind")
        available = scope_counts[scope] if scope else len(kinds)
        if result.get("trial") != trial:
            raise ValueError("Trial mismatch")
        if len(result["pool"]) < min(TRIAL_DEPTH.get(trial, 50), available) or (
            not available and result["pool"]
        ):
            raise ValueError("Invalid dense candidate count")
        row = score(
            label, result, kinds, intent["metadata"], trial=trial, minimum=minimum
        )
        if control is not None and label["gold"]:
            # Each paired query has the same denominator for both rankings.
            old = len(set(label["gold"]).intersection(control[i]["hits"]))
            new = len(set(label["gold"]).intersection(result["hits"]))
            row.update(wins=int(new > old), losses=int(new < old))
        for split in ("overall", label["split"]):
            groups[split][label["scene"]].append(row)
            groups[split]["all"].append(row)
    return {
        split: {scene: aggregate(groups[split][scene]) for scene in ("all", *SCENES)}
        for split in ("overall", "dev", "holdout")
        if split in groups
    }
