"""Score block IDs against independent evidence, exposing aggregate metrics only."""

import math
from collections import defaultdict
from statistics import fmean

from cases import SCENES


def score(label, result, kinds, metadata):
    """A hit must be a ranked evidence block. Credit each required fact once."""
    gold = set(label["gold"])
    pool, ranked, hits = (result[name] for name in ("pool", "ranked", "hits"))
    if (
        len(hits) > 5
        or len(set(hits)) != len(hits)
        or not set(hits) <= set(ranked) <= set(pool) <= kinds.keys()
        or not math.isfinite(result["ms"])
        or result["ms"] < 0
    ):
        raise ValueError("Invalid retrieval trace")
    row = {key: result[key] for key in ("ms", "embed", "rerank")}
    if metadata:
        row["filter_leak"] = int(any(kinds[i] != metadata["kind"] for i in pool))
    if not gold:
        row["false_positive"] = int(bool(hits))
        return row

    positions = [i for i, item in enumerate(hits, 1) if item in gold]
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(5, len(gold)) + 1))
    row.update(
        union_recall=len(gold.intersection(pool)) / len(gold),
        candidate_recall=len(gold.intersection(ranked)) / len(gold),
        hit=int(bool(positions)),
        recall=len(positions) / len(gold),
        mrr=1 / positions[0] if positions else 0,
        ndcg=sum(1 / math.log2(i + 1) for i in positions) / ideal,
        complete=int(gold.issubset(hits)),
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
        result[key] = (
            sum(items) if key in ("embed", "rerank") else round(fmean(items), 5)
        )
    for p in (50, 95):
        result[f"p{p}_ms"] = round(ms[math.ceil(len(ms) * p / 100) - 1], 2)
    return result


def report(sources, inputs, results):
    """Keep scope-specific denominators separate and reject incomplete runs."""
    kinds = {
        row["id"]: source["kind"]
        for source in sources
        for row in source["blocks"]
        if "id" in row
    }
    groups = defaultdict(lambda: defaultdict(list))
    for (intent, label), result in zip(inputs, results, strict=True):
        row = score(label, result, kinds, intent["metadata"])
        for split in ("overall", label["split"]):
            groups[split][label["scene"]].append(row)
            groups[split]["all"].append(row)
    return {
        split: {scene: aggregate(groups[split][scene]) for scene in ("all", *SCENES)}
        for split in ("overall", "dev", "holdout")
        if split in groups
    }
