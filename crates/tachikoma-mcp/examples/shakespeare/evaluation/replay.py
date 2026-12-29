"""Check the published ranking against pinned XML without loading either model."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from benchmark import PER_PLAY, inventory, labels, rows
from prepare import DATA, REPOS, corpus
from score import CUTOFFS, ROUTES, finite_number, quality, revisions, score_hits


def check_archive(historical, hashes):
    """Require the full historical inventory before loading XML or checking scores."""
    pins = {
        key: hashes[key] for key in ("questions.tsv", "plays.sha256", "models.sha256")
    }
    if historical.get("revisions") != pins or historical.get("models") != REPOS:
        raise ValueError("Missing or changed published inputs")
    summaries = historical.get("summary", {})
    if not historical.get("coverage") or summaries.keys() != set(ROUTES):
        raise ValueError("Missing coverage or incorrect route inventory")
    for route, summary in summaries.items():
        groups = summary.get("by_type", {})
        if groups.keys() != {*PER_PLAY, "cross"}:
            raise ValueError(f"Incorrect question types for {route}")
        context = summary.get("context_at_5", {})
        if not {"parent_count", "parent_coverage", "median_bytes"} <= context.keys():
            raise ValueError(f"Incomplete context summary for {route}")
        # IDs cannot reconstruct byte counts or latency. Require valid recorded
        # values here and verify their provenance separately with the trace.
        if not finite_number(context["median_bytes"]) or context["median_bytes"] < 0:
            raise ValueError(f"Missing or invalid context size for {route}")
        for group in [summary.get("overall", {}), *groups.values()]:
            if not {"n", *map(str, CUTOFFS)} <= group.keys():
                raise ValueError(f"Incomplete quality summary for {route}")
            p50, p95 = group.get("p50_ms"), group.get("p95_ms")
            if not (finite_number(p50) and finite_number(p95) and 0 <= p50 <= p95):
                raise ValueError(f"Missing or invalid latency percentiles for {route}")


def check_quality(results, historical):
    """Verify every historical quality cell with the original extract judgments."""
    actual = quality(results)
    for k in CUTOFFS:
        actual[k]["extract_relevance"] = statistics.mean(
            row["legacy"][k] for row in results
        )
        if actual[k] != historical[str(k)] or actual["n"] != historical["n"]:
            raise ValueError(f"Historical quality mismatch at {k}: {actual[k]}")


def replay(directory):
    """Reconstruct answers from XML and return only ranking-derived results."""
    historical = json.loads((directory / "summary.json").read_text())
    hashes = revisions()
    check_archive(historical, hashes)
    speeches, _, counts = inventory(corpus(DATA))
    if dict(counts) != historical["coverage"]:
        raise ValueError("Published corpus counts changed")
    gold = labels(speeches)
    results = {route: [] for route in ROUTES}
    path = directory / "rankings.tsv"
    with path.open(encoding="utf8") as source:
        reader = csv.reader(source, delimiter="\t")
        if next(reader) != ["question_number", *ROUTES]:
            raise ValueError("Unexpected ranking columns")
        for number, (ranking, question) in enumerate(
            zip(reader, rows("questions.tsv"), strict=True), 1
        ):
            if ranking[0] != str(number):
                raise ValueError(f"Expected question {number}")
            original = question["relevant_extracts"].split(",")
            label = gold[question["question"]]
            for route, cell in zip(ROUTES, ranking[1:], strict=True):
                ids = cell.split(",")
                if len(ids) != max(CUTOFFS) or len(set(ids)) != len(ids):
                    raise ValueError(
                        f"Incomplete or duplicate ranking: {route} {number}"
                    )
                result = score_hits([speeches[key] for key in ids], label, speeches)
                result["kind"] = label["kind"]
                result["legacy"] = {
                    k: sum(a["citation"] in original for a in answer) / len(answer)
                    for k, answer in result["answers"].items()
                }
                results[route].append(result)

    report = {
        "revisions": hashes,
        "rankings.tsv": hashlib.sha256(path.read_bytes()).hexdigest(),
        "replayed": {},
    }
    for route, runs in results.items():
        previous = historical["summary"][route]
        check_quality(runs, previous["overall"])
        for kind, group in previous["by_type"].items():
            check_quality([r for r in runs if r["kind"] == kind], group)
        for name in ("parent_count", "parent_coverage"):
            if statistics.mean(r[name] for r in runs) != previous["context_at_5"][name]:
                raise ValueError(f"Historical {name} mismatch: {route}")
        report["replayed"][route] = quality(runs)
    return report


if __name__ == "__main__":
    print(json.dumps(replay(Path(sys.argv[1])), indent=2))
