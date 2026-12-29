"""Check the published ranking against pinned XML without loading either model."""

import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

from benchmark import inventory, labels, rows
from prepare import DATA, corpus
from score import CUTOFFS, ROUTES, quality, revisions, score_hits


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
    if not historical["revisions"].items() <= hashes.items():
        raise ValueError("Published source or question order changed")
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
