"""Score a complete best-first MCP trace against frozen passage and extract labels."""

import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

from prepare import REPOS

HERE = Path(__file__).resolve().parent
ROUTES = ("lexical_bm25", "vector", "hybrid", "hybrid_rerank", "decomposed")
CUTOFFS = (1, 3, 5)


def inventory(root):
    """Return exact dialogue per stable speech ID. Check coverage independently of ranking."""
    texts = {}
    counts = Counter()
    with (root / "sections.jsonl").open(encoding="utf8") as source:
        for line in source:
            section = json.loads(line)
            raw = section["content"].encode()
            start = 0
            for position, span in enumerate(section["spans"], 1):
                key = f"{section['source_id']}:{position}"
                texts[key] = raw[start : span["end"]].decode()
                counts[key.split(":")[0]] += 1
                start = span["end"] + 1
    if len(texts) != 31014 or counts != json.loads(
        (root / "coverage.json").read_text()
    ):
        raise ValueError("Corpus and database coverage disagree")
    return texts, counts


def labels(texts):
    """A semicolon separates required facts. Commas group interchangeable witnesses."""
    gold = {}
    play_counts = defaultdict(Counter)
    with (HERE / "questions.tsv").open(encoding="utf8") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            facts = [group.split(",") for group in row["facts"].split(";")]
            extracts = (
                row["relevant_extracts"].split(",") if row["relevant_extracts"] else []
            )
            ids = {key for group in facts for key in group}
            if not set(extracts) <= ids or not all(key in texts for key in ids):
                raise ValueError(f"Invalid evidence labels: {row}")
            plays = {key.split(":")[0] for key in ids}
            if row["type"] == "cross":
                if len(plays) < 2:
                    raise ValueError(f"Expected cross-play evidence: {row}")
            else:
                (play,) = plays
                play_counts[play][row["type"]] += 1
            gold[row["question"]] = {
                "kind": row["type"],
                "facts": facts,
                "relevant_extracts": extracts,
            }
    expected = {"quotation": 1, "paraphrase": 2, "multiple": 1}
    if (
        len(gold) != 160
        or len(play_counts) != 37
        or any(count != expected for count in play_counts.values())
    ):
        raise ValueError("Unexpected question inventory")
    return gold


def evaluate(hits, facts, relevant_extracts, k):
    """Count unique evidence once. Empty positions contribute zero to fixed-K precision."""
    gold = {key for group in facts for key in group}
    ranked = {}
    for hit in hits:
        ranked.setdefault(hit["passage_id"], hit["content"])
    keys = list(ranked)[:k]
    ranks = [rank for rank, key in enumerate(keys, 1) if key in gold]
    ideal = min(k, len(gold))
    answers = {}
    for key in keys:
        sentence = re.split(r"(?<=[.?!])\s", ranked[key], maxsplit=1)[0].strip()
        answers.setdefault(sentence, key)
    relevant = sum(key in relevant_extracts for key in answers.values())
    metrics = {
        "hit": int(bool(ranks)),
        "precision": len(ranks) / k,
        "recall": len(ranks) / len(gold),
        "rr": 1 / ranks[0] if ranks else 0,
        "ap": sum(i / rank for i, rank in enumerate(ranks, 1)) / ideal,
        "ndcg": sum(1 / math.log2(r + 1) for r in ranks)
        / sum(1 / math.log2(r + 1) for r in range(1, ideal + 1)),
        "statement_recall": sum(bool(set(group).intersection(keys)) for group in facts)
        / len(facts),
        "extract_relevance": relevant / len(answers) if answers else 0,
    }
    return metrics, [{"citation": key, "text": text} for text, key in answers.items()]


def aggregate(rows):
    times = sorted(row["latency_ms"] for row in rows)
    result = {
        "n": len(rows),
        "p50_ms": statistics.median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
    }
    for k in CUTOFFS:
        metrics = [row["scores"][k] for row in rows]
        result[k] = {
            name: statistics.mean(item[name] for item in metrics) for name in metrics[0]
        }
    return result


def score(root):
    texts, counts = inventory(root)
    gold = labels(texts)
    routes = defaultdict(dict)
    with (root / "retrieval.jsonl").open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            route, question = row["route"], row["question"]
            if question in routes[route] or route not in ROUTES:
                raise ValueError("Unexpected or duplicated run")
            for hit in row["hits"]:
                if texts[hit["passage_id"]] != hit["content"]:
                    raise ValueError(f"Incorrect citation for {question}")
            row.update(gold[question], scores={}, answers={})
            for k in CUTOFFS:
                row["scores"][k], row["answers"][k] = evaluate(
                    row["hits"], row["facts"], row["relevant_extracts"], k
                )
            routes[route][question] = row

    summary = {}
    print(
        "route K Hit Precision Recall MRR MAP nDCG StatementRecall ExtractRelevance p50_ms p95_ms"
    )
    for route in ROUTES:
        if routes[route].keys() != gold.keys():
            raise ValueError(f"Incomplete run: {route}")
        rows = list(routes[route].values())
        overall = aggregate(rows)
        summary[route] = {
            "overall": overall,
            "by_type": {
                kind: aggregate([r for r in rows if r["kind"] == kind])
                for kind in sorted({r["kind"] for r in rows})
            },
        }
        for k in CUTOFFS:
            print(
                route,
                k,
                *(f"{v:.4f}" for v in overall[k].values()),
                round(overall["p50_ms"], 1),
                round(overall["p95_ms"], 1),
            )

    report = {
        "coverage": counts,
        "summary": summary,
        "models": REPOS,
        "revisions": {
            f: hashlib.sha256((HERE / f).read_bytes()).hexdigest()
            for f in ("questions.tsv", "plays.sha256", "models.sha256")
        },
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (root / "report.json").write_text(json.dumps(dict(report, results=routes)) + "\n")
    # Keep an auditable best-first ranking without copying dialogue into the repository.
    with (root / "rankings.tsv").open("w", encoding="utf8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(["question_number", *ROUTES])
        for number, question in enumerate(gold, 1):
            writer.writerow(
                [
                    number,
                    *(
                        ",".join(
                            hit["passage_id"] for hit in routes[route][question]["hits"]
                        )
                        for route in ROUTES
                    ),
                ]
            )
    # Expose the actual search inputs separately from the question labels.
    with (root / "splits.tsv").open("w", encoding="utf8", newline="") as output:
        writer = csv.writer(output, delimiter="\t", lineterminator="\n")
        writer.writerow(
            ["question_number", "left", "right", "statement_recall_before@5", "after@5"]
        )
        for number, question in enumerate(gold, 1):
            row = routes["decomposed"][question]
            if "subqueries" in row:
                left, right = row["subqueries"]
                before = routes["hybrid_rerank"][question]
                writer.writerow(
                    [
                        number,
                        left["query"],
                        right["query"],
                        before["scores"][5]["statement_recall"],
                        row["scores"][5]["statement_recall"],
                    ]
                )
    print("Full report:", root / "report.json")


if __name__ == "__main__":
    score(Path(sys.argv[1]))
