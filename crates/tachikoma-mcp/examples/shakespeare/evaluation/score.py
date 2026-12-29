"""Score a complete best-first MCP trace against frozen passage and extract labels."""

import csv
import hashlib
import json
import math
import statistics
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from itertools import zip_longest
from pathlib import Path

from benchmark import first_sentence, inventory, labels, supports, verified_sections
from prepare import HERE, REPOS

ROUTES = ("lexical_bm25", "vector", "hybrid", "hybrid_rerank", "decomposed")
CUTOFFS = (1, 3, 5)


def finite_number(value):
    """Accept only finite JSON numbers. Booleans compare equal to 0 and 1."""
    return type(value) in (int, float) and math.isfinite(value)


def check_scores(hits):
    """Validate every recorded score, including siblings omitted from the XML."""
    for hit in hits:
        if not finite_number(hit.get("score")):
            raise ValueError(f"Invalid score for {hit['passage_id']}")


def check_hits(hits, speeches):
    """Validate the complete citation, including the speaker and dialogue coordinates."""
    if len(hits) > max(CUTOFFS):
        raise ValueError("Too many hits")
    for hit in hits:
        key = hit["passage_id"]
        if key not in speeches:
            raise ValueError(f"Unknown citation: {key}")
        expected = speeches[key]
        actual = {field: hit.get(field) for field in expected}
        # Python equality treats 1, 1.0 and True as interchangeable, even
        # inside nested metadata. Compare the types stored in the JSON trace.
        if json.dumps(actual, sort_keys=True) != json.dumps(expected, sort_keys=True):
            raise ValueError(f"Incorrect citation: {key}")


def check_context(hits, context, parents, documents=None):
    """Match every returned parent to the full source and best child, best last."""
    if documents is None:
        documents = {}
    check_scores(hits)
    best = {}
    for hit in hits:
        source = hit["source"]
        doc_id = hit["doc_id"]
        if hit.get("tier") != "long_term" or not isinstance(doc_id, str) or not doc_id:
            raise ValueError(f"Invalid parent citation for {source}")
        # Each of the 771 scenes and special sections is registered at most once.
        if source not in documents:
            if doc_id in documents.values():
                raise ValueError(f"Inconsistent parent citation for {source}")
            documents[source] = doc_id
        elif documents[source] != doc_id:
            raise ValueError(f"Inconsistent parent citation for {source}")
        best.setdefault(source, hit)
    parser = ET.XMLParser(target=ET.TreeBuilder(insert_comments=True, insert_pis=True))
    blocks = ET.fromstring("<root>" + context + "</root>", parser=parser)
    if blocks.text:
        raise ValueError("Unexpected text before parent context")
    for block, hit in zip(blocks, reversed(best.values()), strict=True):
        source = hit["source"]
        if (
            block.tail not in (None, "\n")
            or len(block)
            or block.tag != "memory_block"
            or block.attrib["tier"] != "long_term"
            or block.attrib["source"] != source
            or block.attrib["passage_id"] != hit["passage_id"]
            or block.attrib["doc_id"] != hit["doc_id"]
            or not math.isclose(float(block.attrib["score"]), hit["score"])
            or (block.attrib["heading"], block.text) != parents[source]
        ):
            raise ValueError(f"Incorrect parent context for {source}")
    return len(context.encode("utf8"))


def context_bytes(row, parents, control, documents=None):
    """Validate each server response and count its full UTF-8 context size."""
    if documents is None:
        documents = {}
    if row["route"] != "decomposed":
        return check_context(row["hits"], row.pop("context"), parents, documents)
    check_scores(row["hits"])
    if "subqueries" not in row:
        # An intact prompt reuses the checked server response.
        if row["hits"] != control["hits"]:
            raise ValueError("Changed hits without a split")
        return control["context_bytes"]

    left, right = row["subqueries"]
    size = sum(
        check_context(call["hits"], call.pop("context"), parents, documents)
        for call in (left, right)
    )
    # Independently replay decompose.rs::merge, including which occurrence
    # supplied the score when the same passage appears in both responses.
    merged = {}
    for pair in zip_longest(left["hits"], right["hits"]):
        for hit in pair:
            if hit is not None:
                merged.setdefault(hit["passage_id"], hit)
    if row["hits"] != list(merged.values())[: max(CUTOFFS)]:
        raise ValueError("Incorrect split ranking")
    return size


def supported_facts(evidence, hits):
    """Credit a fact once if any of its alternative witnesses is present in full."""
    return sum(
        any(supports(hit, span) for span in group for hit in hits) for group in evidence
    ) / len(evidence)


def evaluate(hits, evidence, extracts, k):
    """Score unique speeches, supporting lines and deduplicated answers separately."""
    gold = {span["passage_id"] for group in evidence for span in group}
    ranked = {}
    for hit in hits:
        ranked.setdefault(hit["passage_id"], hit)
    keys = list(ranked)[:k]
    ranks = [rank for rank, key in enumerate(keys, 1) if key in gold]
    ideal = min(k, len(gold))
    answers = {}
    for key in keys:
        sentence = first_sentence(ranked[key]["content"])
        answers.setdefault(sentence, key)
    relevant = sum(
        key in extracts
        and extracts[key]["relevant"]
        and extracts[key]["text"] == sentence
        for sentence, key in answers.items()
    )
    metrics = {
        "hit": int(bool(ranks)),
        "precision": len(ranks) / k,
        "recall": len(ranks) / len(gold),
        "rr": 1 / ranks[0] if ranks else 0,
        "ap": sum(i / rank for i, rank in enumerate(ranks, 1)) / ideal,
        "ndcg": sum(1 / math.log2(r + 1) for r in ranks)
        / sum(1 / math.log2(r + 1) for r in range(1, ideal + 1)),
        "statement_recall": supported_facts(evidence, [ranked[key] for key in keys]),
        "extract_relevance": relevant / len(answers) if answers else 0,
    }
    return metrics, [{"citation": key, "text": text} for text, key in answers.items()]


def score_hits(hits, label, speeches):
    """Use the same scoring path for checked MCP responses and XML ranking replay."""
    check_hits(hits, speeches)
    sources = {hit["source"] for hit in hits}
    evidence = label["evidence"]
    parent_witnesses = [
        speeches[span["passage_id"]]
        for group in evidence
        for span in group
        if speeches[span["passage_id"]]["source"] in sources
    ]
    ranked_ids = list(dict.fromkeys(hit["passage_id"] for hit in hits))
    scores, answers = {}, {}
    for k in CUTOFFS:
        scores[k], answers[k] = evaluate(hits, evidence, label["extracts"], k)
        for answer in answers[k]:
            key = answer["citation"]
            if key not in ranked_ids[:k] or (
                answer["text"] != first_sentence(speeches[key]["content"])
            ):
                raise ValueError(f"Invalid answer citation: {key}")
    return {
        "scores": scores,
        "answers": answers,
        "parent_count": len(sources),
        "parent_coverage": supported_facts(evidence, parent_witnesses),
    }


def quality(rows):
    """Macro-average quality independently of trace-only measurements."""
    result = {"n": len(rows)}
    for k in CUTOFFS:
        metrics = [row["scores"][k] for row in rows]
        result[k] = {
            name: statistics.mean(item[name] for item in metrics) for name in metrics[0]
        }
    return result


def aggregate(rows):
    times = sorted(row["latency_ms"] for row in rows)
    return {
        "p50_ms": statistics.median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        **quality(rows),
    }


def revisions():
    """Record the exact labels, source and model manifests behind a score."""
    return {
        name: hashlib.sha256((HERE / name).read_bytes()).hexdigest()
        for name in (
            "questions.tsv",
            "evidence.tsv",
            "extracts.tsv",
            "plays.sha256",
            "models.sha256",
        )
    }


def score(root):
    """Validate every response, including discarded split hits, then report the run."""
    speeches, parents, counts = inventory(verified_sections(root))
    if dict(counts) != json.loads((root / "coverage.json").read_text()):
        raise ValueError("Corpus and database coverage disagree")
    gold = labels(speeches)
    routes = defaultdict(dict)
    with (root / "retrieval.jsonl").open(encoding="utf8") as source:
        for line in source:
            row = json.loads(line)
            route, question = row["route"], row["question"]
            if question in routes[route] or route not in ROUTES:
                raise ValueError("Unexpected or duplicated run")
            for call in row.get("subqueries", []):
                check_hits(call["hits"], speeches)
            routes[route][question] = row

    # The benchmark never replaces a scene during a measured run.
    documents = {}
    summary = {}
    print(
        "route K Hit Precision Recall MRR MAP nDCG StatementRecall ExtractRelevance p50_ms p95_ms"
    )
    for route in ROUTES:
        if routes[route].keys() != gold.keys():
            raise ValueError(f"Incomplete run: {route}")
        for question, row in routes[route].items():
            row["context_bytes"] = context_bytes(
                row, parents, routes["hybrid_rerank"].get(question), documents
            )
            row.update(gold[question])
            row.update(score_hits(row["hits"], gold[question], speeches))
        rows = list(routes[route].values())
        overall = aggregate(rows)
        summary[route] = {
            "overall": overall,
            "by_type": {
                kind: aggregate([r for r in rows if r["kind"] == kind])
                for kind in sorted({r["kind"] for r in rows})
            },
        }
        summary[route]["context_at_5"] = {
            "parent_count": statistics.mean(row["parent_count"] for row in rows),
            "parent_coverage": statistics.mean(row["parent_coverage"] for row in rows),
            "median_bytes": statistics.median(row["context_bytes"] for row in rows),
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
        "revisions": revisions(),
        "inputs": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest()
            for name in ("sections.jsonl", "coverage.json", "retrieval.jsonl")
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
