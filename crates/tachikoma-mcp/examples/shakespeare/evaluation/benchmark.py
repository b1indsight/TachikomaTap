"""Validate the corpus and annotations before sending unlabeled inputs to Rust."""

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from prepare import HERE, corpus


def verified_sections(root):
    """Compare every request, including headings, metadata and UTF-8 boundaries."""
    expected = corpus(root)
    with (root / "sections.jsonl").open(encoding="utf8") as source:
        for section, line in zip(expected, source, strict=True):
            if json.loads(line) != section:
                raise ValueError(
                    f"Prepared section differs from XML: {section['source_id']}"
                )
    return expected


def inventory(sections):
    """Index the exact fields returned by MCP and the corresponding parents."""
    speeches = {}
    parents = {}
    counts = Counter()
    for section in sections:
        source = section["source_id"]
        parents[source] = (section["title"], section["content"])
        raw = section["content"].encode()
        start = 0
        for position, span in enumerate(section["spans"], 1):
            key = f"{source}:{position}"
            speeches[key] = {
                "passage_id": key,
                "source": source,
                "position": position,
                "content": raw[start : span["end"]].decode(),
                "heading_path": span["heading_path"],
                "metadata": section["metadata"] | span["metadata"],
            }
            counts[source.split(":")[0]] += 1
            start = span["end"] + 1
    return speeches, parents, counts


def first_sentence(text):
    """Use the historical extraction rule, including the whole fragment fallback."""
    return re.split(r"(?<=[.?!])\s", text, maxsplit=1)[0].strip()


def supports(hit, span):
    """Compare the actual lines at the labeled location, even for repeated text."""
    start = hit["metadata"]["first_line"]
    lo, hi = span["first_line"], span["last_line"]
    return (
        hit["passage_id"] == span["passage_id"]
        and start <= lo <= hi <= hit["metadata"]["last_line"]
        and "\n".join(hit["content"].split("\n")[lo - start : hi - start + 1])
        == span["text"]
    )


def rows(name):
    with (HERE / name).open(encoding="utf8") as source:
        yield from csv.DictReader(source, delimiter="\t", quoting=csv.QUOTE_NONE)


def evidence_by_fact(speeches):
    """Require every labeled interval to reproduce its frozen text exactly."""
    witnesses = defaultdict(dict)
    for row in rows("evidence.tsv"):
        number, fact = int(row["question_number"]), int(row["fact"])
        key = row["passage_id"]
        span = {
            "passage_id": key,
            "first_line": int(row["first_line"]),
            "last_line": int(row["last_line"]),
            "text": row["text"].replace("\\n", "\n"),
        }
        if (
            not span["text"].strip()
            or not supports(speeches[key], span)
            or key in witnesses[number, fact]
        ):
            raise ValueError(f"Invalid witness: {row}")
        witnesses[number, fact][key] = span

    return witnesses


def extract_judgments(speeches):
    """An opening sentence can be relevant outside the passage gold set."""
    judgments = defaultdict(dict)
    for row in rows("extracts.tsv"):
        number, key = int(row["question_number"]), row["passage_id"]
        sentence = row["sentence"].replace("\\n", "\n")
        if (
            row["relevant"] not in ("0", "1")
            or first_sentence(speeches[key]["content"]) != sentence
            or key in judgments[number]
        ):
            raise ValueError(f"Invalid extract: {row}")
        judgments[number][key] = {"text": sentence, "relevant": row["relevant"] == "1"}

    return judgments


def labels(speeches):
    """Join independent judgments to the original one-based question and fact order."""
    witnesses = evidence_by_fact(speeches)
    judgments = extract_judgments(speeches)
    gold = {}
    play_counts = defaultdict(Counter)
    for number, row in enumerate(rows("questions.tsv"), 1):
        kind = row["type"]
        facts = [group.split(",") for group in row["facts"].split(";")]
        required = 2 if kind in ("multiple", "cross") else 1
        if (
            len(facts) != required
            or not row["question"].strip()
            or row["question"] in gold
        ):
            raise ValueError(f"Invalid question or fact count: {row}")
        evidence = []
        for fact, group in enumerate(facts, 1):
            spans = witnesses.pop((number, fact), {})
            if sorted(group) != sorted(spans):
                raise ValueError(f"Missing or unexpected evidence: {row}")
            evidence.append(list(spans.values()))
        extracts = judgments.pop(number, {})
        ids = {key for group in facts for key in group}
        if not ids <= extracts.keys():
            raise ValueError(f"Missing extract judgment: {row}")
        plays = {key.split(":")[0] for key in ids}
        if kind == "cross":
            if len(plays) < 2:
                raise ValueError(f"Expected cross-play evidence: {row}")
        else:
            (play,) = plays
            play_counts[play][kind] += 1
        gold[row["question"]] = {
            "kind": kind,
            "facts": facts,
            "evidence": evidence,
            "extracts": extracts,
            "relevant_extracts": [
                key for key, item in extracts.items() if item["relevant"]
            ],
        }

    expected = {"quotation": 1, "paraphrase": 2, "multiple": 1}
    if (
        witnesses
        or judgments
        or len(gold) != 160
        or len(play_counts) != 37
        or any(count != expected for count in play_counts.values())
    ):
        raise ValueError("Unexpected question or annotation inventory")
    return gold


if __name__ == "__main__":
    sections = verified_sections(Path(sys.argv[1]))
    speeches, _, _ = inventory(sections)
    # Hand off the checked snapshot so ingestion never reopens an unchecked file.
    json.dump([sections, list(labels(speeches))], sys.stdout)
