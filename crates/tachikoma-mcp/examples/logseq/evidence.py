"""Score each original block occurrence against actual indexed and returned bytes."""

import html
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import groupby
from typing import NamedTuple

from corpus import DEFAULTS
from score import validate_trace, verify_sequence

STAGES = ("bm25", "vector", "union", "rrf", "jina", "context")


class Interval(NamedTuple):
    source: str
    start: int
    end: int


def index_layout(documents, layout, *, tree=False):
    """Check child slices and parent reconstruction, including gaps and overlap."""
    children, parents, owners, kinds = {}, {}, {}, {}
    groups = groupby(layout, key=lambda r: r["source_id"])
    for doc, (source, passages) in zip(documents, groups, strict=True):
        if source != doc["source_id"]:
            raise ValueError("Missing or reordered document")
        content = doc["content"].encode()
        spans = doc["spans"]
        node = 0
        branch = None
        branch_title = None
        previous_end = 0
        first = 0
        revision = parent = None
        order = -1
        for position, row in enumerate(passages, 1):
            start, end = row["start_byte"], row["end_byte"]
            overlap = row["overlap_prefix_len"]
            body = row["content"]
            joiner, suffix = row["joiner"].encode(), row["suffix"].encode()
            if (
                row["position"] != position
                or not row["revision"]
                or (revision and row["revision"] != revision)
                or not 0 <= start < end <= len(content)
                or content[start:end] != body.encode()
                or not body.strip()
                or not row["heading_path"].strip()
                or not 0 <= overlap <= DEFAULTS["overlap"]
                or overlap >= len(body)
                or ((tree or not spans) and len(body) > DEFAULTS["child"])
            ):
                raise ValueError("Invalid indexed slice")
            revision = row["revision"]
            if tree:
                # A node may span multiple children. Even its overlapping
                # fragments must stay inside the node and carry its provenance.
                while node < len(spans) and start >= spans[node]["end"]:
                    node += 1
                if node == len(spans):
                    raise ValueError("Passage outside outline")
                span = spans[node]
                node_start = spans[node - 1]["end"] + 1 if node else 0
                group = span["metadata"]["branch_line"]
                if group != branch:
                    branch_title = span["heading_path"]
                if (
                    start < node_start
                    or end > span["end"]
                    or row["heading_path"] != span["heading_path"]
                    or row["metadata"] != span["metadata"]
                    or row["parent_title"] != branch_title
                    or (group != branch and parent == row["parent_id"])
                    or (
                        group == branch
                        and start == node_start
                        and parent != row["parent_id"]
                    )
                ):
                    raise ValueError("Outline node mismatch")
                branch = group
            elif spans:
                span = spans[position - 1]
                if (
                    end != span["end"]
                    or start != (previous_end + 1 if position > 1 else 0)
                    or overlap
                    or row["heading_path"] != span["heading_path"]
                    or row["parent_order"] != 0
                ):
                    raise ValueError("Explicit span mismatch")
            if parent is None or parent != row["parent_id"]:
                parent = row["parent_id"]
                order += 1
                first = start - len(joiner)
                if (
                    not parent
                    or parent in parents
                    or overlap
                    or first < previous_end
                    or content[previous_end:first].decode().strip()
                ):
                    raise ValueError("Invalid parent boundary")
                previous_end = first
            # PostgreSQL removes a character prefix, whereas offsets count bytes.
            new_start = start + len(body[:overlap].encode())
            if (
                row["parent_order"] != order
                or start < first
                or (overlap and joiner)
                or previous_end + len(joiner) != new_start
                or content[previous_end:new_start] != joiner
                or joiner.decode().strip()
                or content[end : end + len(suffix)] != suffix
                or suffix.decode().strip()
            ):
                raise ValueError("Invalid parent reconstruction")
            previous_end = end + len(suffix)
            if (tree or not spans) and len(
                content[first:previous_end].decode()
            ) > DEFAULTS["parent"]:
                raise ValueError("Oversized parent")
            key = f"{source}:{position}"
            children[key] = Interval(source, start, end)
            parents[parent] = Interval(source, first, previous_end)
            owners[key] = parent
            kinds[key] = doc["metadata"]["kind"]
        if content[previous_end:].decode().strip() or (
            spans and not tree and position != len(spans)
        ):
            raise ValueError("Unaccounted document bytes")
    return children, parents, owners, kinds


def context_parents(result, owners, parents, bodies):
    """Verify the best citation per parent and its actual escaped body, best last."""
    selected = {}
    for hit in result["hits"]:
        selected.setdefault(owners[hit], hit)
    context = result["context"]
    offset = 0
    for parent, hit in reversed(selected.items()):
        block = CONTEXT.match(context, offset)
        source, start, end = parents[parent]
        if (
            not block
            or block[1] != hit
            or block[2] != parent
            or html.unescape(block[3]).encode() != bodies[source][start:end]
        ):
            raise ValueError("Unexpected parent context")
        offset = block.end()
    if offset != len(context):
        raise ValueError("Extra context")
    return list(selected)


CONTEXT = re.compile(
    r'<memory_block tier="long_term" doc_id="[^"]+" passage_id="([^"]+)" '
    r'score="[^"]+" parent_id="([^"]+)" [^>]*>([^<]*)</memory_block>\n'
)


def stages(result, intent, kinds, children):
    """Recover both ordered routes and check the actual cutoffs with numeric ties."""
    checked = validate_trace(result, kinds, intent["metadata"], "control")
    trace = result["trace"]
    if (
        result.get("trial") != "control"
        or checked.get("filter_leak")
        or trace.keys() != set(result["pool"])
    ):
        raise ValueError("Unexpected control trace")
    routes = {}
    fusion = Counter()
    for route, field in (("bm25", "lexical_rank"), ("vector", "vector_rank")):
        ranks = sorted(
            (t[field], key) for key, t in trace.items() if t[field] is not None
        )
        if len(ranks) > 50 or any(
            type(rank) is not int or rank != i for i, (rank, _) in enumerate(ranks, 1)
        ):
            raise ValueError("Invalid route ranks")
        routes[route] = [key for rank, key in ranks]
        for rank, key in ranks:
            fusion[key] += 1 / (60 + rank)
    scope = intent["metadata"].get("kind")
    available = sum(k == scope for k in kinds.values()) if scope else len(kinds)
    if any(
        not math.isclose(trace[key]["fusion_score"], score, rel_tol=1e-12)
        for key, score in fusion.items()
    ):
        raise ValueError("RRF score mismatch")
    if len(routes["vector"]) != min(available, 50) or fusion.keys() != trace.keys():
        raise ValueError("Incomplete candidate union")

    def order(key):
        source, position = key.rsplit(":", 1)
        return source, int(position)

    ranked = sorted(fusion, key=lambda key: (-fusion[key], order(key)))[:50]
    scores = {
        key: t["rerank_score"]
        for key, t in trace.items()
        if t["rerank_score"] is not None
    }
    if (
        scores.keys() != set(ranked)
        or scores.keys() != set(result["ranked"])
        or not all(math.isfinite(s) for s in scores.values())
        or sorted(scores, key=lambda key: (-scores[key], order(key)))[:5]
        != result["hits"]
        or result["input_bytes"]
        != len(intent["query"].encode())
        + sum(children[k].end - children[k].start for k in ranked)
    ):
        raise ValueError("Invalid fusion or rerank cutoff")
    return dict(**routes, union=result["pool"], rrf=ranked, jina=result["hits"])


def map_blocks(coordinates, children, parents):
    """Clip actual chunk ranges to each occurrence, including unlabelled blocks."""
    mapping = [dict(block) for block in coordinates]
    by_source = defaultdict(list)
    for block in mapping:
        if "skip" not in block:
            block.update(children={}, contexts={})
            by_source[block["source"]].append(block)

    for field, chunks in (("children", children), ("contexts", parents)):
        for key, (source, start, end) in chunks.items():
            blocks = by_source[source]
            # Submitted blocks are disjoint and ordered. Seek to the first
            # intersecting occurrence even on pages with thousands of bullets.
            i = bisect_right(blocks, start, key=lambda b: b["end"])
            while i < len(blocks) and blocks[i]["start"] < end:
                block = blocks[i]
                block[field][key] = (max(start, block["start"]), min(end, block["end"]))
                i += 1
    return mapping


def coverage(block, selected, *, context=False):
    """Union selected fragments before counting covered bytes, ignoring overlap."""
    if "skip" in block:
        return "missing"
    ranges = block["contexts" if context else "children"]
    cursor = block["start"]
    covered = 0
    for start, end in sorted(ranges[key] for key in selected if key in ranges):
        covered += max(0, end - max(start, cursor))
        cursor = max(cursor, end)
    if covered == block["end"] - block["start"]:
        return "full"
    return "partial" if covered else "missing"


def summarize(facts):
    """Use one denominator per required occurrence, including unindexed evidence."""
    totals = {}
    for stage in STAGES:
        counts = Counter(f[stage] for f in facts)
        totals[stage] = {
            **{kind: counts[kind] for kind in ("full", "partial", "missing")},
            "recall": round(counts["full"] / len(facts), 5) if facts else None,
        }
    for before, after in (("union", "rrf"), ("rrf", "jina"), ("jina", "context")):
        totals[after]["lost"] = sum(
            f[before] == "full" and f[after] != "full" for f in facts
        )
        totals[after]["gained"] = sum(
            f[before] != "full" and f[after] == "full" for f in facts
        )
    for route, other in (("bm25", "vector"), ("vector", "bm25")):
        totals[route]["unique"] = sum(
            f[route] == "full" and f[other] != "full" for f in facts
        )
    totals["union"]["lost"] = len(facts) - totals["union"]["full"]
    totals["union"]["combined"] = sum(
        f["union"] == "full" and f["bm25"] != "full" and f["vector"] != "full"
        for f in facts
    )
    return totals


def coverage_report(arm, docs, coordinates, setup, layout, inputs, results, selection):
    """Resolve the answer key only after checking run and corpus identity."""
    if (
        setup["chunking"] != arm
        or setup["defaults"] != DEFAULTS
        or setup["document_calls"] != len(docs)
        or setup["warm_embed"] != 1
        or setup["warm_rerank"] != 1
    ):
        raise ValueError("Chunking setup mismatch")
    verify_sequence(inputs, results, selection)
    children, parents, owners, kinds = index_layout(docs, layout, tree=arm == "tree")
    bodies = {d["source_id"]: d["content"].encode() for d in docs}
    mapping = map_blocks(coordinates, children, parents)
    blocks = {b["id"]: b for b in mapping if "id" in b}
    rows = []
    for (intent, label), result in zip(inputs, results, strict=True):
        selected = stages(result, intent, kinds, children)
        selected["context"] = context_parents(result, owners, parents, bodies)
        facts = {
            gold: {
                stage: coverage(blocks[gold], keys, context=stage == "context")
                for stage, keys in selected.items()
            }
            for gold in label["gold"]
        }
        rows.append(
            {"ordinal": result["ordinal"], "selected": selected, "facts": facts}
        )
    facts = [f for row in rows for f in row["facts"].values()]
    return (
        {
            "chunking": arm,
            "model": setup["model"],
            "query_costs": {
                k: sum(result[k] for result in results)
                for k in ("input_bytes", "embed", "rerank")
            },
            "documents": len(docs),
            "parents": len(parents),
            "children": len(children),
            "skipped": Counter(b["skip"] for b in coordinates if "skip" in b),
            "questions": len(inputs),
            "positives": sum(bool(row["facts"]) for row in rows),
            "evidence": len(facts),
            "stages": summarize(facts),
        },
        rows,
        mapping,
    )


def compare(baseline, rows):
    """Pair by verified question ordinal and original occurrence, never passage ID."""
    pairs = []
    for old, new in zip(baseline, rows, strict=True):
        new["control"] = old["facts"]
        pairs.extend(
            (before, new["facts"][gold]) for gold, before in old["facts"].items()
        )
    return {
        "original_union_misses": summarize(
            [after for before, after in pairs if before["union"] != "full"]
        ),
        "changes": {
            stage: {
                "gained": sum(
                    before[stage] != "full" and after[stage] == "full"
                    for before, after in pairs
                ),
                "lost": sum(
                    before[stage] == "full" and after[stage] != "full"
                    for before, after in pairs
                ),
            }
            for stage in STAGES
        },
    }
