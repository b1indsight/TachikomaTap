"""Synthetic occurrence, parent expansion and measured replay checks."""

import os
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from corpus import inventory, project
from evaluate import chunk_run, digest, read, save_snapshot
from evidence import (
    STAGES,
    Interval,
    compare,
    context_parents,
    coverage,
    index_layout,
    map_blocks,
    stages,
)


class ChunkingTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        pages = self.root / "pages"
        pages.mkdir()
        (self.root / "journals").mkdir()
        (pages / "A.md").write_text(
            "- # Guide\n  - 📌甲\n  - 乙\n  - ## Second\n    - 📌甲\n"
            f"- {'中🧭' * 2200}\n- <|reserved\n- bad\0text\n"
        )
        (pages / "B.md").write_text(f"- {'长' * 301}")
        self.sources, self.frozen = inventory(self.root)

    def test_matched_bytes_and_long_only_page(self):
        explicit, base = project(self.sources, self.frozen, "spans")
        self.assertEqual(explicit, self.frozen)
        matched, locations = project(self.sources, self.frozen, "recursive-matched")
        self.assertEqual(matched, [dict(explicit[0], spans=[])])
        self.assertEqual(base, locations)
        self.assertEqual(
            [b["skip"] for b in base if "skip" in b],
            ["long", "reserved", "nul", "long"],
        )
        expanded, blocks = project(self.sources, self.frozen, "recursive")
        self.assertEqual(len(expanded), 2)
        self.assertTrue(expanded[0]["content"].endswith("中🧭" * 2200))
        self.assertEqual(expanded[1]["content"], "长" * 301)
        self.assertEqual(
            [b["skip"] for b in blocks if "skip" in b], ["reserved", "nul"]
        )
        self.assertEqual(blocks[1]["end"] - blocks[1]["start"], 7)
        self.assertNotIn("id", blocks[5])
        self.assertTrue(all(not doc["spans"] for doc in expanded))
        self.frozen[0]["spans"][1]["end"] -= 1
        with self.assertRaisesRegex(ValueError, "frozen span"):
            project(self.sources, self.frozen, "recursive")

    def test_occurrence_identity_and_shared_child(self):
        _, rows = project(self.sources, self.frozen, "spans")
        both = Interval("d0000", rows[1]["start"], rows[2]["end"])
        mapping = map_blocks(rows, {"d0000:5": both}, {"p": both})
        # A new child can reuse the ID of the other identical bullet.
        self.assertEqual(
            [coverage(mapping[i], ["d0000:5"]) for i in (1, 2, 4, 5)],
            ["full", "full", "missing", "missing"],
        )
        self.assertEqual(coverage(mapping[4], ["p"], context=True), "missing")

    def test_tree_keeps_lineage_without_indexing_skipped_ancestors(self):
        (self.root / "journals" / "2026_01_02.md").write_text(
            "- 根\n  - 父\n    - <|reserved\n      - 子\n        - [[指南]]\n"
            "- 另一个主题\n  - [[指南]]\n"
        )
        sources, frozen = inventory(self.root)
        docs, rows = project(sources, frozen, "tree")
        expanded, coordinates = project(sources, frozen, "recursive")
        self.assertEqual(rows, coordinates)
        self.assertEqual([dict(d, spans=[]) for d in docs], expanded)
        doc = docs[-1]
        self.assertEqual(doc["metadata"], {"kind": "journals", "date": "2026-01-02"})
        spans = doc["spans"]
        self.assertEqual(spans[3]["heading_path"], "2026_01_02 / 父 / 子")
        self.assertEqual(
            spans[3]["metadata"],
            {
                "line": 5,
                "parent_lines": [1, 2, 3, 4],
                "branch_line": 1,
                "refs": ["指南"],
            },
        )
        self.assertEqual(spans[-1]["metadata"]["branch_line"], 6)
        self.assertNotEqual(spans[-1]["end"], spans[3]["end"])

    def test_tree_descends_only_when_subtree_exceeds_parent_limit(self):
        # The first child subtree fits exactly, including one newline.
        (self.root / "pages" / "A.md").write_text(
            "- 根\n  - 甲\n    - " + "🧭" * 4094 + "\n  - 乙\n    - 末尾\n- 单独\n"
        )
        docs, _ = project(*inventory(self.root), "tree")
        spans = docs[0]["spans"]
        self.assertEqual(
            [s["metadata"]["branch_line"] for s in spans], [1, 2, 2, 4, 4, 6]
        )
        self.assertEqual(spans[2]["end"], len(("根\n甲\n" + "🧭" * 4094).encode()))
        self.assertEqual(spans[2]["heading_path"], "A / 根 / 甲")

    def test_overlapping_utf8_slices_and_actual_context(self):
        doc = {
            "source_id": "s",
            "content": "甲🧭乙&",
            "metadata": {"kind": "pages"},
            "spans": [],
        }
        first = {
            "source_id": "s",
            "position": 1,
            "parent_id": "p",
            "parent_order": 0,
            "revision": "r",
            "heading_path": "Guide",
            "start_byte": 0,
            "end_byte": 7,
            "content": "甲🧭",
            "overlap_prefix_len": 0,
            "joiner": "",
            "suffix": "",
        }
        second = dict(
            first,
            position=2,
            start_byte=3,
            end_byte=11,
            content="🧭乙&",
            overlap_prefix_len=1,
        )
        children, parents, owners, _ = index_layout([doc], [first, second])
        (block,) = map_blocks(
            [{"source": "s", "start": 0, "end": 11}], children, parents
        )
        self.assertEqual(coverage(block, ["s:1", "s:1"]), "partial")
        self.assertEqual(coverage(block, ["s:2", "s:1"]), "full")
        result = {
            "hits": ["s:1"],
            "context": '<memory_block tier="long_term" doc_id="d" passage_id="s:1" score="1" parent_id="p" heading="Guide">甲🧭乙&amp;</memory_block>\n',
        }
        bodies = {"s": doc["content"].encode()}
        selected = context_parents(result, owners, parents, bodies)
        self.assertEqual(coverage(block, selected, context=True), "full")
        result["context"] = result["context"].replace("乙", "")
        with self.assertRaisesRegex(ValueError, "parent context"):
            context_parents(result, owners, parents, bodies)
        for change in (
            {"start_byte": 4},
            {"overlap_prefix_len": 0},
            {"parent_id": "q", "parent_order": 1},
        ):
            with self.assertRaises(ValueError):
                index_layout([doc], [first, dict(second, **change)])

    def test_route_validation_before_coverage(self):
        trace = {
            "lexical_rank": 1,
            "vector_rank": 1,
            "fusion_score": 2 / 61,
            "rerank_score": 1,
        }
        result = {
            "trial": "control",
            "ms": 1,
            "embed": 1,
            "rerank": 1,
            "input_bytes": 4,
            "pool": ["s:1"],
            "ranked": ["s:1"],
            "hits": ["s:1"],
            "trace": {"s:1": trace},
        }
        args = (
            {"query": "Q", "metadata": {}},
            {"s:1": "pages"},
            {"s:1": Interval("s", 0, 3)},
        )
        self.assertEqual(stages(result, *args)["bm25"], ["s:1"])
        empty = dict(result, hits=[], evidence_status="insufficient")
        self.assertEqual(stages(empty, *args, minimum=1.1)["jina"], [])
        with self.assertRaises(ValueError):
            stages(empty, *args, minimum=1.0)
        for change in (
            {"lexical_rank": 2},
            {"vector_rank": None},
            {"fusion_score": 1},
            {"rerank_score": None},
        ):
            with self.assertRaises(ValueError):
                stages(dict(result, trace={"s:1": dict(trace, **change)}), *args)

    def test_same_union_total_can_hide_different_misses(self):
        missing = dict.fromkeys(STAGES, "missing")
        recovered = dict.fromkeys(STAGES, "full")
        recovered.update(bm25="partial", vector="partial", jina="partial")
        old = [{"facts": {"a": missing, "b": recovered}}]
        new = [{"facts": {"a": recovered, "b": missing}}]
        paired = compare(old, new)
        self.assertEqual(paired["changes"]["union"], {"gained": 1, "lost": 1})
        rescued = paired["original_union_misses"]
        self.assertEqual(rescued["union"]["combined"], 1)
        self.assertEqual(rescued["jina"]["lost"], 1)
        self.assertEqual(rescued["context"]["gained"], 1)

    def measured_inputs(self):
        intent = {"query": "Guide", "metadata": {}}
        label = {"gold": ["d0000:2", "d0000:3"], "scene": "cross_block", "split": "dev"}
        # The journal scope has no children. Its skipped rerank must not
        # inherit input bytes from the preceding populated page query.
        cases = [
            (intent, label),
            (
                {"query": "Diary", "metadata": {"kind": "journals"}},
                {"gold": [], "scene": "no_answer", "split": "dev"},
            ),
        ]
        save_snapshot(self.root, self.sources, self.frozen, cases, True, 1)
        snapshot = digest(self.root / "manifest.json")
        args = Namespace(
            command="run",
            snapshot=self.root,
            split="dev",
            trial="control",
            min_rerank_score=None,
            models=Path(os.environ["LOGSEQ_TEST_MODELS"]),
        )
        directory = self.root / "run"
        directory.mkdir()
        return args, directory, self.sources, cases, snapshot

    @unittest.skipUnless(
        os.getenv("LOGSEQ_TEST_MODELS"), "requires built worker and offline models"
    )
    def test_tree_stored_layout_and_replay(self):
        inputs = (*self.measured_inputs(), "tree")
        args, directory = inputs[:2]
        args.min_rerank_score = 0.335
        measured = chunk_run(*inputs)
        empty = read(directory / "results.jsonl")[1]
        self.assertEqual(empty["evidence_status"], "insufficient")
        self.assertEqual((empty["trace"], empty["context"]), ({}, ""))
        self.assertEqual(
            (empty["embed"], empty["rerank"], empty["input_bytes"]), (1, 0, 0)
        )
        _, _, mapping = measured
        self.assertTrue(
            mapping[1]["children"].keys().isdisjoint(mapping[2]["children"])
        )
        self.assertEqual(mapping[1]["contexts"].keys(), mapping[2]["contexts"].keys())
        # The indented Markdown heading belongs to the same Logseq root.
        self.assertEqual(mapping[1]["contexts"].keys(), mapping[4]["contexts"].keys())
        self.assertTrue(
            mapping[1]["contexts"].keys().isdisjoint(mapping[5]["contexts"])
        )
        self.assertGreater(len(mapping[5]["contexts"]), 1)
        self.assertEqual(coverage(mapping[5], mapping[5]["children"]), "full")
        layout = read(directory / "layout.jsonl")
        self.assertEqual([r["overlap_prefix_len"] for r in layout[:5]], [0] * 5)
        self.assertEqual(max(r["overlap_prefix_len"] for r in layout), 64)
        self.assertEqual(layout[1]["heading_path"], "A / # Guide")
        self.assertEqual(layout[1]["metadata"]["parent_lines"], [1])
        args.command = "replay"
        self.assertEqual(chunk_run(*inputs), measured)
        layout[1]["metadata"]["line"] = 999
        with self.assertRaisesRegex(ValueError, "Outline node mismatch"):
            index_layout(read(directory / "documents.jsonl"), layout, tree=True)

    @unittest.skipUnless(
        os.getenv("LOGSEQ_TEST_MODELS"), "requires built worker and offline models"
    )
    def test_production_split_and_bound_replay(self):
        inputs = self.measured_inputs()
        args, directory = inputs[:2]
        measured = chunk_run(*inputs, "recursive")
        summary, _, mapping = measured
        self.assertEqual(summary["evidence"], 2)
        self.assertEqual(mapping[1]["children"].keys(), mapping[2]["children"].keys())
        self.assertTrue(
            mapping[1]["children"].keys().isdisjoint(mapping[4]["children"])
        )
        self.assertGreater(len(mapping[5]["contexts"]), 1)
        self.assertEqual(coverage(mapping[5], mapping[5]["children"]), "full")
        layout = read(directory / "layout.jsonl")
        self.assertIn("A / Guide / Second", {r["heading_path"] for r in layout})
        self.assertEqual(max(r["overlap_prefix_len"] for r in layout), 64)
        self.assertEqual(read(directory / "intents.jsonl"), [q for q, _ in inputs[3]])
        args.command = "replay"
        self.assertEqual(chunk_run(*inputs, "recursive"), measured)
        with self.assertRaisesRegex(ValueError, "Changed chunking"):
            chunk_run(*inputs, "recursive-matched")
        args.split = "all"
        with self.assertRaisesRegex(ValueError, "Changed chunking"):
            chunk_run(*inputs, "recursive")
        args.split = "dev"
        (directory / "layout.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Changed chunking"):
            chunk_run(*inputs, "recursive")
