"""Offline contract tests. Only generated and committed synthetic data is used."""

import json
import tempfile
import unittest
from pathlib import Path

from cases import proposals, revise_decisions, select, validate
from corpus import blocks, markdown
from evaluate import freeze, load, read, revise, selection_id
from score import aggregate, report, score


class SnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_exclude_links_hidden_files_and_non_markdown(self):
        pages = self.root / "pages"
        pages.mkdir()
        journals = self.root / "journals"
        journals.mkdir()
        (pages / "visible.md").write_text("- Visible")
        (pages / ".hidden.md").write_text("- Hidden")
        (pages / "image.png").write_text("ignored")
        (journals / "alias.md").symlink_to(pages / "visible.md")
        self.assertEqual(list(markdown(self.root)), [("pages", "visible", "- Visible")])
        journals.rename(self.root / "old")
        journals.symlink_to(self.root / "old")
        with self.assertRaises(OSError):
            list(markdown(self.root))

    def test_frozen_spans_and_separate_intents(self):
        freeze(self.root, True, 12)
        document = read(self.root / "documents.jsonl")[0]
        first, second = document["spans"][:2]
        self.assertEqual(first["metadata"]["refs"], ["气象站"])
        self.assertIn("海风观测", second["heading_path"])
        body = document["content"].encode()[first["end"] + 1 : second["end"]].decode()
        self.assertTrue(body.startswith("Quartz7"))
        _, _, dev = load(self.root, "dev")
        self.assertEqual(len(dev), 6)
        self.assertTrue(all(set(q) == {"query", "metadata"} for q, _ in dev))
        self.assertEqual(len(load(self.root, "holdout")[2]), 2)
        (self.root / "labels.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Changed snapshot"):
            load(self.root, "dev")

    def test_revision_keeps_v1_intact_and_requires_matching_version(self):
        # The public fixture has no automatic decisions. Every split must survive.
        freeze(self.root, True, 12)
        manifest = self.root / "manifest.json"
        manifest.write_text(
            json.dumps({**json.loads(manifest.read_text()), "version": 1})
        )
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        revised = self.root / "v2"
        revised.mkdir()
        revise(revised, self.root)
        for name, data in before.items():
            self.assertEqual((self.root / name).read_bytes(), data)
            if name != "manifest.json":
                self.assertEqual((revised / name).read_bytes(), data)
        with self.assertRaises(ValueError):
            load(self.root, "all")
        with self.assertRaises(ValueError):
            load(revised, "all", version=1)
        self.assertEqual(len(load(revised, "all")[2]), 8)

    def test_template_selection_preserves_source_isolation(self):
        sources = []
        for i in range(6):
            rows = blocks(f"- Beacon{i} 在低温时启动失败，设备需要重新预热。")
            # Distinct bodies avoid the near-copy guard except for the final pair.
            rows[0]["text"] += (
                "河岸巡逻",
                "气压记录",
                "橙色柜子",
                "照明设备",
                "机械按键",
                "机械按键",
            )[i] * 2
            rows[0]["id"] = f"s{i}:1"
            sources.append(
                {
                    "title": str(i),
                    "source": str(i),
                    "kind": "pages",
                    "date": None,
                    "blocks": rows,
                }
            )
        cases = select(sources, 12)
        self.assertEqual(cases, select(sources, 12))
        validate(sources, cases)
        self.assertEqual({key["split"] for _, key in cases}, {"dev", "holdout"})
        self.assertTrue(
            all(
                key["scene"] == "semantic" and "失败" not in q["query"]
                for q, key in cases
            )
        )
        self.assertLess(len(cases), len(sources))

    def test_decision_does_not_skip_an_indexed_short_mention(self):
        def decisions(rows):
            return [
                gold
                for scene, _, gold, _ in proposals("Beacon", rows, None)
                if scene == "decision"
            ]

        rows = [
            {
                "source": str(i),
                "id": str(i),
                "kind": "journals",
                "date": f"2025-01-0{i}",
                "text": text,
            }
            for i, text in enumerate(
                (
                    "用 Beacon 观察海面方向并统计浮标位置。",
                    "Beacon 复查",
                    "决定用 Beacon 重新记录每天观测到的风速。",
                ),
                1,
            )
        ]
        self.assertEqual(decisions([rows[0], rows[2]]), [["1", "3"]])
        self.assertEqual(decisions(rows), [])
        self.assertEqual(decisions([rows[0], dict(rows[1], date=None), rows[2]]), [])
        sources = [
            {
                "kind": "journals",
                "date": r["date"],
                "source": r["source"],
                "blocks": [r],
            }
            for r in rows
        ]
        stale = (
            {"query": "when?"},
            {"scene": "decision", "anchor": "beacon", "gold": ["1", "3"]},
        )
        unaffected = ({"query": "where?"}, {"scene": "exact", "split": "holdout"})
        self.assertEqual(revise_decisions(sources, [stale, unaffected]), [unaffected])
        self.assertEqual(
            revise_decisions(sources[::2], [stale, unaffected]), [stale, unaffected]
        )
        # Even a block outside the index can establish an intervening date.
        del rows[1]["id"]
        self.assertEqual(decisions(rows), [])
        self.assertEqual(revise_decisions(sources, [stale]), [])
        rows[1]["id"] = "2"
        # A skipped final mention also invalidates the forward-looking wording.
        rows[0]["text"], rows[1]["text"], rows[2]["text"] = (
            rows[2]["text"],
            rows[0]["text"],
            rows[1]["text"],
        )
        self.assertEqual(decisions(rows), [])

    def test_same_day_requires_explicit_order_or_abstention(self):
        def decisions(rows):
            return [
                (intent, gold)
                for scene, intent, gold, _ in proposals("Beacon", rows, None)
                if scene == "decision"
            ]

        prior = {
            "source": "p",
            "kind": "journals",
            "date": "2025-01-01",
            "line": 1,
            "text": "用 Beacon 观察海面方向并统计浮标位置。",
            "id": "p:1",
        }
        first = {
            "source": "d",
            "kind": "journals",
            "date": "2025-01-02",
            "line": 2,
            "text": "决定用 Beacon 重新记录每天观测到的风速。",
            "id": "d:1",
        }
        last = dict(
            first, line=5, id="d:2", text="计划用 Beacon 替换损坏的设备并校准。"
        )
        ((intent, gold),) = decisions([prior, first, last])
        self.assertEqual(gold, ["p:1", "d:2"])
        self.assertIn("最后", intent["query"])
        self.assertEqual(decisions([prior, first, dict(last, source="other")]), [])
        self.assertEqual(decisions([prior, first, dict(last, line=2)]), [])
        self.assertEqual(decisions([prior, first, dict(last, text="决定 Beacon.")]), [])

    def test_fenced_bullets_are_not_children(self):
        rows = blocks("- Parent\n  - Child\n    ~~~\n    - example\n    ~~~\n- Next")
        self.assertEqual([r["parents"] for r in rows], [[], [0], []])
        self.assertIn("- example", rows[1]["text"])


class ScoreTest(unittest.TestCase):
    def test_replay_rejects_detached_or_incomplete_rows(self):
        ids = [str(i) for i in range(6)]
        sources = [{"kind": "pages", "blocks": [{"id": i} for i in ids]}]
        inputs = [
            (
                {"query": q, "metadata": {}},
                {"scene": "exact", "split": "dev", "gold": [str(n)]},
            )
            for n, q in enumerate(("wind", "rain"))
        ]
        a, b = [
            {
                "intent": intent,
                "ordinal": n,
                "selection": "frozen-dev",
                "pool_count": len(ids),
                "pool": ids,
                "ranked": ids,
                "hits": ids[:5],
                "ms": 1,
                "embed": 1,
                "rerank": 1,
            }
            for n, (intent, _) in enumerate(inputs)
        ]
        self.assertEqual(
            report(sources, inputs, [a, b], selection="frozen-dev")["dev"]["all"]["n"],
            2,
        )
        for rows in (
            [b, a],
            [a, a],
            [a],
            [a, b, b],
            [dict(a, intent=b["intent"]), b],
            [dict(a, ordinal=1), b],
            [dict(a, selection="frozen-all"), b],
            [dict(a, selection="other-dev"), b],
            [dict(a, hits=[*ids[:4], "missing"]), b],
            [dict(a, ranked=[*ids[:5], "missing"]), b],
            [dict(a, ranked=ids[:5]), b],
            [dict(a, pool=ids[:5], ranked=ids[:5], pool_count=5), b],
            [dict(a, hits=ids[:4]), b],
            [dict(a, hits=ids[:4] + ["0"]), b],
            [dict(a, pool=ids[:5], ranked=ids[:5]), b],
            [dict(a, ranked=ids[:5] + ["0"]), b],
            [dict(a, pool=ids + ["0"], pool_count=7), b],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                report(sources, inputs, rows, selection="frozen-dev")

    def test_replay_requires_exact_evidence_prefix(self):
        # A truncated result file can look like abstention. Rebuild the
        # expected prefix including equal scores and numeric position ties.
        ids = ["s:2", "s:10", "s:3"]
        kinds = dict.fromkeys(ids, "pages")
        trace = {
            key: {"rerank_score": value}
            for key, value in zip(ids, (0.4, 0.4, 0.39), strict=True)
        }
        result = {
            "pool": ids,
            "ranked": ids,
            "hits": ids[:2],
            "trace": trace,
            "evidence_status": "accepted",
            "ms": 2,
            "embed": 1,
            "rerank": 1,
        }
        label = {"gold": ids[:2], "scene": "cross_block"}
        row = score(label, result, kinds, {}, minimum=0.4)
        self.assertEqual(row["complete"], 1)
        empty = dict(result, hits=[], evidence_status="insufficient")
        row = score(label, empty, kinds, {}, minimum=0.5)
        self.assertEqual(
            (row["false_refusal"], row["hit"], row["recall"], row["complete"]),
            (1, 0, 0, 0),
        )
        self.assertEqual(
            score({"gold": []}, empty, kinds, {}, minimum=0.5)["false_positive"], 0
        )
        for invalid in (
            empty,
            dict(result, hits=ids),
            dict(result, hits=ids[:1]),
            dict(result, hits=ids[1::-1]),
            dict(result, hits=ids[:1] * 2),
            dict(result, evidence_status="unavailable"),
            dict(result, trace={}),
            dict(result, ranked=ids[:2]),
            dict(result, trace={**trace, "s:3": {"rerank_score": float("nan")}}),
        ):
            with self.assertRaises(ValueError):
                score(label, invalid, kinds, {}, minimum=0.4)
        self.assertNotEqual(
            selection_id("s", "dev", None, 0.0), selection_id("s", "dev", None)
        )

    def test_empty_filtered_pool_requires_empty_scope_and_no_rerank(self):
        # A graph with only pages can still be asked a journals-only question.
        # An empty trace in a populated scope would hide lost dense candidates.
        sources = [{"kind": "pages", "blocks": [{"id": "s:1"}]}]
        intent = {"query": "Diary", "metadata": {"kind": "journals"}}
        label = {"scene": "no_answer", "gold": [], "split": "dev"}
        row = {
            "intent": intent,
            "ordinal": 0,
            "selection": "dev",
            "trial": "control",
            "pool_count": 0,
            "pool": [],
            "ranked": [],
            "hits": [],
            "trace": {},
            "evidence_status": "insufficient",
            "ms": 1,
            "embed": 1,
            "rerank": 0,
            "input_bytes": 0,
        }

        def replay(candidate):
            return report(
                sources,
                [(intent, label)],
                [candidate],
                selection="dev",
                trial="control",
                minimum=0.335,
            )

        self.assertEqual(replay(row)["dev"]["all"]["false_positive"], 0)
        for invalid in (
            dict(row, rerank=1),
            dict(row, input_bytes=200),
            dict(row, embed=0),
            dict(row, evidence_status="accepted"),
            dict(row, hits=["s:1"]),
            dict(row, ranked=["s:1"]),
        ):
            with self.assertRaises(ValueError):
                replay(invalid)
        sources[0]["kind"] = "journals"
        with self.assertRaises(ValueError):
            replay(row)

    def test_expanded_pool_keeps_cutoffs_and_replay_boundaries(self):
        # At depth 100 the union may exceed 100 but only 50 children reach Jina.
        ids = [str(i) for i in range(151)]
        sources = [{"kind": "pages", "blocks": [{"id": i} for i in ids]}]
        intent = {"query": "sensor", "metadata": {}}
        label = {"scene": "cross_block", "split": "dev", "gold": ["0", "120"]}
        selection = selection_id("snapshot", "dev", "depth100")
        row = {
            "intent": intent,
            "ordinal": 0,
            "selection": selection,
            "trial": "depth100",
            "pool_count": 150,
            "pool": ids[:150],
            "ranked": ids[:50],
            "hits": ids[:5],
            "embed": 1,
            "rerank": 1,
            "input_bytes": 2048,
            "ms": 12,
        }

        def replay(candidate, trial="depth100", control=None):
            return report(
                sources,
                [(intent, label)],
                [candidate],
                trial=trial,
                control=control,
                selection=selection_id("snapshot", "dev", trial),
            )

        binding = selection_id("snapshot", "dev", "control")
        baseline = dict(
            row,
            trial="control",
            selection=binding,
            pool=ids[:80],
            pool_count=80,
            hits=ids[1:6],
        )
        stats = replay(row, control=([baseline], binding))["dev"]["all"]
        self.assertEqual((stats["wins"], stats["losses"]), (1, 0))
        with self.assertRaises(ValueError):
            replay(row, control=([baseline], "wrong-split"))
        self.assertEqual(
            (stats["pool"], stats["ranked"], stats["input_bytes"]), (150, 50, 2048)
        )
        self.assertEqual(
            (stats["missed_union"], stats["missed_fusion"], stats["missed_top5"]),
            (0, 1, 0),
        )
        for change in [
            {"trial": "control"},
            {"selection": selection_id("snapshot", "holdout", "depth100")},
            {"selection": selection_id("snapshot", "dev", "control")},
            {"pool_count": 99, "pool": ids[:99]},
            {"ranked": ids[:51]},
            {"rerank": 2},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                replay(row | change)
        for trial in ("control", None):
            with self.assertRaises(ValueError):
                replay(
                    dict(
                        row,
                        trial=trial,
                        selection=selection_id("snapshot", "dev", trial),
                    ),
                    trial,
                )

    def test_legacy_rows_require_explicit_compatibility(self):
        ids = ["a"]
        sources = [{"kind": "pages", "blocks": [{"id": "a"}]}]
        inputs = [
            (
                {"query": "wind", "metadata": {}},
                {"scene": "exact", "split": "dev", "gold": ids},
            )
        ]
        rows = [
            {"pool": ids, "ranked": ids, "hits": ids, "ms": 1, "embed": 1, "rerank": 1}
        ]
        with self.assertRaises(ValueError):
            report(sources, inputs, rows, selection="frozen-dev")
        with self.assertRaises(ValueError):
            report(sources, inputs, [dict(rows[0], ordinal=0)], selection=None)
        self.assertEqual(
            report(sources, inputs, rows, selection=None)["dev"]["all"]["n"], 1
        )

    def test_partial_facts_and_pool_cutoff(self):
        # Fusion drops one gold passage only when the union exceeds 50.
        ranked = ["c", "a", *(str(i) for i in range(48))]
        result = {
            "hits": ranked[:5],
            "pool": [*ranked, "b"],
            "ranked": ranked,
            "ms": 20,
            "embed": 1,
            "rerank": 1,
        }
        kinds = dict.fromkeys(result["pool"], "pages")
        kinds["c"] = "journals"
        row = score(
            {"scene": "cross_page", "gold": ["a", "b"]},
            result,
            kinds,
            {"kind": "pages"},
        )
        self.assertEqual((row["union_recall"], row["candidate_recall"]), (1, 0.5))
        self.assertEqual((row["hit"], row["complete"], row["filter_leak"]), (1, 0, 1))
        self.assertEqual((row["recall"], row["mrr"]), (0.5, 0.5))
        self.assertAlmostEqual(row["ndcg"], 0.3868528072)
        negative = score({"scene": "no_answer", "gold": []}, result, kinds, {})
        summary = aggregate([row, negative])
        self.assertEqual(
            (summary["positive"], summary["hit"], summary["false_positive"]), (1, 1, 1)
        )

    def test_expired_and_current_can_coexist(self):
        result = {
            "hits": ["a", "b"],
            "pool": ["a", "b"],
            "ranked": ["a", "b"],
            "ms": 15,
            "embed": 1,
            "rerank": 1,
        }
        label = {"scene": "update", "gold": ["b"], "old": ["a"], "split": "dev"}
        row = score(label, result, {"a": "journals", "b": "journals"}, {})
        self.assertEqual((row["latest"], row["expired"]), (1, 1))
        with self.assertRaises(ValueError):
            report([], [({"metadata": {}}, label)], [], selection="frozen-dev")
