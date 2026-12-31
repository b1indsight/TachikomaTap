"""Offline contract tests. Only generated and committed synthetic data is used."""

import tempfile
import unittest
from pathlib import Path

from cases import proposals, revise_decisions, select, validate
from corpus import blocks, markdown
from evaluate import freeze, load, read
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
        sources = [{"date": r["date"], "blocks": [r]} for r in rows]
        stale = (
            {"query": "when?"},
            {"scene": "decision", "anchor": "beacon", "gold": ["1", "3"]},
        )
        unaffected = ({"query": "where?"}, {"scene": "exact", "split": "holdout"})
        self.assertEqual(revise_decisions(sources, [stale, unaffected]), [unaffected])
        self.assertEqual(
            revise_decisions(sources[::2], [stale, unaffected]), [stale, unaffected]
        )
        # A skipped final mention also invalidates the forward-looking wording.
        rows[0]["text"], rows[1]["text"], rows[2]["text"] = (
            rows[2]["text"],
            rows[0]["text"],
            rows[1]["text"],
        )
        self.assertEqual(decisions(rows), [])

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
        self.assertEqual(report(sources, inputs, [a, b])["dev"]["all"]["n"], 2)
        for rows in (
            [b, a],
            [a, a],
            [a],
            [a, b, b],
            [dict(a, intent=b["intent"]), b],
            [dict(a, ordinal=1), b],
            [dict(a, ranked=ids[:5]), b],
            [dict(a, pool=ids[:5], ranked=ids[:5], pool_count=5), b],
            [dict(a, hits=ids[:4]), b],
            [dict(a, hits=ids[:4] + ["0"]), b],
            [dict(a, pool=ids[:5], ranked=ids[:5]), b],
            [dict(a, ranked=ids[:5] + ["0"]), b],
            [dict(a, pool=ids + ["0"], pool_count=7), b],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                report(sources, inputs, rows)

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
            report(sources, inputs, rows)
        self.assertEqual(
            report(sources, inputs, rows, legacy_v1=True)["dev"]["all"]["n"], 1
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
            report([], [({"metadata": {}}, label)], [])
