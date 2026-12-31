"""Offline contract tests. Only generated and committed synthetic data is used."""

import tempfile
import unittest
from pathlib import Path

from cases import select, validate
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
        dev = load(self.root, "dev")
        self.assertEqual(len(dev), 6)
        self.assertTrue(all(set(q) == {"query", "metadata"} for q, _ in dev))
        self.assertEqual(len(load(self.root, "holdout")), 2)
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

    def test_fenced_bullets_are_not_children(self):
        rows = blocks("- Parent\n  - Child\n    ~~~\n    - example\n    ~~~\n- Next")
        self.assertEqual([r["parents"] for r in rows], [[], [0], []])
        self.assertIn("- example", rows[1]["text"])


class ScoreTest(unittest.TestCase):
    def test_partial_facts_and_pool_cutoff(self):
        result = {
            "hits": ["c", "a"],
            "pool": ["a", "b", "c"],
            "ranked": ["a", "c"],
            "ms": 20,
            "embed": 1,
            "rerank": 1,
        }
        kinds = {"a": "pages", "b": "pages", "c": "journals"}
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
