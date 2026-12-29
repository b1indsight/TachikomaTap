"""Regression cases for the published benchmark archive."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from benchmark import rows
from replay import check_archive, replay
from score import revisions


class ReplayTest(unittest.TestCase):
    def setUp(self):
        report = (
            Path(__file__).resolve().parents[5]
            / "docs/feature-walkthroughs/shakespeare"
        )
        self.original = (report / "summary.json").read_text()

    def test_latency_percentiles_cannot_decrease(self):
        hashes = revisions()
        for kind in (None, "cross"):
            archive = json.loads(self.original)
            route = archive["summary"]["vector"]
            group = route["by_type"][kind] if kind else route["overall"]
            group["p95_ms"] = group["p50_ms"]
            check_archive(archive, hashes)
            group["p95_ms"] /= 2
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                check_archive(archive, hashes)

    def test_missing_summary_fields_fail_before_fetching_xml(self):
        # Iterating just the keys supplied by the archive skipped missing checks.
        with TemporaryDirectory() as directory, patch("replay.corpus") as corpus:
            root = Path(directory)
            for path in (
                ("revisions", "questions.tsv"),
                ("models",),
                ("summary", "vector", "by_type", "cross"),
                ("summary", "hybrid", "overall", "p95_ms"),
                ("summary", "decomposed", "context_at_5", "median_bytes"),
            ):
                summary = json.loads(self.original)
                target = summary
                for field in path[:-1]:
                    target = target[field]
                del target[path[-1]]
                (root / "summary.json").write_text(json.dumps(summary))
                with self.subTest(path=path), self.assertRaises(ValueError):
                    replay(root)
            corpus.assert_not_called()

    def test_opening_must_convey_the_requested_relationship(self):
        # The cry mentions sleep or a horse before the actual answer begins.
        labels = {
            (r["question_number"], r["passage_id"]): r["relevant"]
            for r in rows("extracts.tsv")
        }
        self.assertEqual(labels["149", "macbeth:9:20"], "0")
        self.assertEqual(labels["149", "macbeth:9:22"], "1")
        self.assertEqual(labels["158", "rich_iii:24:2"], "0")
