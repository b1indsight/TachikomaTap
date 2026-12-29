"""Regression tests for prepared requests at the evaluation boundary."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import benchmark


class CorpusTest(unittest.TestCase):
    def test_same_counts_do_not_prove_integrity(self):
        # A repeated save overwrites the same section but still increments job totals.
        section = {
            "source_id": "play:1",
            "title": "Play",
            "content": "One.\nTwo.",
            "metadata": {},
            "spans": [
                {
                    "end": 4,
                    "heading_path": "A",
                    "metadata": {"first_line": 1, "last_line": 1},
                },
                {
                    "end": 9,
                    "heading_path": "B",
                    "metadata": {"first_line": 2, "last_line": 2},
                },
            ],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("benchmark.corpus", return_value=[section]):
                for rows in (
                    [],
                    [section, section],
                    [dict(section, content="One.\nTwo")],
                    [dict(section, spans=section["spans"][:1])],
                    [dict(section, spans=list(reversed(section["spans"])))],
                    [dict(section, title="Other")],
                ):
                    with self.subTest(rows=rows), self.assertRaises(ValueError):
                        (root / "sections.jsonl").write_text(
                            "".join(json.dumps(row) + "\n" for row in rows)
                        )
                        benchmark.verified_sections(root)

    def test_witness_and_sentence_must_match_their_own_ranges(self):
        speech = {
            "passage_id": "p:1:1",
            "content": "First.\nSecond.",
            "metadata": {"first_line": 21, "last_line": 22},
        }
        speeches = {"p:1:1": speech}
        witness = {
            "question_number": "1",
            "fact": "1",
            "passage_id": "p:1:1",
            "first_line": "22",
            "last_line": "22",
            "text": "Second.",
        }
        for change in ({"last_line": "23"}, {"first_line": "21"}, {"text": "First."}):
            with (
                patch("benchmark.rows", return_value=[witness | change]),
                self.assertRaisesRegex(ValueError, "Invalid witness"),
            ):
                benchmark.evidence_by_fact(speeches)
        # The second sentence supports the claim but is never the cited extract.
        extract = dict(witness, sentence="Second.", relevant="1")
        with (
            patch("benchmark.rows", return_value=[extract]),
            self.assertRaisesRegex(ValueError, "Invalid extract"),
        ):
            benchmark.extract_judgments(speeches)
