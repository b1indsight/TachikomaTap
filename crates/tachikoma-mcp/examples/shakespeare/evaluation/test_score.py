"""Hand-ranked reference cases for the offline scorer."""

import json
import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from score import check_context, check_hits, context_bytes, evaluate, score, score_hits


def speech(key):
    return {
        "passage_id": key,
        "source": key.split(":")[0],
        "content": f"{key}.\nMore.",
        "metadata": {"first_line": 8, "last_line": 9},
    }


def witness(key):
    return {"passage_id": key, "first_line": 9, "last_line": 9, "text": "More."}


def judgment(key):
    return {"text": f"{key}.", "relevant": True}


def context_hit(key, score):
    return {
        "tier": "long_term",
        "source": "s",
        "doc_id": "d",
        "passage_id": key,
        "score": score,
    }


class EvaluationTest(unittest.TestCase):
    def test_context_requires_full_parent_once_with_best_citation(self):
        # Two scored children from one scene should yield one complete parent.
        hits = [context_hit("s:2", 1.0), context_hit("s:1", 0.5)]
        parents = {"s": ("Play", "first\nsecond")}
        context = (
            '<memory_block tier="long_term" doc_id="d" passage_id="s:2" '
            'score="1" heading="Play" source="s">first\nsecond</memory_block>'
        )
        self.assertEqual(check_context(hits, context, parents), len(context.encode()))
        for invalid in (
            context * 2,
            "extra" + context,
            context + "extra",
            context.replace("first\n", ""),
            context.replace("s:2", "s:1"),
        ):
            with self.assertRaises(ValueError):
                check_context(hits, invalid, parents)

        for change in ({"tier": "short_term"}, {"doc_id": "other"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_context([hits[0], hits[1] | change], context, parents)

        # A sibling's score has no corresponding XML attribute to check.
        for invalid in (True, False, "1", None, math.inf, -math.inf, math.nan):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check_context([hits[0], dict(hits[1], score=invalid)], context, parents)
        with self.assertRaises(ValueError):
            check_context([dict(hits[0], score=True)], context, parents)

    def test_document_identity_across_trace_rows(self):
        # Each XML response agrees with its own hit. Only checking across
        # questions exposes a reused document ID or a replaced scene.
        speeches = {key: speech(key) for key in ("s:1", "t:1")}
        parents = {"s": ("Play", "One"), "t": ("Play", "Two")}
        gold = {
            q: {"kind": "quotation", "evidence": [[witness("s:1")]], "extracts": {}}
            for q in ("q1", "q2")
        }

        def row(question, key, doc):
            hit = context_hit(key, 1.0) | speeches[key] | {"doc_id": doc}
            source = hit["source"]
            return json.dumps(
                {
                    "route": "lexical_bm25",
                    "question": question,
                    "hits": [hit],
                    "latency_ms": 1,
                    "context": (
                        f'<memory_block tier="long_term" doc_id="{doc}" passage_id="{key}" '
                        f'score="1" heading="Play" source="{source}">{parents[source][1]}</memory_block>'
                    ),
                }
            )

        with (
            TemporaryDirectory() as directory,
            patch("score.verified_sections"),
            patch("score.inventory", return_value=(speeches, parents, {})),
            patch("score.labels", return_value=gold),
        ):
            root = Path(directory)
            (root / "coverage.json").write_text("{}")
            for key, doc in (("t:1", "d"), ("s:1", "other")):
                (root / "retrieval.jsonl").write_text(
                    row("q1", "s:1", "d") + "\n" + row("q2", key, doc)
                )
                with (
                    self.subTest(key=key),
                    self.assertRaisesRegex(ValueError, "Inconsistent parent citation"),
                ):
                    score(root)

    def test_intact_copy_rejects_boolean_score(self):
        # Python considers True equal to 1.0 when comparing two hit lists.
        control = {"hits": [context_hit("a", 1.0)], "context_bytes": 10}
        row = {"route": "decomposed", "hits": [context_hit("a", True)]}
        with self.assertRaises(ValueError):
            context_bytes(row, {}, control)

    def test_split_requires_exact_round_robin_top_five(self):
        # A higher score from the right call must not replace an earlier
        # duplicate, and both calls can return the same complete parent.
        parent = {"s": ("Play", "Text")}

        def call(hits):
            top = hits[0]
            context = (
                f'<memory_block tier="long_term" doc_id="{top["doc_id"]}" passage_id="{top["passage_id"]}" '
                f'score="{top["score"]}" heading="Play" source="s">Text</memory_block>\n'
            )
            return {"hits": hits, "context": context}

        left = [context_hit("a", 3), context_hit("b", 2), context_hit("c", 1)]
        right = [
            context_hit("d", 6),
            context_hit("a", 5),
            context_hit("e", 4),
            context_hit("f", 3),
        ]
        expected = [left[0], right[0], left[1], left[2], right[2]]

        def measure(merged):
            return context_bytes(
                {
                    "route": "decomposed",
                    "hits": merged,
                    "subqueries": [call(left), call(right)],
                },
                parent,
                None,
            )

        self.assertEqual(
            measure(expected), sum(len(call(h)["context"]) for h in (left, right))
        )
        for invalid in (
            [*expected[:3], dict(left[2], score=True), right[2]],
            [right[0], left[0], *expected[2:]],
            [right[1], *expected[1:]],
            [*expected[:-1], left[0]],
            expected[:-1],
            [*expected, right[-1]],
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                measure(invalid)

        # A matching document ID in the second XML block cannot legitimize
        # a changed ID for the same scene across the two calls.
        for item in right:
            item["doc_id"] = "other"
        with self.assertRaises(ValueError):
            context_bytes(
                {
                    "route": "decomposed",
                    "hits": expected,
                    "subqueries": [call(left), call(right)],
                },
                parent,
                None,
            )

    def test_position_is_an_integer(self):
        # JSON floats and booleans otherwise compare equal to the integer 1.
        reference = dict(speech("x"), position=1)
        for position in (1.0, True):
            with self.subTest(position=position), self.assertRaises(ValueError):
                check_hits([dict(reference, position=position)], {"x": reference})

    def test_duplicate_alternative_and_missing_fact(self):
        # a and b support the same claim. The first sentence of b is off-topic.
        hits = [speech(key) for key in "xaba"]
        evidence = [[witness("a"), witness("b")], [witness("c")]]
        metrics, answer = evaluate(hits, evidence, {"a": judgment("a")}, 5)
        self.assertEqual(metrics["hit"], 1)
        self.assertEqual(metrics["precision"], 2 / 5)
        self.assertEqual(metrics["recall"], 2 / 3)
        self.assertEqual(metrics["rr"], 1 / 2)
        self.assertAlmostEqual(metrics["ap"], (1 / 2 + 2 / 3) / 3)
        gain = 1 / math.log2(3) + 1 / 2
        self.assertAlmostEqual(metrics["ndcg"], gain / (1 + gain))
        self.assertEqual(metrics["statement_recall"], 1 / 2)
        self.assertEqual(metrics["extract_relevance"], 1 / 3)
        self.assertEqual(answer[1], {"citation": "a", "text": "a."})

    def test_empty_retrieval_scores_zero(self):
        metrics, answer = evaluate([], [[witness("a")]], {"a": judgment("a")}, 3)
        self.assertEqual(set(metrics.values()), {0})
        self.assertEqual(answer, [])

    def test_right_id_wrong_line_is_not_evidence(self):
        # Moving a quote within a speech should invalidate the witness even if
        # the ID and the quoted words are both present.
        hit = speech("a")
        hit["content"] = "More.\na."
        metrics, _ = evaluate([hit], [[witness("a")]], {"a": judgment("a")}, 1)
        self.assertEqual(metrics["hit"], 1)
        self.assertEqual(metrics["statement_recall"], 0)
        self.assertEqual(metrics["extract_relevance"], 0)

    def test_parent_speech_and_extract_are_independent(self):
        # A neighbor can answer the question even if the labeled evidence is
        # later in a different speech in the same verified parent.
        speeches = {k: speech(k) for k in ("s:1", "s:2")}
        label = {
            "evidence": [[witness("s:2")]],
            "extracts": {"s:1": judgment("s:1")},
        }
        result = score_hits(list(speeches.values()), label, speeches)
        self.assertEqual(result["scores"][1]["statement_recall"], 0)
        self.assertEqual(result["scores"][1]["extract_relevance"], 1)
        self.assertEqual(result["scores"][3]["statement_recall"], 1)
        self.assertEqual(result["scores"][3]["extract_relevance"], 0.5)
        neighbor = score_hits([speeches["s:1"]], label, speeches)
        self.assertEqual(neighbor["parent_coverage"], 1)
        self.assertEqual(neighbor["scores"][5]["statement_recall"], 0)

    def test_corrupt_citation_rejected_before_scoring(self):
        # Even an unlabelled speech must match the original source and text.
        reference = speech("x")
        for change in ({"source": "a"}, {"content": "x."}, {"metadata": {}}):
            with self.assertRaisesRegex(ValueError, "Incorrect citation"):
                score_hits([reference | change], {}, {"x": reference})

    def test_repeated_sentence_keeps_first_citation(self):
        hits = [speech("a"), dict(speech("b"), content=speech("a")["content"])]
        _, answer = evaluate(hits, [[witness("a")]], {}, 3)
        self.assertEqual(answer, [{"citation": "a", "text": "a."}])
