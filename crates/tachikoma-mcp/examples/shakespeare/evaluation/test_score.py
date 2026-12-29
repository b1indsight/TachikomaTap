"""Hand-ranked reference cases for the offline scorer."""

import math
import unittest

from score import check_context, context_bytes, evaluate, score_hits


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


class EvaluationTest(unittest.TestCase):
    def test_context_requires_full_parent_once_with_best_citation(self):
        # Two scored children from one scene should yield one complete parent.
        hits = [
            {"source": "s", "doc_id": "d", "passage_id": key, "score": score}
            for key, score in [("s:2", 1.0), ("s:1", 0.5)]
        ]
        parents = {"s": ("Play", "first\nsecond")}
        context = (
            '<memory_block tier="long_term" doc_id="d" passage_id="s:2" '
            'score="1" heading="Play" source="s">first\nsecond</memory_block>'
        )
        self.assertEqual(check_context(hits, context, parents), len(context.encode()))
        for invalid in (
            context * 2,
            context.replace("first\n", ""),
            context.replace("s:2", "s:1"),
        ):
            with self.assertRaises(ValueError):
                check_context(hits, invalid, parents)

        # A shared parent travels in both responses even if the merge keeps one hit.
        row = {
            "route": "decomposed",
            "hits": hits[:1],
            "subqueries": [{"hits": hits, "context": context} for _ in range(2)],
        }
        self.assertEqual(context_bytes(row, parents, None), 2 * len(context.encode()))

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
