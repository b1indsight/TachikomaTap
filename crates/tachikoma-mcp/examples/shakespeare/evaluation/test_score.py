"""Hand-ranked reference cases for the offline scorer."""

import math
import unittest

from score import check_context, context_bytes, evaluate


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
        hits = [{"passage_id": key, "content": f"{key}. More."} for key in "xaba"]
        metrics, answer = evaluate(hits, [["a", "b"], ["c"]], ["a"], 5)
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
        metrics, answer = evaluate([], [["a"]], ["a"], 3)
        self.assertEqual(set(metrics.values()), {0})
        self.assertEqual(answer, [])
