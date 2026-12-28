"""Hand-ranked reference cases for the offline scorer."""

import math
import unittest

from score import evaluate


class EvaluationTest(unittest.TestCase):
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
