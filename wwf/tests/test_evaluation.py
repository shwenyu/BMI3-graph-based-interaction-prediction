"""Independent hand-calculated examples for ranking and top-N evaluation."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from evaluation import evaluate, ranking_metrics


class RankingMetricTests(unittest.TestCase):
    def test_hand_calculated_ranking(self):
        result = ranking_metrics([1, 0, 1, 0], [0.9, 0.8, 0.7, 0.6])
        self.assertAlmostEqual(result["ap"], 5 / 6)
        self.assertAlmostEqual(result["auroc"], 3 / 4)
        self.assertEqual(result["positives"], 2)
        self.assertEqual(result["background"], 2)
        np.testing.assert_allclose(result["recall"], [0, 0.5, 0.5, 1, 1])
        np.testing.assert_allclose(result["fpr"], [0, 0, 0.5, 0.5, 1])

    def test_ties_are_one_threshold_group(self):
        labels = np.array([1, 0, 1, 0])
        scores = np.array([0.9, 0.9, 0.5, 0.1])
        result = ranking_metrics(labels, scores)
        self.assertAlmostEqual(result["ap"], 7 / 12)
        self.assertAlmostEqual(result["auroc"], 5 / 8)
        self.assertEqual(len(result["thresholds"]), 4)
        permutation = [1, 0, 3, 2]
        reordered = ranking_metrics(labels[permutation], scores[permutation])
        for key in ["precision", "recall", "fpr", "thresholds"]:
            np.testing.assert_array_equal(result[key], reordered[key])

    def test_constant_scores(self):
        result = ranking_metrics([1, 0, 0, 1], [0, 0, 0, 0])
        self.assertEqual(result["ap"], 0.5)
        self.assertEqual(result["auroc"], 0.5)
        np.testing.assert_allclose(result["precision"], [1, 0.5])
        self.assertTrue(np.isinf(result["thresholds"][0]))

    def test_undefined_classes(self):
        negative = ranking_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(negative["ap"])
        self.assertIsNone(negative["auroc"])
        positive = ranking_metrics([1, 1], [0.1, 0.2])
        self.assertEqual(positive["ap"], 1)
        self.assertIsNone(positive["auroc"])

    def test_reversed_ranking(self):
        result = ranking_metrics([0, 0, 1], [3, 2, 1])
        self.assertAlmostEqual(result["ap"], 1 / 3)
        self.assertEqual(result["auroc"], 0)

    def test_input_validation(self):
        for labels, scores in [([], []), ([1], [float("nan")]), ([1], [float("inf")]),
                               ([2], [0]), ([1, 0], [0]), ([[1]], [[0]]), ([0.2], [0])]:
            with self.subTest(labels=labels, scores=scores):
                with self.assertRaises(ValueError):
                    ranking_metrics(labels, scores)


class TopMetricTests(unittest.TestCase):
    def test_identifier_tie_break_and_query_coverage(self):
        scores = np.ones((3, 3))
        hidden = np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]], dtype=bool)
        candidates = np.array([[1, 1, 0], [1, 1, 1], [0, 0, 0]], dtype=bool)
        metrics, rows, curves = evaluate(scores, hidden, candidates, ["Z", "A", "M"], top_n=1)
        self.assertEqual(rows[0]["hits"], 1)
        self.assertEqual(metrics["macro_top_precision"], 1)
        self.assertEqual(metrics["macro_top_recall"], 1)
        self.assertEqual(metrics["eligible_drugs"], 1)
        self.assertEqual(metrics["drugs_without_hidden"], 2)
        self.assertEqual(metrics["queried_drugs"], 2)
        self.assertEqual(metrics["queried_drugs_without_hidden"], 1)
        self.assertEqual(metrics["drugs_without_candidates"], 1)
        self.assertEqual(metrics["candidate_count"], 5)
        self.assertEqual(rows[1]["precision"], 0)
        self.assertIsNone(rows[1]["recall"])
        self.assertIsNone(rows[2]["precision"])
        self.assertEqual(len({len(v) for v in curves.values()}), 1)

    def test_fewer_candidates_than_ten(self):
        metrics, rows, _ = evaluate([[0.3, 0.2, 0.1]], [[1, 0, 0]], [[1, 1, 1]], ["A", "B", "C"])
        self.assertAlmostEqual(rows[0]["precision"], 1 / 3)
        self.assertAlmostEqual(metrics["macro_top_precision"], 1 / 3)
        self.assertEqual(metrics["macro_top_recall"], 1)

    def test_no_hidden_positives_report_undefined_macro(self):
        metrics, rows, _ = evaluate([[0.1, 0.2]], [[0, 0]], [[1, 1]], ["A", "B"])
        self.assertIsNone(metrics["ap"])
        self.assertIsNone(metrics["macro_top_precision"])
        self.assertIsNone(metrics["macro_top_recall"])
        self.assertEqual(rows[0]["precision"], 0)

    def test_labels_cannot_break_top_n_ties(self):
        first = evaluate([[1, 1]], [[1, 0]], [[1, 1]], ["A", "B"], top_n=1)
        second = evaluate([[1, 1]], [[0, 1]], [[1, 1]], ["A", "B"], top_n=1)
        self.assertEqual(first[1][0]["hits"], 1)
        self.assertEqual(second[1][0]["hits"], 0)

    def test_hidden_positives_must_be_candidates(self):
        with self.assertRaises(ValueError):
            evaluate([[1, 0]], [[1, 0]], [[0, 1]], ["A", "B"])

    def test_invalid_shapes_ids_and_top_n(self):
        with self.assertRaises(ValueError):
            evaluate([[0, 1]], [[0]], [[1, 1]], ["A", "B"])
        for proteins in [["A"], ["A", "A"]]:
            with self.assertRaises(ValueError):
                evaluate([[0, 1]], [[0, 1]], [[1, 1]], proteins)
        for top_n in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError):
                evaluate([[0, 1]], [[0, 1]], [[1, 1]], ["A", "B"], top_n=top_n)
        with self.assertRaises(ValueError):
            evaluate([[float("nan")]], [[1]], [[1]], ["A"])
        with self.assertRaises(ValueError):
            evaluate([[0]], [[0]], [[0]], ["A"])


if __name__ == "__main__":
    unittest.main()
