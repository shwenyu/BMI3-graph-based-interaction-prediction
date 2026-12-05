"""Check visible-degree annotations and exhaustive cold-start pair subgroups."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from evaluation import evaluate, evaluate_subgroups


class ColdStartEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.visible = np.zeros((4, 4), dtype=bool)
        self.visible[0, 0] = self.visible[1, 1] = True
        self.candidates = ~self.visible
        self.hidden = np.zeros((4, 4), dtype=bool)
        for pair in [(0, 1), (2, 0), (0, 2), (2, 2), (3, 2)]:
            self.hidden[pair] = True
        self.scores = np.array([[1.0, 0.8, 0.8, 0.1],
                                [0.9, 1.0, 0.2, 0.3],
                                [0.8, 0.9, 0.1, 0.3],
                                [0.3, 0.1, 0.2, 0.4]])
        self.proteins = ["A", "B", "C", "D"]

    def test_optional_annotations_preserve_default_results(self):
        plain, plain_rows, plain_curves = evaluate(
            self.scores, self.hidden, self.candidates, self.proteins)
        annotated, rows, curves = evaluate(
            self.scores, self.hidden, self.candidates, self.proteins, visible=self.visible)
        self.assertEqual(plain, annotated)
        self.assertNotIn("visible_degree", plain_rows[0])
        self.assertEqual([r["visible_degree"] for r in rows], [1, 1, 0, 0])
        self.assertEqual([r["cold_start_drug"] for r in rows], [False, False, True, True])
        for left, right in zip(plain_rows, rows):
            self.assertEqual(left, {key: right[key] for key in left})
        for key in curves:
            np.testing.assert_array_equal(plain_curves[key], curves[key])

    def test_hand_calculated_subgroup_metrics(self):
        rows = evaluate_subgroups(self.scores, self.hidden, self.candidates,
                                  self.proteins, self.visible, top_n=1)
        result = {row["subgroup"]: row for row in rows}
        self.assertEqual(set(result), {"warm", "cold-drug-only", "cold-protein-only", "cold-both"})
        expected = {
            "warm": (2, 1, 0.5, 0.0, 1.0),
            "cold-drug-only": (4, 1, 0.5, 2 / 3, 0.0),
            "cold-protein-only": (4, 1, 1.0, 1.0, 1.0),
            "cold-both": (4, 2, 5 / 12, 0.0, 0.0),
        }
        for name, (count, positives, ap, auroc, macro_recall) in expected.items():
            with self.subTest(subgroup=name):
                row = result[name]
                self.assertEqual(row["candidate_count"], count)
                self.assertEqual(row["positives"], positives)
                self.assertEqual(row["background"], count - positives)
                self.assertAlmostEqual(row["ap"], ap)
                self.assertAlmostEqual(row["auroc"], auroc)
                self.assertEqual(row["macro_top_recall"], macro_recall)
                self.assertEqual(row["macro_top_precision"], macro_recall)
        self.assertEqual(sum(r["candidate_count"] for r in rows), int(self.candidates.sum()))
        self.assertEqual(sum(r["positives"] for r in rows), int(self.hidden.sum()))

    def test_top_n_denominators_use_subgroup_candidates(self):
        rows = evaluate_subgroups(self.scores, self.hidden, self.candidates,
                                  self.proteins, self.visible, top_n=10)
        result = {row["subgroup"]: row for row in rows}
        self.assertEqual(result["warm"]["macro_top_precision"], 1)
        for name in ["cold-drug-only", "cold-protein-only", "cold-both"]:
            self.assertEqual(result[name]["macro_top_precision"], 0.5)
            self.assertEqual(result[name]["macro_top_recall"], 1)

    def test_empty_subgroups_are_reported(self):
        visible = np.eye(2, dtype=bool)
        candidates = ~visible
        rows = evaluate_subgroups([[0, 1], [0, 0]], [[0, 1], [0, 0]],
                                  candidates, ["A", "B"], visible)
        self.assertEqual(rows[0]["candidate_count"], 2)
        for row in rows[1:]:
            self.assertEqual(row["candidate_count"], 0)
            self.assertEqual(row["positives"], 0)
            self.assertEqual(row["background"], 0)
            self.assertEqual(row["eligible_drugs"], 0)
            self.assertIsNone(row["ap"])
            self.assertIsNone(row["auroc"])
            self.assertIsNone(row["macro_top_precision"])
            self.assertIsNone(row["macro_top_recall"])

    def test_empty_global_candidates_do_not_hide_nonempty_labels(self):
        rows = evaluate_subgroups([[0]], [[0]], [[0]], ["A"], [[0]])
        self.assertEqual(len(rows), 4)
        self.assertTrue(all(row["candidate_count"] == 0 for row in rows))
        with self.assertRaises(ValueError):
            evaluate_subgroups([[0]], [[1]], [[0]], ["A"], [[0]])

    def test_group_membership_does_not_use_hidden_labels(self):
        original = evaluate_subgroups(self.scores, self.hidden, self.candidates,
                                      self.proteins, self.visible)
        changed = evaluate_subgroups(self.scores, np.zeros_like(self.hidden), self.candidates,
                                     self.proteins, self.visible)
        self.assertEqual([(r["subgroup"], r["candidate_count"]) for r in original],
                         [(r["subgroup"], r["candidate_count"]) for r in changed])

    def test_no_inputs_are_mutated(self):
        values = [self.scores, self.hidden, self.candidates, self.visible]
        snapshots = [value.copy() for value in values]
        evaluate(self.scores, self.hidden, self.candidates, self.proteins, visible=self.visible)
        evaluate_subgroups(self.scores, self.hidden, self.candidates, self.proteins, self.visible)
        for value, snapshot in zip(values, snapshots):
            np.testing.assert_array_equal(value, snapshot)

    def test_invalid_visible_graphs_are_rejected(self):
        for visible in [np.ones((3, 4)), np.full((4, 4), 2), np.full((4, 4), np.nan), None]:
            with self.subTest(visible=visible):
                with self.assertRaises(ValueError):
                    evaluate_subgroups(self.scores, self.hidden, self.candidates,
                                       self.proteins, visible)
                if visible is not None:
                    with self.assertRaises(ValueError):
                        evaluate(self.scores, self.hidden, self.candidates,
                                 self.proteins, visible=visible)


if __name__ == "__main__":
    unittest.main()
