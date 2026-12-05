"""Verify scoring visibility, validation-only selection and holdout isolation."""
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import run as runner
from data import load_dataset
from split import make_split


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def threshold_average_precision(labels, scores):
    """Independent small-case AP calculation using explicit score thresholds."""
    positives = int(np.count_nonzero(labels))
    previous_recall = 0.0
    result = 0.0
    for threshold in sorted(set(float(v) for v in scores), reverse=True):
        selected = scores >= threshold
        hits = int(np.count_nonzero(labels & selected))
        recall = hits / positives
        precision = hits / int(np.count_nonzero(selected))
        result += (recall - previous_recall) * precision
        previous_recall = recall
    return result


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.data = load_dataset(ROOT / "input", "nr")
        self.config = json.loads((ROOT / "configs/experiments.json").read_text())
        self.config.update(methods=["two-sided"], alpha_grid=[.25, .75], restore_validation=False,
                           validation_fraction=.1, implementation="vectorized")
        self.seed = 7
        self.identifiers = dict(protocol_hash="test-protocol", input_digest="test-input", code_digest="test-code")

    def execute(self, name, mode="random", restore=False, evaluation_override=None):
        config = dict(self.config, restore_validation=restore)
        expected = make_split(self.data.interactions, mode, .2, config["validation_fraction"], self.seed)
        calls = []
        original = runner.compute_scores

        def capture(method, visible, data, parameters, configuration, seed):
            calls.append(dict(method=method, visible=np.asarray(visible).copy(), parameters=dict(parameters)))
            return original(method, visible, data, parameters, configuration, seed)

        directory = self.base / name
        with contextlib.ExitStack() as stack:
            stack.enter_context(mock.patch.object(runner, "compute_scores", side_effect=capture))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            if evaluation_override is not None:
                stack.enter_context(mock.patch.object(runner, "evaluate", side_effect=evaluation_override))
            rows = runner.run_condition(self.data, mode, .2, self.seed, config, directory, self.identifiers)
        return expected, calls, directory, rows

    def assert_scoring_masks(self, split, calls, restore=False):
        # Two candidate alpha values are scored for validation, then one final
        # score matrix is computed only after selecting the validation winner.
        self.assertEqual(len(calls), 3)
        for trial in calls[:2]:
            np.testing.assert_array_equal(trial["visible"], split.train)
            self.assertFalse(np.any(trial["visible"] & split.validation))
        final_visible = split.train | split.validation if restore else split.train
        np.testing.assert_array_equal(calls[-1]["visible"], final_visible)
        for call in calls:
            self.assertFalse(np.any(call["visible"] & split.test))
        self.assertFalse(np.any(split.validation_candidates & (split.train | split.test)))
        self.assertFalse(np.any(split.test_candidates & (split.train | split.validation)))
        self.assertTrue(split.validation_candidates[split.validation].all())
        self.assertTrue(split.test_candidates[split.test].all())

    def test_random_validation_and_final_scoring_never_receive_hidden_edges(self):
        split, calls, _, _ = self.execute("random")
        self.assert_scoring_masks(split, calls)

    def test_restoration_exposes_validation_only_after_parameter_selection(self):
        split, calls, _, _ = self.execute("restored", restore=True)
        self.assert_scoring_masks(split, calls, restore=True)
        self.assertTrue(calls[-1]["visible"][split.validation].all())

    def test_drug_holdout_query_entities_are_disjoint_and_cold_start(self):
        split, calls, _, _ = self.execute("drug", mode="drug")
        self.assert_scoring_masks(split, calls)
        test_ids = set(split.details["test_entity_indices"])
        validation_ids = set(split.details["validation_entity_indices"])
        train_ids = set(split.details["train_entity_indices"])
        self.assertFalse(test_ids & validation_ids or test_ids & train_ids or validation_ids & train_ids)
        self.assertEqual(test_ids | validation_ids | train_ids, set(range(len(self.data.drugs))))
        self.assertFalse(split.train[list(test_ids | validation_ids)].any())
        self.assertTrue(split.test_candidates[list(test_ids)].all())
        self.assertFalse(split.test_candidates[list(validation_ids | train_ids)].any())
        self.assertFalse(split.validation_candidates[list(test_ids | train_ids)].any())

    def test_protein_holdout_query_entities_are_disjoint_and_cold_start(self):
        split, calls, _, _ = self.execute("protein", mode="protein")
        self.assert_scoring_masks(split, calls)
        test_ids = set(split.details["test_entity_indices"])
        validation_ids = set(split.details["validation_entity_indices"])
        train_ids = set(split.details["train_entity_indices"])
        self.assertFalse(test_ids & validation_ids or test_ids & train_ids or validation_ids & train_ids)
        self.assertEqual(test_ids | validation_ids | train_ids, set(range(len(self.data.proteins))))
        self.assertFalse(split.train[:, list(test_ids | validation_ids)].any())
        self.assertTrue(split.test_candidates[:, list(test_ids)].all())
        self.assertFalse(split.test_candidates[:, list(validation_ids | train_ids)].any())
        self.assertFalse(split.validation_candidates[:, list(test_ids | train_ids)].any())

    def test_selected_alpha_maximizes_independently_recomputed_validation_ap(self):
        split, calls, directory, _ = self.execute("selection")
        sd = self.data.drug_similarity
        sp = self.data.protein_similarity
        visible = split.train.astype(float)
        # Recompute the two voting directions directly, without runner scoring
        # or ranking helpers, and integrate PR steps at distinct score values.
        drug_scores = np.divide(sd @ visible, sd.sum(axis=1)[:, None],
                                out=np.zeros_like(visible), where=sd.sum(axis=1)[:, None] > 0)
        protein_scores = np.divide(visible @ sp.T, sp.sum(axis=1)[None, :],
                                   out=np.zeros_like(visible), where=sp.sum(axis=1)[None, :] > 0)
        labels = split.validation[split.validation_candidates]
        expected_ap = []
        for alpha in self.config["alpha_grid"]:
            scores = alpha * drug_scores + (1 - alpha) * protein_scores
            expected_ap.append(threshold_average_precision(labels, scores[split.validation_candidates]))
        recorded = read_csv(directory / "validation.csv")
        np.testing.assert_allclose([float(row["validation_ap"]) for row in recorded], expected_ap,
                                   rtol=1e-12, atol=1e-12)
        best_index = max(range(len(expected_ap)), key=expected_ap.__getitem__)
        expected_alpha = self.config["alpha_grid"][best_index]
        self.assertEqual(calls[-1]["parameters"]["alpha"], expected_alpha)
        info = json.loads((directory / "method_info.json").read_text())
        self.assertEqual(info["two-sided"]["parameters"]["alpha"], expected_alpha)

    def test_test_evaluation_labels_cannot_change_validation_selection(self):
        _, baseline_calls, baseline_directory, baseline_metrics = self.execute("baseline")
        evaluate = runner.evaluate

        def relabel_final_evaluation(scores, hidden, candidates, proteins, top_n, visible=None):
            # Give the evaluation endpoint a different answer key of the same
            # size, concentrating positives at the lowest scores. Scoring and
            # validation must be completed without ever seeing this answer key.
            changed = np.zeros_like(hidden)
            eligible = np.flatnonzero(candidates.ravel())
            order = np.argsort(scores.ravel()[eligible], kind="stable")
            changed.flat[eligible[order[:int(hidden.sum())]]] = True
            return evaluate(scores, changed, candidates, proteins, top_n=top_n, visible=visible)

        _, changed_calls, changed_directory, changed_metrics = self.execute(
            "changed_test_answers", evaluation_override=relabel_final_evaluation)
        self.assertEqual(read_csv(baseline_directory / "validation.csv"),
                         read_csv(changed_directory / "validation.csv"))
        self.assertEqual([c["parameters"] for c in baseline_calls], [c["parameters"] for c in changed_calls])
        for baseline, changed in zip(baseline_calls, changed_calls):
            np.testing.assert_array_equal(baseline["visible"], changed["visible"])
        self.assertNotAlmostEqual(baseline_metrics[0]["ap"], changed_metrics[0]["ap"])


if __name__ == "__main__":
    unittest.main()
