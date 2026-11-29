"""Check that scoring and parameter selection are independent of test answers."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from data import load_dataset
import run
from split import make_split, Split


class ScoringInputsOnly:
    """Expose allowed side information while forbidding access to full labels."""

    def __init__(self, dataset):
        self.drugs = dataset.drugs
        self.proteins = dataset.proteins
        self.drug_similarity = dataset.drug_similarity
        self.protein_similarity = dataset.protein_similarity

    @property
    def interactions(self):
        raise AssertionError("Scoring must not access the full interaction labels")


class LeakageIndependenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset(ROOT / "input", "nr")
        cls.config = json.loads((ROOT / "configs/experiments.json").read_text())
        # Keep genuine parameter selection, including each extension, while
        # avoiding the size of the full multi-dataset benchmark grid.
        cls.config.update(
            datasets=["nr"], seeds=[7], modes=["random"],
            test_fractions={"random": [.2]}, validation_fraction=.1,
            alpha_grid=[.5, .25], top_k_grid=[2, 3], q_grid=[1.0, 2.0],
            restart_grid=[.5, .7], methods=list(run.METHODS),
            restore_validation=False, implementation="vectorized",
        )
        cls.split = make_split(cls.data.interactions, mode="random",
                               test_fraction=.2, validation_fraction=.1, seed=7)

    def test_all_methods_cannot_access_full_interaction_labels(self):
        guarded = ScoringInputsOnly(self.data)
        for method in run.METHODS:
            with self.subTest(method=method):
                parameters = run.candidate_parameters(method, self.config)[0]
                scores, info = run.compute_scores(
                    method, self.split.train, guarded, parameters, self.config, 7
                )
                self.assertEqual(scores.shape, self.data.interactions.shape)
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue(info.get("converged", True))

    def test_only_test_answers_change_neither_tuning_nor_scores(self):
        original = self.split
        changed_answers = original.test.copy()
        old_positive = tuple(np.argwhere(changed_answers)[0])
        new_positive = tuple(np.argwhere(original.test_candidates & ~changed_answers)[0])
        changed_answers[old_positive] = False
        changed_answers[new_positive] = True
        self.assertFalse(np.array_equal(original.test, changed_answers))
        self.assertEqual(int(original.test.sum()), int(changed_answers.sum()))

        # This deliberately perturbs evaluator-only truth, not a newly sampled
        # graph. Everything available before final evaluation stays identical.
        alternate = Split(
            train=original.train.copy(), validation=original.validation.copy(),
            test=changed_answers,
            validation_candidates=original.validation_candidates.copy(),
            test_candidates=original.test_candidates.copy(), details=dict(original.details),
        )
        inputs = SimpleNamespace(
            drugs=self.data.drugs, proteins=self.data.proteins,
            drug_similarity=self.data.drug_similarity,
            protein_similarity=self.data.protein_similarity,
            interactions=self.data.interactions, audit=self.data.audit,
        )
        identifiers = dict(protocol_hash="independence-check", input_digest="nr",
                           code_digest="independence-check")
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "original"
            second = Path(temporary) / "changed-test-answers"
            results = []
            for directory, partition in ((first, original), (second, alternate)):
                # Bypass random splitting solely to inject the controlled test
                # label perturbation into the real run_condition pipeline.
                with patch.object(run, "make_split", return_value=partition), \
                        contextlib.redirect_stdout(io.StringIO()):
                    results.append(run.run_condition(
                        inputs, "random", .2, 7, self.config, directory, identifiers
                    ))
            self.assertEqual(len(results[0]), len(run.METHODS))
            for row_a, row_b in zip(*results):
                with self.subTest(method=row_a["method"]):
                    self.assertEqual(row_a["method"], row_b["method"])
                    self.assertEqual(row_a["parameters"], row_b["parameters"])
            # The complete validation records, not only selected settings, must
            # remain identical when the evaluator's test answers change.
            self.assertTrue((first / "validation.csv").is_file())
            self.assertEqual((first / "validation.csv").read_bytes(),
                             (second / "validation.csv").read_bytes())
            with np.load(first / "scores.npz", allow_pickle=False) as scores_a, \
                    np.load(second / "scores.npz", allow_pickle=False) as scores_b:
                self.assertEqual(set(scores_a.files), set(run.METHODS))
                self.assertEqual(set(scores_a.files), set(scores_b.files))
                for method in scores_a.files:
                    with self.subTest(scores=method):
                        np.testing.assert_array_equal(scores_a[method], scores_b[method])


if __name__ == "__main__":
    unittest.main()
