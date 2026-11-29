import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from dti.benchmark import _tune
from dti.data import load_dataset, load_yamanishi, synthetic
from dti.evaluation import candidates, metrics, split_edges
from dti.model import drug_only, explain, protein_only, target_degree, topk_weights, two_sided


class DataTests(unittest.TestCase):
    def test_yamanishi_orientation_and_both_axis_alignment(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nr_admat_dgc.txt").write_text("\td2\td1\nt3\t0\t1\nt1\t1\t0\nt2\t0\t0\n")
            (root / "nr_simmat_dc.txt").write_text("d2 d1\nd1 0.3 1\nd2 1 0.6\n")
            (root / "nr_simmat_dg.txt").write_text("t2 t3 t1\nt1 0.2 0.4 1\nt3 0.8 1 0.3\nt2 1 0.5 0.7\n")
            data = load_yamanishi(root, "nr")
            self.assertEqual(data.drugs, ("d1", "d2"))
            self.assertEqual(data.targets, ("t1", "t2", "t3"))
            np.testing.assert_array_equal(data.interactions, [[0, 0, 1], [1, 0, 0]])
            np.testing.assert_allclose(data.drug_similarity, [[1, 0.3], [0.6, 1]])
            np.testing.assert_allclose(data.target_similarity, [[1, 0.2, 0.4],
                                                                 [0.7, 1, 0.5],
                                                                 [0.3, 0.8, 1]])
            (root / "nr_simmat_dc.txt").write_text("wrong d1\nd1 0.3 1\nd2 1 0.6\n")
            with self.assertRaisesRegex(ValueError, "IDs do not match"):
                load_yamanishi(root, "nr")

    def test_numeric_ambiguous_axes_require_explicit_orientation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            a, s = root / "a.csv", root / "s.npy"
            a.write_text("0,1\n0,0\n")
            np.save(s, np.eye(2))
            with self.assertRaisesRegex(ValueError, "orientation"):
                load_dataset(a, s, s, labeled=False)
            data = load_dataset(a, s, s, labeled=False, orientation="target-drug")
            np.testing.assert_array_equal(data.interactions, [[0, 0], [1, 0]])
            a.write_text("0,2\n0,0\n")
            with self.assertRaisesRegex(ValueError, "only 0 and 1"):
                load_dataset(a, s, s, labeled=False)


class ModelTests(unittest.TestCase):
    def test_weights_zero_rows_ties_and_exponents(self):
        s = np.array([[1, 0.8, 0.4], [0, 1, 0], [0.6, 0.6, 1]])
        np.testing.assert_allclose(topk_weights(s, 1, 0), [[0, 1, 0], [0, 0, 0], [1, 0, 0]])
        np.testing.assert_allclose(topk_weights(s, None, 2)[0], [0, 0.8, 0.2])
        np.testing.assert_allclose(topk_weights(s, 5, 0)[0], [0, 0.5, 0.5])
        self.assertEqual(s[0, 0], 1)
        with self.assertRaises(ValueError):
            topk_weights(s, 0)

    def test_scores_by_hand_and_path_reconstruction(self):
        a = np.array([[1, 0], [0, 1], [1, 0]], dtype=bool)
        d = np.array([[0, 0.8, 0.2], [1, 0, 0], [1, 0, 0]])
        t = np.array([[0, 1], [0, 0]])
        ds, ts = drug_only(a, d), protein_only(a, t)
        np.testing.assert_allclose(ds, [[0.2, 0.8], [1, 0], [1, 0]])
        np.testing.assert_allclose(ts, [[0, 0], [1, 0], [0, 0]])
        np.testing.assert_allclose(target_degree(a), [[2, 1]] * 3)
        dataset = synthetic()
        paths = explain(a, dataset, d, t, 1, 0, 0.4)
        self.assertEqual({path["side"] for path in paths}, {"drug", "protein"})
        self.assertAlmostEqual(sum(p["contribution"] for p in paths),
                               two_sided(ds, ts, 0.4)[1, 0])


class EvaluationTests(unittest.TestCase):
    def test_split_and_candidates(self):
        dataset = synthetic()
        a = dataset.interactions
        split = split_edges(a, 0.1, 0.2, 42)
        other = split_edges(a, 0.1, 0.2, 43)
        np.testing.assert_array_equal(split.train, split_edges(a, 0.1, 0.2, 42).train)
        self.assertFalse(np.array_equal(split.train, other.train))
        self.assertTrue(np.all(split.train.astype(int) + split.validation + split.test == a))
        np.testing.assert_array_equal(split.unlabeled, ~a)
        for positive, blocked in [(split.validation, split.train | split.test),
                                  (split.test, split.train | split.validation)]:
            indices, labels = candidates(positive, split.unlabeled)
            self.assertEqual(sum(labels), positive.sum())
            self.assertFalse(blocked.ravel()[indices].any())
            self.assertTrue(split.unlabeled.ravel()[indices[~labels]].all())

    def test_metric_ties_and_cutoffs(self):
        result = metrics([1, 0, 1, 0], [0.9, 0.8, 0.8, 0.1], [2, 10])
        self.assertAlmostEqual(result["ap"], (1 + 2 / 3) / 2)
        self.assertEqual(result["auroc"], 0.875)
        self.assertEqual(result["precision@2"], 0.5)
        self.assertEqual(result["recall@2"], 0.5)
        self.assertEqual(result["precision@10"], 0.5)
        self.assertEqual(result["recall@10"], 1)
        self.assertEqual(metrics([0, 1], [0, 0])["auroc"], 0.5)

    def test_fusion_tie_break_uses_validation_grid(self):
        dataset = synthetic()
        a = np.zeros_like(dataset.interactions)
        chosen, rows = _tune(dataset, a, [0, 1], np.array([True, False]),
                             [None, 2, 1], [2, 1], [0.75, 0.25], 42)
        self.assertEqual((chosen["fusion"].k, chosen["fusion"].q, chosen["fusion"].alpha),
                         (1, 1, 0.25))
        self.assertEqual(len(rows), 32)


class CLITests(unittest.TestCase):
    def test_full_synthetic_run(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "results"
            subprocess.run([sys.executable, "-W", "error", "-m", "dti", "--demo",
                            "--out", str(out), "--repeats", "2", "--k", "1", "all",
                            "--q", "0", "1", "--alpha", "0", "0.5", "1", "--at", "4"],
                           check=True, capture_output=True, text=True)
            with (out / "test_per_repeat.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 12)
            self.assertEqual({row["method"] for row in rows},
                             {"random", "target_degree", "drug_only", "protein_only",
                              "fusion", "equal_fusion"})
            self.assertTrue(json.loads((out / "run.json").read_text())["synthetic"])
            dataset = synthetic()
            cases = json.loads((out / "cases.json").read_text())
            self.assertEqual({case["status"] for case in cases}, {"held_out_known", "unlabeled"})
            for case in cases:
                split = split_edges(dataset.interactions, 0.1, 0.2, case["seed"])
                positive = split.test if case["status"] == "held_out_known" else split.unlabeled
                self.assertTrue(positive[dataset.drugs.index(case["drug"]),
                                         dataset.targets.index(case["target"])])
                self.assertAlmostEqual(case["score"], sum(p["contribution"] for p in case["evidence"]))
                for path in case["evidence"]:
                    i = dataset.drugs.index(path["training_drug"])
                    j = dataset.targets.index(path["training_target"])
                    self.assertTrue(split.train[i, j] or split.validation[i, j])


if __name__ == "__main__":
    unittest.main()
