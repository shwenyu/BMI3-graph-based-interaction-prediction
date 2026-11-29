"""Equivalence-first timing checks without assuming a predetermined speedup."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
import benchmark_efficiency as efficiency


class EfficiencyTests(unittest.TestCase):
    def setUp(self):
        self.visible = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 0]], dtype=bool)
        self.data = SimpleNamespace(
            drugs=("D1", "D2", "D3", "D4"), proteins=("P1", "P2", "P3"),
            drug_similarity=np.array([[0, .8, .2, .1], [.8, 0, .4, .3],
                                      [.2, .4, 0, .6], [.1, .3, .6, 0]]),
            protein_similarity=np.array([[0, .7, .2], [.7, 0, .5], [.2, .5, 0]]),
            audit={"dataset": "toy"})
        # The scoring fixture deliberately has no interactions/hidden-label
        # attribute, so efficiency comparison cannot depend on an answer key.

    def test_equal_scores_positive_timings_and_measured_speedup(self):
        before = self.visible.copy()
        result = efficiency.compare_implementations(self.visible, self.data, repeats=3)
        self.assertTrue(result["verified_allclose"])
        self.assertLessEqual(result["max_abs_score_difference"], 1e-12)
        self.assertEqual((result["drugs"], result["proteins"], result["visible_edges"]), (4, 3, 4))
        self.assertEqual(len(result["rows"]), 2)
        self.assertEqual(len(result["repetitions"]), 6)
        for row in result["rows"]:
            values = result["elapsed_seconds"][row["implementation"]]
            self.assertEqual(len(values), 3)
            self.assertTrue(all(np.isfinite(value) and value > 0 for value in values))
            self.assertAlmostEqual(row["mean_seconds"], np.mean(values))
            self.assertAlmostEqual(row["median_seconds"], np.median(values))
            self.assertAlmostEqual(row["std_seconds"], np.std(values, ddof=1))
        medians = {r["implementation"]: r["median_seconds"] for r in result["rows"]}
        self.assertAlmostEqual(result["speedup_loop_over_vectorized"],
                               medians["loop"] / medians["vectorized"])
        self.assertGreater(result["speedup_loop_over_vectorized"], 0)
        np.testing.assert_array_equal(before, self.visible)

    def test_warmup_and_alternating_order_use_identical_parameters(self):
        original = efficiency.score_voting
        calls = []

        def capture(visible, sd, sp, drug_ids, protein_ids, **parameters):
            np.testing.assert_array_equal(visible, self.visible)
            self.assertIs(sd, self.data.drug_similarity)
            self.assertIs(sp, self.data.protein_similarity)
            calls.append(dict(parameters))
            return original(visible, sd, sp, drug_ids, protein_ids, **parameters)

        with mock.patch.object(efficiency, "score_voting", side_effect=capture):
            result = efficiency.compare_implementations(self.visible, self.data, alpha=.25,
                top_k=3, k_drug=1, k_protein=2, q=2, adaptive=True, repeats=3)
        self.assertEqual([c["implementation"] for c in calls],
                         ["loop", "vectorized", "loop", "vectorized", "vectorized", "loop", "loop", "vectorized"])
        for call in calls:
            self.assertEqual({k: v for k, v in call.items() if k != "implementation"},
                             dict(alpha=.25, top_k=3, k_drug=1, k_protein=2, q=2, adaptive=True))
        self.assertEqual([(r["repetition"], r["implementation"], r["order_in_repetition"])
                          for r in result["repetitions"]],
                         [(1, "loop", 1), (1, "vectorized", 2), (2, "vectorized", 1),
                          (2, "loop", 2), (3, "loop", 1), (3, "vectorized", 2)])

    def test_mismatching_implementations_fail_before_timing(self):
        original = efficiency.score_voting

        def corrupted(*args, **kwargs):
            scores, info = original(*args, **kwargs)
            if kwargs["implementation"] == "vectorized":
                scores = scores + .25
            return scores, info

        with mock.patch.object(efficiency, "score_voting", side_effect=corrupted) as scoring:
            with self.assertRaisesRegex(RuntimeError, "disagree"):
                efficiency.compare_implementations(self.visible, self.data, repeats=3)
        self.assertEqual(scoring.call_count, 2)

    def test_single_repeat_has_no_sample_standard_deviation(self):
        result = efficiency.compare_implementations(self.visible, self.data, repeats=1,
                                                     k_drug=1, k_protein=1)
        self.assertTrue(all(row["std_seconds"] is None for row in result["rows"]))
        self.assertEqual(len(result["repetitions"]), 2)

    def test_invalid_repeats_and_active_tracing_rejected(self):
        for value in [0, -1, True, 1.5]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                efficiency.compare_implementations(self.visible, self.data, repeats=value)
        with mock.patch.object(efficiency.tracemalloc, "is_tracing", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "tracemalloc"):
                efficiency.compare_implementations(self.visible, self.data)

    def test_standalone_nr_cli_saves_reproducible_config_and_rejects_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "efficiency"
            command = [sys.executable, "-B", str(ROOT / "source/benchmark_efficiency.py"),
                       "--datasets", "nr", "--seed", "7", "--repeats", "2", "--top-k", "3",
                       "--k-drug", "2", "--k-protein", "1", "--output", str(output)]
            result = subprocess.run(command, cwd=temporary, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            config = json.loads((output / "config.json").read_text())
            self.assertFalse(config["memory_tracing"])
            self.assertEqual(config["parameters"]["k_drug"], 2)
            self.assertEqual(config["parameters"]["k_protein"], 1)
            self.assertEqual(len(config["input_files"]["nr"]), 4)
            self.assertTrue(all(set(entry) == {"file", "bytes", "sha256"}
                                for entry in config["input_files"]["nr"]))
            self.assertNotIn(str(ROOT), json.dumps(config))
            with (output / "metrics.csv").open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            with (output / "repetitions.csv").open(newline="") as handle:
                repetitions = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(repetitions), 4)
            self.assertEqual({r["implementation"] for r in rows}, {"loop", "vectorized"})
            self.assertTrue(all(r["verified_allclose"] == "True" for r in rows))
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status, {"status": "complete", "datasets": 1, "timed_scores": 4})
            repeated = subprocess.run(command, cwd=temporary, text=True, capture_output=True)
            self.assertNotEqual(repeated.returncode, 0)
            self.assertEqual(json.loads((output / "status.json").read_text()), status)


if __name__ == "__main__":
    unittest.main()
