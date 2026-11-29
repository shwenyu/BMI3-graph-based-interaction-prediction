"""Check cache isolation, candidate explanations and independent CLI neighbours."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from data import load_dataset
from split import make_split
import run


class ImprovementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_dataset(ROOT / "input", "nr")
        cls.config = json.loads((ROOT / "configs/experiments.json").read_text())
        cls.split = make_split(cls.data.interactions, seed=7, test_fraction=.2)

    def test_cache_reuses_components_and_rejects_another_graph(self):
        cache = run.ValidationVotingCache(self.split.train, self.data)
        first = cache.get(self.split.train, self.data, {"alpha": .25}, "vectorized")
        second = cache.get(self.split.train, self.data, {"alpha": .75, "adaptive": True}, "vectorized")
        self.assertIs(first, second)
        self.assertEqual((cache.hits, cache.misses), (1, 1))
        with self.assertRaises(ValueError):
            cache.get(self.split.train | self.split.validation, self.data, {}, "vectorized")

    def test_cached_and_uncached_trials_are_identical(self):
        cache = run.ValidationVotingCache(self.split.train, self.data)
        cached = dict(self.config, _validation_cache=cache)
        for method in ("two-sided", "two-sided-topk", "two-sided-power", "adaptive"):
            for params in run.candidate_parameters(method, self.config):
                left, _ = run.compute_scores(method, self.split.train, self.data, params, self.config, 7)
                right, _ = run.compute_scores(method, self.split.train, self.data, params, cached, 7)
                np.testing.assert_array_equal(left, right)
        self.assertGreater(cache.hits, cache.misses)

    def test_candidate_components_reconstruct_adaptive_scores(self):
        visible = self.split.train.copy()
        visible[0, :] = False
        params = dict(alpha=.25, top_k=2, q=2.0, adaptive=True)
        scores, info = run.compute_scores("adaptive", visible, self.data, params,
                                          dict(self.config, _include_components=True), 7)
        rows = run.top_candidates(scores, np.ones_like(visible), self.data, "adaptive", 10,
                                  visible, info["_components"], adaptive=True)
        for row in rows:
            da, pa = row["drug_evidence_available"], row["protein_evidence_available"]
            expected = .25 * row["drug_score"] + .75 * row["protein_score"]
            if da and not pa:
                expected = row["drug_score"]
            elif pa and not da:
                expected = row["protein_score"]
            elif not da and not pa:
                expected = 0.0
            self.assertAlmostEqual(row["score"], expected)
            self.assertEqual(row["adaptive_fallback"], da != pa)
            self.assertEqual(row["cold_start_drug"], row["visible_drug_degree"] == 0)
        self.assertTrue(any(row["adaptive_fallback"] for row in rows if row["drug"] == self.data.drugs[0]))

    def test_cli_exports_neighbours_subgroups_and_timing_protocol(self):
        methods = ["two-sided-topk", "rwr-topk"]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            result = subprocess.run([sys.executable, "-B", str(ROOT / "source/run.py"),
                "--dataset", "nr", "--seed", "7", "--methods", *methods,
                "--k-drug", "2", "--k-protein", "5", "--output", str(output)],
                cwd=temporary, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            info_path = next(output.rglob("method_info.json"))
            details = json.loads(info_path.read_text())
            for method in details:
                self.assertEqual(details[method]["parameters"]["k_drug"], 2)
                self.assertEqual(details[method]["parameters"]["k_protein"], 5)
            rows = run.read_csv(info_path.parent / "subgroup_metrics.csv")
            self.assertEqual(len(rows), 8)
            for method in methods:
                groups = [row for row in rows if row["method"] == method]
                metrics = next(row for row in run.read_csv(output / "metrics.csv") if row["method"] == method)
                self.assertEqual(sum(int(row["candidate_count"]) for row in groups), int(metrics["candidate_count"]))
                self.assertEqual(sum(int(row["positives"]) for row in groups), int(metrics["positives"]))
            config = json.loads((output / "config.json").read_text())
            self.assertEqual(config["protocol"]["method_order"], methods)
            self.assertIn("validation_cache_policy", config["protocol"])
            self.assertTrue((output / "subgroup_summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
