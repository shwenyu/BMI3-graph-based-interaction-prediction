"""End-to-end checks against saved arrays and independently repeated metrics."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from evaluation import evaluate
from scoring import drug_only
from data import load_dataset
from summarize_results import summarize


def table(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


class WorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.base = Path(cls.temp.name)
        config = json.loads((ROOT / "configs/experiments.json").read_text())
        config.update(datasets=["nr"], seeds=[7, 8], modes=["random", "drug", "protein"],
                      test_fractions={"random": [.2], "drug": [.2], "protein": [.2]},
                      alpha_grid=[.5], top_k_grid=[2], q_grid=[1.0], restart_grid=[.5],
                      methods=["random", "target-degree", "drug-only", "protein-only", "two-sided",
                               "two-sided-topk", "two-sided-power", "adaptive", "rwr", "rwr-topk"])
        cls.config_path = cls.base / "config.json"
        cls.config_path.write_text(json.dumps(config))
        cls.output = cls.base / "run"
        cls.command = [sys.executable, "-B", str(ROOT / "source/run.py"), "--benchmark",
                       "--config", str(cls.config_path), "--input", str(ROOT / "input"),
                       "--output", str(cls.output)]
        result = subprocess.run(cls.command, cwd=cls.base, capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_completed_outputs_and_recomputed_metrics(self):
        status = json.loads((self.output / "status.json").read_text())
        self.assertEqual(status, dict(status="complete", conditions=6, evaluations=60))
        for name in ["config.json", "environment.json", "input_manifest.json", "data_audit.json", "summary.csv"]:
            self.assertTrue((self.output / name).is_file(), name)
        rows = table(self.output / "metrics.csv")
        self.assertEqual(len(rows), 60)
        for path in self.output.rglob("split.npz"):
            with np.load(path, allow_pickle=False) as split, np.load(path.parent / "scores.npz") as scores:
                self.assertFalse(np.any(split["train"] & split["test"]))
                self.assertFalse(np.any(split["validation"] & split["test"]))
                self.assertFalse(np.any(split["test_candidates"] & (split["train"] | split["validation"])))
                for row in table(path.parent / "metrics.csv"):
                    recomputed, _, _ = evaluate(scores[row["method"]], split["test"], split["test_candidates"],
                                               tuple(split["proteins"]), top_n=10)
                    self.assertAlmostEqual(float(row["ap"]), recomputed["ap"])
                    self.assertAlmostEqual(float(row["auroc"]), recomputed["auroc"])
                    self.assertAlmostEqual(float(row["macro_top_recall"]), recomputed["macro_top_recall"])
        summaries = table(self.output / "summary.csv")
        self.assertEqual(len(summaries), 30)
        self.assertTrue(all(int(row["repetitions"]) == 2 for row in summaries))

    def test_never_overwrite_existing_run(self):
        result = subprocess.run(self.command, cwd=self.base, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(table(self.output / "metrics.csv")), 60)

    def test_saved_metadata_excludes_host_identity_and_paths(self):
        environment = json.loads((self.output / "environment.json").read_text())
        for key in ("executable", "platform", "git_commit", "command", "created_utc"):
            self.assertNotIn(key, environment)
        self.assertRegex(environment["python"], r"^\d+\.\d+\.\d+$")
        manifest = json.loads((self.output / "input_manifest.json").read_text())
        for entries in manifest.values():
            for entry in entries:
                self.assertNotIn("path", entry)
        for name in ("config.json", "environment.json", "input_manifest.json"):
            text = (self.output / name).read_text()
            for private_path in (str(ROOT), str(self.base), str(Path.home())):
                self.assertNotIn(private_path, text)

    def test_summary_rejects_duplicate_seed_and_keeps_protocols_separate(self):
        rows = table(self.output / "metrics.csv")
        with self.assertRaises(ValueError):
            summarize([rows[0], rows[0]])
        changed = dict(rows[0], protocol_hash="a-different-protocol")
        summary = summarize([rows[0], changed])
        self.assertEqual(len(summary), 2)
        self.assertTrue(all(row["ap_std"] is None for row in summary))

    def test_restored_validation_is_explicit_and_scores_match(self):
        output = self.base / "restored"
        result = subprocess.run([sys.executable, "-B", str(ROOT / "source/run.py"),
            "--dataset", "nr", "--seed", "7", "--methods", "drug-only", "--restore-validation",
            "--output", str(output)], cwd=self.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        data = load_dataset(ROOT / "input", "nr")
        path = next(output.rglob("split.npz"))
        with np.load(path) as split, np.load(path.parent / "scores.npz") as scores:
            expected = drug_only(split["train"] | split["validation"], data.drug_similarity, ids=data.drugs)
            np.testing.assert_allclose(scores["drug-only"], expected)
        self.assertEqual(table(output / "metrics.csv")[0]["restore_validation"], "True")

    def test_plotting_real_saved_results(self):
        result = subprocess.run([sys.executable, "-B", str(ROOT / "source/plot_results.py"),
                                 "--input", str(self.output), "--curves"],
                                cwd=self.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        images = list((self.output / "figures").glob("*.png"))
        self.assertEqual(len(images), 12)
        self.assertTrue(all(p.stat().st_size > 1000 for p in images))

    def test_close_fractions_do_not_collide(self):
        config = json.loads(self.config_path.read_text())
        config.update(seeds=[7], modes=["random"], methods=["random"],
                      test_fractions={"random": [.10000001, .10000002]})
        config_path = self.base / "close_fractions.json"
        config_path.write_text(json.dumps(config))
        output = self.base / "close_fractions"
        result = subprocess.run([sys.executable, "-B", str(ROOT / "source/run.py"),
            "--benchmark", "--config", str(config_path), "--output", str(output)],
            cwd=self.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(len(list(output.rglob("split.npz"))), 2)

    def test_nonconverged_rwr_cannot_be_reported_as_complete(self):
        config = json.loads(self.config_path.read_text())
        config.update(seeds=[7], modes=["random"], methods=["rwr"], rwr_max_iterations=1)
        config_path = self.base / "unconverged.json"
        config_path.write_text(json.dumps(config))
        output = self.base / "unconverged"
        result = subprocess.run([sys.executable, "-B", str(ROOT / "source/run.py"),
            "--benchmark", "--config", str(config_path), "--output", str(output)],
            cwd=self.base, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        status = json.loads((output / "status.json").read_text())
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["completed_evaluations"], 0)
        self.assertTrue(list(output.rglob("nonconvergence.json")))


if __name__ == "__main__":
    unittest.main()
