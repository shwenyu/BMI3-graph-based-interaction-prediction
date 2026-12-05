"""Independent data-alignment and hidden-edge benchmark contract checks."""
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from data import align_square_matrix, load_dataset, read_edge_list, read_matrix
from split import make_split


def write_matrix(path, rows, columns, matrix):
    lines = ["\t" + "\t".join(columns)]
    lines.extend(str(identifier) + "\t" + "\t".join(str(float(v)) for v in values)
                 for identifier, values in zip(rows, matrix))
    path.write_text("\n".join(lines) + "\n")


class DataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.drugs = ("D1", "D2", "D3")
        self.proteins = ("hsa1", "hsa2")
        self.a = np.array([[1, 0], [0, 1], [1, 1]], dtype=bool)
        self.sd = np.array([[1, .2, .3], [.2, 1, .4], [.3, .4, 1]])
        self.sp = np.array([[1, .5], [.5, 1]])
        write_matrix(self.root / "tiny_admat_dgc.txt", self.proteins, self.drugs, self.a.T)
        rp, cp = [2, 0, 1], [1, 2, 0]
        write_matrix(self.root / "tiny_simmat_dc.txt", [self.drugs[i] for i in rp],
                     [self.drugs[i] for i in cp], self.sd[np.ix_(rp, cp)])
        write_matrix(self.root / "tiny_simmat_dg.txt", ["hsa2", "hsa1"], self.proteins,
                     self.sp[[1, 0], :])
        (self.root / "bind_orfhsa_drug_tiny.txt").write_text(
            "hsa:1\tD1\nhsa:2\tD2\nhsa:1\tD3\nhsa:2\tD3\n")

    def test_orientation_and_independent_similarity_permutations(self):
        dataset = load_dataset(self.root, "tiny")
        np.testing.assert_array_equal(dataset.interactions, self.a)
        expected_drug, expected_protein = self.sd.copy(), self.sp.copy()
        np.fill_diagonal(expected_drug, 0)
        np.fill_diagonal(expected_protein, 0)
        np.testing.assert_allclose(dataset.drug_similarity, expected_drug)
        np.testing.assert_allclose(dataset.protein_similarity, expected_protein)
        self.assertEqual(dataset.drugs, self.drugs)
        self.assertEqual(dataset.proteins, self.proteins)
        self.assertEqual(dataset.audit["edges"], 4)
        self.assertEqual(dataset.audit["edge_list_crosscheck"], "passed")

    def test_drug_row_input_supported_without_transposition(self):
        write_matrix(self.root / "tiny_admat_dgc.txt", self.drugs, self.proteins, self.a)
        dataset = load_dataset(self.root, "tiny")
        np.testing.assert_array_equal(dataset.interactions, self.a)
        self.assertEqual(dataset.audit["source_orientation"], "drug_rows")

    def test_manifest_hashes_and_original_files_are_preserved(self):
        before = {p.name: p.read_bytes() for p in self.root.iterdir()}
        dataset = load_dataset(self.root, "tiny")
        self.assertEqual(len(dataset.manifest), 4)
        for entry in dataset.manifest:
            raw = before[entry["file"]]
            self.assertEqual(entry["sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(entry["bytes"], len(raw))
            self.assertEqual((self.root / entry["file"]).read_bytes(), raw)

    def test_symmetrization_and_scaling_are_audited(self):
        raw = np.array([[2, 4, 0], [2, 2, 2], [0, 0, 2]], dtype=float)
        write_matrix(self.root / "tiny_simmat_dc.txt", self.drugs, self.drugs, raw)
        dataset = load_dataset(self.root, "tiny")
        np.testing.assert_allclose(dataset.drug_similarity, [[0, 1, 0], [1, 0, 1/3], [0, 1/3, 0]])
        self.assertEqual(dataset.audit["similarities"]["drug"]["scale_divisor"], 3)
        self.assertEqual(dataset.audit["similarities"]["drug"]["original_max_asymmetry"], 2)

    def test_missing_edge_list_is_explicitly_recorded(self):
        (self.root / "bind_orfhsa_drug_tiny.txt").unlink()
        dataset = load_dataset(self.root, "tiny")
        self.assertEqual(dataset.audit["edge_list_crosscheck"], "not available")
        self.assertEqual(len(dataset.manifest), 3)

    def test_disagreeing_edge_list_is_rejected(self):
        (self.root / "bind_orfhsa_drug_tiny.txt").write_text("hsa:1\tD1\n")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            load_dataset(self.root, "tiny")

    def test_nonbinary_interactions_are_rejected(self):
        values = self.a.astype(float)
        values[0, 0] = .5
        write_matrix(self.root / "tiny_admat_dgc.txt", self.drugs, self.proteins, values)
        with self.assertRaisesRegex(ValueError, "0 or 1"):
            load_dataset(self.root, "tiny")

    def test_negative_and_nonfinite_similarity_rejected(self):
        for invalid in [-.1, np.nan, np.inf]:
            values = self.sd.copy()
            values[0, 1] = invalid
            write_matrix(self.root / "tiny_simmat_dc.txt", self.drugs, self.drugs, values)
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                load_dataset(self.root, "tiny")

    def test_duplicate_and_missing_identifiers_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            align_square_matrix(["D1", "D1"], ["D1", "D2"], np.eye(2), ["D1", "D2"])
        with self.assertRaisesRegex(ValueError, "identifier sets differ"):
            align_square_matrix(["D1", "D3"], ["D1", "D3"], np.eye(2), ["D1", "D2"])

    def test_duplicate_edge_is_rejected_after_identifier_normalization(self):
        path = self.root / "edges.txt"
        path.write_text("hsa:1 D1\nhsa1 D1\n")
        with self.assertRaisesRegex(ValueError, "Duplicate interaction"):
            read_edge_list(path)

    def test_numeric_and_ragged_tables_rejected(self):
        path = self.root / "broken.txt"
        for text in ["\tD1 D2\nhsa1 1 0\nhsa2 0\n", "\tD1 D2\nhsa1 1\n",
                     "\tD1\nhsa1 bad\n", "\tD1\nhsa1 nan\n"]:
            path.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                read_matrix(path)

    def test_real_nr_counts_and_edge_crosscheck(self):
        root = Path(__file__).resolve().parents[1] / "input"
        if not (root / "nr_admat_dgc.txt").exists():
            self.skipTest("Repository NR input is not installed")
        dataset = load_dataset(root, "nr")
        self.assertEqual(dataset.interactions.shape, (54, 26))
        self.assertEqual(int(dataset.interactions.sum()), 90)
        self.assertEqual(dataset.audit["edge_list_crosscheck"], "passed")


class SplitTests(unittest.TestCase):
    def setUp(self):
        # Each entity has positives and background pairs, with a visible cold-start
        # effect under row-wise or column-wise entity holdout.
        self.a = np.array([[int((i + j) % 3 != 0) for j in range(6)] for i in range(6)], dtype=bool)

    def check_partitions(self, split):
        self.assertFalse(np.any(split.train & split.validation))
        self.assertFalse(np.any(split.train & split.test))
        self.assertFalse(np.any(split.validation & split.test))
        np.testing.assert_array_equal(split.train | split.validation | split.test, self.a)
        self.assertTrue(split.validation_candidates[split.validation].all())
        self.assertTrue(split.test_candidates[split.test].all())
        self.assertFalse(np.any(split.validation_candidates & (split.train | split.test)))
        self.assertFalse(np.any(split.test_candidates & (split.train | split.validation)))

    def test_random_partition_and_candidates_have_no_answer_leakage(self):
        split = make_split(self.a, "random", .25, .25, 7)
        self.check_partitions(split)
        np.testing.assert_array_equal(split.validation_candidates, (~self.a) | split.validation)
        np.testing.assert_array_equal(split.test_candidates, (~self.a) | split.test)
        # 24 edges -> 6 test, then floor(18 * .25)=4 validation, 14 visible.
        self.assertEqual((split.train.sum(), split.validation.sum(), split.test.sum()), (14, 4, 6))

    def test_proposal_validation_denominator_is_remaining_edges(self):
        a = np.ones((10, 10), dtype=bool)
        split = make_split(a, "random", .2, .1, 42)
        self.assertEqual((split.train.sum(), split.validation.sum(), split.test.sum()), (72, 8, 20))

    def test_seeded_reproducibility_and_no_input_mutation(self):
        before = self.a.copy()
        first = make_split(self.a, "random", .25, .25, 4)
        same = make_split(self.a, "random", .25, .25, 4)
        different = make_split(self.a, "random", .25, .25, 5)
        for name in ["train", "validation", "test", "validation_candidates", "test_candidates"]:
            np.testing.assert_array_equal(getattr(first, name), getattr(same, name))
        self.assertFalse(np.array_equal(first.test, different.test))
        np.testing.assert_array_equal(before, self.a)

    def test_drug_holdout_keeps_all_labels_of_each_query_hidden(self):
        split = make_split(self.a, "drug", .34, .5, 2)
        self.check_partitions(split)
        rows = split.details["test_entity_indices"]
        val_rows = split.details["validation_entity_indices"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(len(val_rows), 2)
        self.assertFalse(split.train[rows].any())
        self.assertFalse(split.train[val_rows].any())
        np.testing.assert_array_equal(split.test[rows], self.a[rows])
        self.assertFalse(split.test_candidates[[i for i in range(6) if i not in rows]].any())
        self.assertTrue(split.test_candidates[rows].all())
        self.assertEqual(split.details["test_drugs_without_visible_edges"], 2)

    def test_protein_holdout_restricts_candidate_columns(self):
        split = make_split(self.a, "protein", .34, .5, 2)
        self.check_partitions(split)
        columns = split.details["test_entity_indices"]
        self.assertFalse(split.train[:, columns].any())
        np.testing.assert_array_equal(split.test[:, columns], self.a[:, columns])
        self.assertFalse(split.test_candidates[:, [j for j in range(6) if j not in columns]].any())
        self.assertTrue(split.test_candidates[:, columns].all())
        self.assertEqual(split.details["test_proteins_without_visible_edges"], 2)

    def test_empty_positive_entity_partition_is_not_silently_repaired(self):
        a = np.zeros((6, 6), dtype=bool)
        a[0] = True
        with self.assertRaisesRegex(ValueError, "contains no positive edge"):
            make_split(a, "drug", .34, .5, 2)

    def test_invalid_fractions_and_seeds_are_rejected(self):
        for fraction in [0, 1, -.1, np.nan, np.inf, True]:
            with self.subTest(fraction=fraction), self.assertRaises(ValueError):
                make_split(self.a, test_fraction=fraction)
        for seed in [-1, True, .5]:
            with self.subTest(seed=seed), self.assertRaises(ValueError):
                make_split(self.a, seed=seed)
        with self.assertRaisesRegex(ValueError, "empty"):
            make_split(np.eye(3), test_fraction=.1, validation_fraction=.1)
        with self.assertRaises(ValueError):
            make_split(self.a, mode="unsupported")

    def test_nonbinary_and_nonmatrix_inputs_rejected(self):
        for a in [np.array([0, 1, 1]), np.array([[0, .5], [1, 0]]), np.zeros((0, 0))]:
            with self.subTest(shape=a.shape), self.assertRaises(ValueError):
                make_split(a)


if __name__ == "__main__":
    unittest.main()
