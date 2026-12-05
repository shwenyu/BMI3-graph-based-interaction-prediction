"""Independent examples for voting, evidence fallback and restart walks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from scoring import (prepare_weights, drug_only, protein_only, two_sided,
                     score_voting, target_degree, random_scores,
                     voting_components, fuse_components)
from rwr import random_walk_scores


class VotingTests(unittest.TestCase):
    def setUp(self):
        self.visible = np.array([[1, 0], [0, 1], [0, 0]], dtype=bool)
        self.sd = np.array([[1, .8, .2], [.8, 1, .4], [.2, .4, 1]])
        self.sp = np.array([[1, .5], [.5, 1]])
        self.drugs = ("d0", "d1", "d2")
        self.proteins = ("p0", "p1")

    def test_hand_calculated_drug_votes(self):
        expected = [[0, .8], [2 / 3, 0], [1 / 3, 2 / 3]]
        np.testing.assert_allclose(drug_only(self.visible, self.sd), expected)

    def test_hand_calculated_protein_votes(self):
        expected = [[0, 1], [1, 0], [0, 0]]
        np.testing.assert_allclose(protein_only(self.visible, self.sp), expected)

    def test_fixed_fusion(self):
        scores, info = score_voting(self.visible, self.sd, self.sp, self.drugs, self.proteins)
        np.testing.assert_allclose(scores, [[0, .9], [5 / 6, 0], [1 / 6, 1 / 3]])
        self.assertEqual(info["protein_unavailable_pairs"], 2)
        self.assertEqual(info["drug_zero_denominators"], 0)

    def test_adaptive_fallback_for_cold_drug(self):
        scores, info = score_voting(self.visible, self.sd, self.sp,
                                    self.drugs, self.proteins, adaptive=True)
        np.testing.assert_allclose(scores[2], [1 / 3, 2 / 3])
        self.assertEqual(info["drug_only_available_pairs"], 2)

    def test_adaptive_fallback_for_cold_target(self):
        # Target p2 has no visible edge, but each warm drug can vote through p0/p1.
        visible = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        sp = np.array([[1, .5, .2], [.5, 1, .8], [.2, .8, 1]])
        scores, info = score_voting(visible, self.sd, sp, self.drugs,
                                    ("p0", "p1", "p2"), adaptive=True)
        self.assertAlmostEqual(scores[0, 2], .2)
        self.assertAlmostEqual(scores[1, 2], .8)
        self.assertEqual(scores[2, 2], 0)
        self.assertEqual(info["both_unavailable_pairs"], 1)

    def test_available_zero_vote_remains_zero_evidence(self):
        # For (d0,p1), both sides are available, but no neighbour supports p1
        # on the drug side. Adaptive fusion must not replace it by the other side.
        visible = np.eye(3, dtype=bool)
        sd = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1]])
        sp = np.ones((3, 3))
        fixed, _ = score_voting(visible, sd, sp, self.drugs, self.drugs)
        adaptive, _ = score_voting(visible, sd, sp, self.drugs, self.drugs, adaptive=True)
        self.assertAlmostEqual(fixed[0, 1], .25)
        self.assertEqual(adaptive[0, 1], fixed[0, 1])

    def test_zero_denominators(self):
        scores = drug_only(self.visible, np.eye(3))
        np.testing.assert_array_equal(scores, np.zeros((3, 2)))
        scores, info = score_voting(self.visible, np.eye(3), np.eye(2),
                                    self.drugs, self.proteins, adaptive=True)
        np.testing.assert_array_equal(scores, np.zeros((3, 2)))
        self.assertEqual(info["both_unavailable_pairs"], 6)

    def test_identifier_ties_and_power(self):
        similarity = np.array([[1, .5, .5], [.5, 1, .8], [.5, .8, 1]])
        weights = prepare_weights(similarity, ("query", "z", "a"), top_k=1, q=2)
        self.assertEqual(weights[0, 1], 0)
        self.assertEqual(weights[0, 2], .25)
        self.assertEqual(weights[1, 2], .8 ** 2)
        np.testing.assert_array_equal(np.diag(weights), 0)
        np.testing.assert_array_equal(np.diag(similarity), 1)

    def test_topk_ties_are_permutation_invariant(self):
        s = np.ones((4, 4))
        ids = ("d", "c", "a", "b")
        order = np.array([2, 0, 3, 1])
        w = prepare_weights(s, ids, top_k=1)
        permuted = prepare_weights(s[np.ix_(order, order)],
                                    tuple(ids[i] for i in order), top_k=1)
        np.testing.assert_array_equal(permuted, w[np.ix_(order, order)])

    def test_loop_vectorized_equivalence(self):
        rng = np.random.default_rng(7)
        graph = rng.random((7, 5)) < .3
        sd, sp = rng.random((7, 7)), rng.random((5, 5))
        drugs, proteins = tuple(map(str, range(7))), tuple(map(str, range(5)))
        for adaptive in (False, True):
            for top_k in (None, 2):
                a, _ = score_voting(graph, sd, sp, drugs, proteins, alpha=.25,
                                    top_k=top_k, q=2, adaptive=adaptive, implementation="loop")
                b, _ = score_voting(graph, sd, sp, drugs, proteins, alpha=.25,
                                    top_k=top_k, q=2, adaptive=adaptive, implementation="vectorized")
                np.testing.assert_allclose(a, b, rtol=1e-14, atol=1e-14)

    def test_visible_degree_baseline_and_random(self):
        graph = np.array([[1, 1], [0, 1], [0, 0]])
        np.testing.assert_array_equal(target_degree(graph), [[1, 2], [1, 2], [1, 2]])
        np.testing.assert_array_equal(random_scores((3, 2), 42), random_scores((3, 2), 42))
        self.assertFalse(np.array_equal(random_scores((3, 2), 42), random_scores((3, 2), 43)))

    def test_does_not_mutate_inputs(self):
        graph, sd, sp = self.visible.copy(), self.sd.copy(), self.sp.copy()
        score_voting(self.visible, self.sd, self.sp, self.drugs, self.proteins, top_k=1, q=2)
        np.testing.assert_array_equal(self.visible, graph)
        np.testing.assert_array_equal(self.sd, sd)
        np.testing.assert_array_equal(self.sp, sp)

    def test_independent_neighborhood_sizes_match_hand_calculation(self):
        graph = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 0]])
        sp = np.array([[1, .2, .8], [.2, 1, .4], [.8, .4, 1]])
        components = voting_components(graph, self.sd, sp, self.drugs, self.drugs,
                                       k_drug=1, k_protein=2)
        np.testing.assert_allclose(components["drug_scores"], [[0, 1, 0], [1, 0, 0], [0, 1, 0]])
        np.testing.assert_allclose(components["protein_scores"],
                                   [[0, 1/3, 2/3], [.2, 0, 1/3], [0, 0, 0]])
        np.testing.assert_array_equal(components["drug_available"],
                                      [[True, True, False]] * 3)
        np.testing.assert_array_equal(components["protein_available"],
                                      [[True] * 3, [True] * 3, [False] * 3])
        np.testing.assert_array_equal(components["drug_degree"], [1, 1, 0])
        np.testing.assert_array_equal(components["protein_degree"], [1, 1, 0])
        self.assertEqual(components["parameters"]["k_drug"], 1)
        self.assertEqual(components["parameters"]["k_protein"], 2)

    def test_side_overrides_and_shared_fallback(self):
        graph = np.eye(3, dtype=bool)
        args = (graph, self.sd, self.sd, self.drugs, self.drugs)
        explicit, info = score_voting(*args, k_drug=1, k_protein=2)
        drug_override, left_info = score_voting(*args, top_k=2, k_drug=1)
        protein_override, right_info = score_voting(*args, top_k=1, k_protein=2)
        np.testing.assert_array_equal(explicit, drug_override)
        np.testing.assert_array_equal(explicit, protein_override)
        for item in (info, left_info, right_info):
            self.assertEqual((item["k_drug"], item["k_protein"]), (1, 2))
        shared, _ = score_voting(*args, top_k=1)
        separate, _ = score_voting(*args, k_drug=1, k_protein=1)
        np.testing.assert_array_equal(shared, separate)

    def test_cached_fusion_matches_wrapper_without_mutating_components(self):
        components = voting_components(self.visible, self.sd, self.sp,
                                       self.drugs, self.proteins,
                                       k_drug=1, k_protein=1, q=2)
        before = {key: value.copy() if isinstance(value, np.ndarray) else dict(value)
                  for key, value in components.items()}
        for alpha in (0, .25, .5, 1):
            for adaptive in (False, True):
                cached, cached_info = fuse_components(components, alpha=alpha, adaptive=adaptive)
                direct, direct_info = score_voting(self.visible, self.sd, self.sp,
                    self.drugs, self.proteins, k_drug=1, k_protein=1, q=2,
                    alpha=alpha, adaptive=adaptive)
                np.testing.assert_array_equal(cached, direct)
                self.assertEqual(cached_info, direct_info)
                self.assertTrue(all(np.isscalar(v) or v is None for v in cached_info.values()))
        for key, value in components.items():
            if isinstance(value, np.ndarray):
                np.testing.assert_array_equal(value, before[key])
            else:
                self.assertEqual(value, before[key])

    def test_cached_fusion_rejects_invalid_evidence_flags(self):
        components = voting_components(self.visible, self.sd, self.sp,
                                       self.drugs, self.proteins)
        with self.assertRaises(ValueError):
            fuse_components(components, adaptive="yes")
        for invalid in (np.ones((1, 1)), np.full(self.visible.shape, 2)):
            malformed = dict(components, drug_available=invalid)
            with self.assertRaises(ValueError):
                fuse_components(malformed)

    def test_invalid_parameters_and_graphs(self):
        for k in (0, -1, 1.5, True):
            with self.assertRaises(ValueError):
                prepare_weights(self.sd, self.drugs, top_k=k)
        for q in (0, -1, float("inf"), float("nan")):
            with self.assertRaises(ValueError):
                prepare_weights(self.sd, self.drugs, q=q)
        for a in (-.1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                two_sided(np.zeros((1, 1)), np.zeros((1, 1)), a)
        with self.assertRaises(ValueError):
            prepare_weights(self.sd, ("same", "same", "same"))
        with self.assertRaises(ValueError):
            drug_only([[2, 0], [0, 1]], np.eye(2))
        with self.assertRaises(ValueError):
            drug_only(self.visible, self.sp)
        with self.assertRaises(ValueError):
            protein_only(self.visible, self.sp, implementation="unknown")


class RestartWalkTests(unittest.TestCase):
    def test_single_edge_stationary_probability(self):
        # A two-node alternating walk with restart r has target mass (1-r)/(2-r).
        for restart in (.2, .5, .8):
            scores, info = random_walk_scores([[1]], [[1]], [[1]], ("d",), ("p",),
                                              restart=restart, tolerance=1e-12)
            self.assertTrue(info["converged"])
            self.assertAlmostEqual(scores[0, 0], (1 - restart) / (2 - restart), places=11)
            self.assertLess(info["max_mass_error"], 1e-12)

    def test_isolated_nodes_have_self_loops(self):
        scores, info = random_walk_scores([[0]], [[1]], [[1]], ("d",), ("p",))
        np.testing.assert_array_equal(scores, [[0]])
        self.assertTrue(info["converged"])
        self.assertEqual(info["iterations"], 1)
        self.assertEqual(info["isolated_drugs"], 1)
        self.assertEqual(info["isolated_proteins"], 1)
        self.assertEqual(info["max_mass_error"], 0)

    def test_nonconvergence_is_reported(self):
        scores, info = random_walk_scores([[1]], [[1]], [[1]], ("d",), ("p",),
                                          max_iterations=1, tolerance=1e-12)
        self.assertFalse(info["converged"])
        self.assertEqual(info["iterations"], 1)
        self.assertAlmostEqual(scores[0, 0], .5)
        self.assertAlmostEqual(info["max_l1_residual"], 1)

    def test_topk_union_and_full_probability_conservation(self):
        sd = np.array([[1, .9, .8], [.9, 1, .1], [.8, .1, 1]])
        graph = np.array([[1, 0], [0, 1], [0, 0]])
        scores, info = random_walk_scores(graph, sd, np.ones((2, 2)),
                                          ("d0", "d1", "d2"), ("p0", "p1"), top_k=1)
        # d0 selects d1, d1 selects d0, d2 selects d0: union retains two edges.
        self.assertEqual(info["similarity_union_edges_drug"], 2)
        self.assertEqual(scores.shape, (3, 2))
        self.assertTrue(info["converged"])
        self.assertLess(info["max_mass_error"], 1e-12)
        self.assertTrue((scores >= 0).all())
        self.assertTrue((scores.sum(axis=1) <= 1).all())
        self.assertGreater(scores[2].sum(), 0)

    def test_block_implementation_matches_dense_closed_form(self):
        graph = np.array([[1, 0], [0, 1]], dtype=float)
        sd = np.array([[1, .3], [.3, 1]])
        sp = np.array([[1, .7], [.7, 1]])
        restart = .4
        scores, info = random_walk_scores(graph, sd, sp, ("d0", "d1"), ("p0", "p1"),
                                          restart=restart, eta_drug=2, eta_protein=3,
                                          tolerance=1e-12)
        # Independent exact solution of P = (1-r) P T + r E.
        w = np.array([[0, .6, 1, 0], [.6, 0, 0, 1],
                      [1, 0, 0, 2.1], [0, 1, 2.1, 0]])
        transition = w / w.sum(axis=1, keepdims=True)
        exact = restart * np.eye(4)[:2] @ np.linalg.inv(np.eye(4) - (1-restart) * transition)
        np.testing.assert_allclose(scores, exact[:, 2:], atol=1e-11)
        self.assertTrue(info["converged"])

    def test_invalid_walk_parameters(self):
        args = ([[1]], [[1]], [[1]], ("d",), ("p",))
        for kwargs in ({"restart": 0}, {"restart": 1}, {"tolerance": 0},
                       {"eta_drug": -1}, {"eta_protein": float("nan")},
                       {"max_iterations": 0}, {"max_iterations": True}):
            with self.assertRaises(ValueError):
                random_walk_scores(*args, **kwargs)

    def test_independent_walk_neighborhoods_match_exact_union_graph(self):
        graph = np.eye(3)
        similarity = np.array([[1, .9, .8], [.9, 1, .1], [.8, .1, 1]])
        ids = ("n0", "n1", "n2")
        scores, info = random_walk_scores(graph, similarity, similarity, ids, ids,
                                          k_drug=1, k_protein=2, tolerance=1e-12)
        # Drug union keeps edges 0-1 and 0-2; protein k=2 keeps all three.
        drug_block = np.array([[0, .9, .8], [.9, 0, 0], [.8, 0, 0]])
        protein_block = similarity.copy()
        np.fill_diagonal(protein_block, 0)
        w = np.block([[drug_block, graph], [graph.T, protein_block]])
        transition = w / w.sum(axis=1, keepdims=True)
        exact = .5 * np.eye(6)[:3] @ np.linalg.inv(np.eye(6) - .5 * transition)
        np.testing.assert_allclose(scores, exact[:, 3:], atol=1e-11)
        self.assertEqual(info["similarity_union_edges_drug"], 2)
        self.assertEqual(info["similarity_union_edges_protein"], 3)
        self.assertEqual((info["k_drug"], info["k_protein"]), (1, 2))
        self.assertTrue(info["converged"])
        self.assertLess(info["max_mass_error"], 1e-12)

    def test_walk_side_overrides_preserve_shared_fallback(self):
        graph = np.eye(3)
        similarity = np.array([[1, .9, .8], [.9, 1, .1], [.8, .1, 1]])
        ids = ("n0", "n1", "n2")
        args = (graph, similarity, similarity, ids, ids)
        independent, _ = random_walk_scores(*args, k_drug=1, k_protein=2)
        left, _ = random_walk_scores(*args, top_k=2, k_drug=1)
        right, _ = random_walk_scores(*args, top_k=1, k_protein=2)
        np.testing.assert_array_equal(independent, left)
        np.testing.assert_array_equal(independent, right)
        shared, _ = random_walk_scores(*args, top_k=1)
        separate, _ = random_walk_scores(*args, k_drug=1, k_protein=1)
        np.testing.assert_array_equal(shared, separate)


if __name__ == "__main__":
    unittest.main()
