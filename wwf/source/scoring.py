"""Similarity-weighted voting and visible-graph baselines for DTI ranking.

All functions receive only the currently visible interaction matrix. Hidden
labels, validation masks and test masks are deliberately absent from this API.
"""
from numbers import Integral

import numpy as np


def _visible_matrix(visible):
    """Validate a binary drug-row/protein-column graph without mutating it."""
    graph = np.asarray(visible)
    if graph.ndim != 2 or min(graph.shape) < 1:
        raise ValueError("visible must be a nonempty two-dimensional matrix")
    if not np.issubdtype(graph.dtype, np.number) and graph.dtype != np.bool_:
        raise ValueError("visible must contain numeric or boolean values")
    if not np.isfinite(graph).all() or not np.isin(graph, [0, 1]).all():
        raise ValueError("visible must contain only finite binary values")
    return graph.astype(float, copy=False)


def _identifiers(ids, count):
    if ids is None:
        return np.asarray([str(i) for i in range(count)])
    values = np.asarray(tuple(ids))
    if values.ndim != 1 or len(values) != count:
        raise ValueError("Identifier count must match the similarity matrix")
    values = values.astype(str)
    if len(set(values.tolist())) != count:
        raise ValueError("Identifiers must be unique")
    return values


def prepare_weights(similarity, ids, top_k=None, q=1.0):
    """Return nonnegative neighbour weights, excluding self similarity.

    Keep at most ``top_k`` strictly positive neighbours per row. Ties use
    ascending identifier order, independent of input row order and labels.
    The positive power ``q`` is applied after selection; no input is mutated.
    """
    matrix = np.asarray(similarity, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not len(matrix):
        raise ValueError("similarity must be a nonempty square matrix")
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Similarity weights must be finite and nonnegative")
    identifiers = _identifiers(ids, len(matrix))
    if top_k is not None and (not isinstance(top_k, Integral) or isinstance(top_k, bool) or top_k < 1):
        raise ValueError("top_k must be a positive integer or None")
    if not np.isscalar(q) or not np.isfinite(q) or q <= 0:
        raise ValueError("q must be positive and finite")
    weights = matrix.copy()
    np.fill_diagonal(weights, 0.0)
    if top_k is not None and top_k < len(matrix) - 1:
        filtered = np.zeros_like(weights)
        for i, row in enumerate(weights):
            candidates = np.flatnonzero(row > 0)
            order = np.lexsort((identifiers[candidates], -row[candidates]))
            selected = candidates[order[:top_k]]
            filtered[i, selected] = row[selected]
        weights = filtered
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        weights = np.power(weights, float(q))
    if not np.isfinite(weights).all() or not np.isfinite(weights.sum(axis=1)).all():
        raise ValueError("Powered similarity weights overflow; rescale input similarities")
    return weights


def _weighted_vote(visible, weights, implementation):
    if implementation not in ("vectorized", "loop"):
        raise ValueError("implementation must be 'vectorized' or 'loop'")
    totals = weights.sum(axis=1)
    if implementation == "vectorized":
        votes = weights @ visible
    else:
        # A direct row/neighbor accumulation supplies an equivalent slower
        # implementation for correctness and efficiency comparisons.
        votes = np.zeros(visible.shape, dtype=float)
        for query, row in enumerate(weights):
            for neighbor in np.flatnonzero(row):
                votes[query] += row[neighbor] * visible[neighbor]
    return np.divide(votes, totals[:, None], out=np.zeros_like(votes), where=totals[:, None] > 0)


def drug_only(visible, similarity, ids=None, top_k=None, q=1.0, implementation="vectorized"):
    """Score targets using similarity-weighted votes from other drugs."""
    graph = _visible_matrix(visible)
    weights = prepare_weights(similarity, ids, top_k=top_k, q=q)
    if len(weights) != graph.shape[0]:
        raise ValueError("Drug similarity dimensions do not match visible rows")
    return _weighted_vote(graph, weights, implementation)


def protein_only(visible, similarity, ids=None, top_k=None, q=1.0, implementation="vectorized"):
    """Score targets using the query drug's links to similar proteins."""
    graph = _visible_matrix(visible)
    weights = prepare_weights(similarity, ids, top_k=top_k, q=q)
    if len(weights) != graph.shape[1]:
        raise ValueError("Protein similarity dimensions do not match visible columns")
    return _weighted_vote(graph.T, weights, implementation).T


def two_sided(drug_scores, protein_scores, alpha=0.5):
    """Return ``alpha * drug_scores + (1-alpha) * protein_scores``."""
    if not np.isscalar(alpha) or not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    left, right = np.asarray(drug_scores, dtype=float), np.asarray(protein_scores, dtype=float)
    if left.ndim != 2 or left.shape != right.shape:
        raise ValueError("Both score matrices must be two-dimensional and equally shaped")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("Score matrices must contain finite values")
    return float(alpha) * left + (1.0 - float(alpha)) * right


def voting_components(visible, drug_similarity, protein_similarity, drug_ids, protein_ids,
                      top_k=None, q=1.0, implementation="vectorized",
                      k_drug=None, k_protein=None):
    """Compute reusable component scores and evidence flags from a visible graph.

    Explicit side-specific neighbourhood sizes override the shared ``top_k``;
    a side-specific None uses that legacy fallback. Return independent score,
    availability, degree and denominator arrays suitable for cached fusion and
    candidate explanations. These arrays do not contain hidden labels.
    """
    graph = _visible_matrix(visible)
    kd = top_k if k_drug is None else k_drug
    kp = top_k if k_protein is None else k_protein
    wd = prepare_weights(drug_similarity, drug_ids, top_k=kd, q=q)
    wp = prepare_weights(protein_similarity, protein_ids, top_k=kp, q=q)
    if len(wd) != graph.shape[0] or len(wp) != graph.shape[1]:
        raise ValueError("Similarity dimensions do not match visible interactions")
    sd = _weighted_vote(graph, wd, implementation)
    sp = _weighted_vote(graph.T, wp, implementation).T
    drug_degree, protein_degree = graph.sum(axis=1), graph.sum(axis=0)
    drug_weight_sum, protein_weight_sum = wd.sum(axis=1), wp.sum(axis=1)
    drug_available = (drug_weight_sum > 0)[:, None] & (protein_degree > 0)[None, :]
    protein_available = (drug_degree > 0)[:, None] & (protein_weight_sum > 0)[None, :]
    return {
        "drug_scores": sd,
        "protein_scores": sp,
        "drug_available": drug_available,
        "protein_available": protein_available,
        "drug_degree": drug_degree,
        "protein_degree": protein_degree,
        "drug_weight_sum": drug_weight_sum,
        "protein_weight_sum": protein_weight_sum,
        "parameters": {
            "implementation": implementation,
            "top_k": None if top_k is None else int(top_k),
            "k_drug": None if kd is None else int(kd),
            "k_protein": None if kp is None else int(kp),
            "q": float(q),
        },
    }


def fuse_components(components, alpha=0.5, adaptive=False):
    """Fuse cached voting components, returning scores and scalar diagnostics.

    Adaptive fusion uses the sole available side at full weight, zero if neither
    is available, and fixed fusion otherwise. An available side's zero vote is
    valid evidence. Component arrays and flags are never modified.
    """
    if not isinstance(adaptive, (bool, np.bool_)):
        raise ValueError("adaptive must be a boolean")
    sd = np.asarray(components["drug_scores"], dtype=float)
    sp = np.asarray(components["protein_scores"], dtype=float)
    scores = two_sided(sd, sp, alpha)
    flags = []
    for key in ("drug_available", "protein_available"):
        value = np.asarray(components[key])
        if value.shape != scores.shape or not np.isin(value, [0, 1]).all():
            raise ValueError("Evidence flags must be binary arrays matching component scores")
        flags.append(value.astype(bool, copy=False))
    drug_available, protein_available = flags
    if adaptive:
        scores = np.where(drug_available & ~protein_available, sd, scores)
        scores = np.where(protein_available & ~drug_available, sp, scores)
        scores = np.where(~drug_available & ~protein_available, 0.0, scores)
    parameters = components["parameters"]
    info = {
        "implementation": parameters["implementation"],
        "adaptive": bool(adaptive),
        "alpha": float(alpha),
        "top_k": parameters["top_k"],
        "k_drug": parameters["k_drug"],
        "k_protein": parameters["k_protein"],
        "q": parameters["q"],
        "drug_zero_denominators": int((components["drug_weight_sum"] == 0).sum()),
        "protein_zero_denominators": int((components["protein_weight_sum"] == 0).sum()),
        "drug_unavailable_pairs": int((~drug_available).sum()),
        "protein_unavailable_pairs": int((~protein_available).sum()),
        "both_unavailable_pairs": int((~drug_available & ~protein_available).sum()),
        "drug_only_available_pairs": int((drug_available & ~protein_available).sum()),
        "protein_only_available_pairs": int((protein_available & ~drug_available).sum()),
    }
    return scores, info


def score_voting(visible, drug_similarity, protein_similarity, drug_ids, protein_ids,
                 alpha=0.5, top_k=None, q=1.0, adaptive=False, implementation="vectorized",
                 k_drug=None, k_protein=None):
    """Compute fixed or availability-aware two-sided voting scores.

    Drug-side evidence is unavailable if its neighbour weight sum is zero or
    the candidate protein has no visible interaction. Protein-side evidence is
    unavailable if its neighbour weight sum is zero or the query drug has no
    visible interaction. Explicit k_drug/k_protein override shared top_k.
    """
    components = voting_components(visible, drug_similarity, protein_similarity,
                                   drug_ids, protein_ids, top_k=top_k, q=q,
                                   implementation=implementation,
                                   k_drug=k_drug, k_protein=k_protein)
    return fuse_components(components, alpha=alpha, adaptive=adaptive)


def target_degree(visible):
    """Rank every drug's candidates by the candidate target's visible degree."""
    graph = _visible_matrix(visible)
    return np.broadcast_to(graph.sum(axis=0), graph.shape).copy()


def random_scores(shape, seed=42):
    """Return reproducible independent uniform scores without global RNG state."""
    if len(shape) != 2 or any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in shape):
        raise ValueError("shape must contain two positive integer dimensions")
    if not isinstance(seed, Integral) or isinstance(seed, bool) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return np.random.default_rng(seed).random(shape)
