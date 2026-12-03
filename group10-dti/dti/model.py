"""Weighted nearest-neighbour voting and its evidence paths."""
import numpy as np


def topk_weights(similarity, k=None, q=1.0):
    if (k is not None and (not isinstance(k, (int, np.integer)) or k < 1)
            or not np.isfinite(q) or q < 0):
        raise ValueError("Expected k >= 1 or None, and finite q >= 0")
    similarity = np.array(similarity, dtype=float, copy=True)
    if (similarity.ndim != 2 or similarity.shape[0] != similarity.shape[1]
            or not np.isfinite(similarity).all() or (similarity < 0).any()):
        raise ValueError("Expected a finite, nonnegative, square similarity matrix")
    np.fill_diagonal(similarity, 0)
    weights = np.zeros_like(similarity)
    for i, row in enumerate(similarity):
        neighbors = np.flatnonzero(row > 0)
        if k is not None:
            neighbors = neighbors[np.argsort(-row[neighbors], kind="stable")[:k]]
        if neighbors.size:
            log_sim = np.log(row[neighbors])
            # Dividing by the maximum before exponentiation preserves normalized weights.
            with np.errstate(over="ignore", under="ignore"):
                powered = np.exp(q * (log_sim - log_sim.max()))
            weights[i, neighbors] = powered / powered.sum()
    return weights


def drug_only(graph, weights):
    return weights @ graph


def protein_only(graph, weights):
    return graph @ np.ascontiguousarray(weights.T)


def two_sided(drug_scores, protein_scores, alpha):
    if not 0 <= alpha <= 1:
        raise ValueError("Expected 0 <= alpha <= 1")
    return alpha * drug_scores + (1 - alpha) * protein_scores


def target_degree(graph):
    return np.broadcast_to(graph.sum(axis=0), graph.shape)


def random_scores(graph, seed):
    return np.random.default_rng(seed).random(graph.shape)


def explain(graph, dataset, wd, wt, i, j, alpha):
    """Return every contributing training edge for one candidate."""
    paths = []
    for side, weights, support, ids, scale in [
        ("drug", wd[i], graph[:, j], dataset.drugs, alpha),
        ("protein", wt[j], graph[i], dataset.targets, 1 - alpha),
    ]:
        neighbors = np.flatnonzero((weights > 0) & support)
        for neighbor in neighbors[np.argsort(-weights[neighbors], kind="stable")]:
            paths.append(dict(side=side, neighbor=ids[neighbor],
                              training_drug=ids[neighbor] if side == "drug" else dataset.drugs[i],
                              training_target=dataset.targets[j] if side == "drug" else ids[neighbor],
                              weight=float(weights[neighbor]),
                              contribution=float(scale * weights[neighbor])))
    return paths
