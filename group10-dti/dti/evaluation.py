"""Positive-edge holdout and rank metrics with unlabeled background."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    unlabeled: np.ndarray


def split_edges(interactions, validation_fraction, test_fraction, seed):
    if not (0 < validation_fraction and 0 < test_fraction and
            validation_fraction + test_fraction < 1):
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    a = np.asarray(interactions, dtype=bool)
    positives = np.random.default_rng(seed).permutation(np.flatnonzero(a))
    n_val = max(1, int(len(positives) * validation_fraction + 0.5))
    n_test = max(1, int(len(positives) * test_fraction + 0.5))
    if len(positives) <= n_val + n_test or a.all():
        raise ValueError("Need positive edges in all three splits and at least one unlabeled pair")

    def mask(indices):
        result = np.zeros(a.shape, dtype=bool)
        result.flat[indices] = True
        return result

    return Split(mask(positives[n_val + n_test:]), mask(positives[:n_val]),
                 mask(positives[n_val:n_val + n_test]), ~a)


def candidates(positives, unlabeled):
    indices = np.flatnonzero(positives | unlabeled)
    return indices, positives.ravel()[indices]


def ranked(scores):
    """Stable descending order. Inputs follow drug ID, then target ID."""
    return np.argsort(-scores, kind="stable")


def metrics(labels, scores, cutoffs=()):
    """Threshold-grouped AP and tie-aware AUROC, plus stable top-K."""
    labels, scores = np.asarray(labels, dtype=bool), np.asarray(scores, dtype=float)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if not positives or not negatives or not np.isfinite(scores).all():
        raise ValueError("Metrics require finite scores and both classes")
    order = ranked(scores)
    ordered_scores = scores[order]
    cumulative_tp = np.cumsum(labels[order])
    ends = np.r_[np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]), len(order) - 1]
    tp = cumulative_tp[ends]
    fp = ends + 1 - tp
    added_tp = np.diff(tp, prepend=0)
    added_fp = np.diff(fp, prepend=0)
    result = {
        "ap": float((added_tp * tp / (ends + 1)).sum() / positives),
        "auroc": float((added_tp * (negatives - fp + 0.5 * added_fp)).sum() / (positives * negatives)),
    }
    for k in cutoffs:
        effective_k = min(k, len(order))
        hits = cumulative_tp[effective_k - 1]
        result[f"precision@{k}"] = float(hits / effective_k)
        result[f"recall@{k}"] = float(hits / positives)
    return result
