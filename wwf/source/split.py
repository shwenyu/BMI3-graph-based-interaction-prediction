"""Construct reproducible hidden-edge benchmarks from one known-interaction graph.

The test fraction uses all known positives (or all entities) as its denominator.
Validation is a fraction of the remaining positives/entities, not of the original
count. Entity holdouts retain cold-start queries and restrict candidates to the
corresponding held-out drug rows or protein columns.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass
class Split:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    validation_candidates: np.ndarray
    test_candidates: np.ndarray
    details: dict


def _partition_indices(count, test_fraction, validation_fraction, rng):
    n_test = math.floor(count * test_fraction)
    n_validation = math.floor((count - n_test) * validation_fraction)
    n_train = count - n_test - n_validation
    if min(n_test, n_validation, n_train) < 1:
        raise ValueError(
            f"Fractions yield an empty train/validation/test partition of {count} items "
            f"({n_train}/{n_validation}/{n_test}); use more items or larger fractions"
        )
    order = rng.permutation(count)
    return order[n_test + n_validation:], order[n_test:n_test + n_validation], order[:n_test]


def make_split(adjacency, mode="random", test_fraction=0.1, validation_fraction=0.1, seed=42):
    """Return disjoint visible/hidden masks and stage-specific candidate masks.

    No degree-based filtering, resampling or repair removes difficult cold-start
    cases. If a selected partition contains no positive edge, fail explicitly.
    """
    raw = np.asarray(adjacency)
    if raw.ndim != 2 or not raw.size or not np.isin(raw, [0, 1]).all():
        raise ValueError("Expected a nonempty two-dimensional binary interaction matrix")
    if mode not in {"random", "drug", "protein"}:
        raise ValueError("mode must be random, drug or protein")
    for name, fraction in [("test_fraction", test_fraction), ("validation_fraction", validation_fraction)]:
        if isinstance(fraction, bool) or not np.isfinite(fraction) or not 0 < fraction < 1:
            raise ValueError(f"{name} must be finite and strictly between zero and one")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    a = raw.astype(bool, copy=True)
    rng = np.random.default_rng(seed)
    train = np.zeros_like(a)
    validation = np.zeros_like(a)
    test = np.zeros_like(a)
    validation_domain = np.ones_like(a)
    test_domain = np.ones_like(a)
    details = dict(mode=mode, seed=int(seed), requested_test_fraction=float(test_fraction),
                   validation_fraction_of_remaining=float(validation_fraction), rounding="floor",
                   fraction_denominator="known_edges" if mode == "random" else f"all_{mode}_entities")
    if mode == "random":
        edges = np.argwhere(a)
        parts = _partition_indices(len(edges), test_fraction, validation_fraction, rng)
        for destination, chosen in zip((train, validation, test), parts):
            coordinates = edges[chosen]
            destination[coordinates[:, 0], coordinates[:, 1]] = True
    else:
        count = a.shape[0] if mode == "drug" else a.shape[1]
        parts = _partition_indices(count, test_fraction, validation_fraction, rng)
        validation_domain.fill(False)
        test_domain.fill(False)
        for destination, chosen in zip((train, validation, test), parts):
            if mode == "drug":
                destination[chosen, :] = a[chosen, :]
            else:
                destination[:, chosen] = a[:, chosen]
        if mode == "drug":
            validation_domain[parts[1], :] = True
            test_domain[parts[2], :] = True
        else:
            validation_domain[:, parts[1]] = True
            test_domain[:, parts[2]] = True
        for name, chosen in zip(("train", "validation", "test"), parts):
            details[f"{name}_entity_indices"] = sorted(int(i) for i in chosen)
            details[f"{name}_entities"] = len(chosen)
        details["test_entity_fraction_actual"] = len(parts[2]) / count
    for name, mask in [("train", train), ("validation", validation), ("test", test)]:
        if not mask.any():
            raise ValueError(f"Selected {mode} {name} partition contains no positive edge; change seed or fractions")
    if np.any(train & validation) or np.any(train & test) or np.any(validation & test):
        raise AssertionError("Known-edge partitions overlap")
    if not np.array_equal(train | validation | test, a):
        raise AssertionError("Known-edge partition does not reconstruct original graph")
    validation_candidates = validation_domain & ((~a) | validation)
    test_candidates = test_domain & ((~a) | test)
    total = int(a.sum())
    details.update(total_known_edges=total, train_edges=int(train.sum()),
                   validation_edges=int(validation.sum()), test_edges=int(test.sum()),
                   test_edge_fraction_actual=int(test.sum()) / total,
                   validation_edge_fraction_of_remaining_actual=int(validation.sum()) / (total - int(test.sum())),
                   validation_candidates=int(validation_candidates.sum()), test_candidates=int(test_candidates.sum()),
                   test_drugs_without_visible_edges=int(np.count_nonzero(test.any(axis=1) & ~train.any(axis=1))),
                   test_proteins_without_visible_edges=int(np.count_nonzero(test.any(axis=0) & ~train.any(axis=0))))
    return Split(train, validation, test, validation_candidates, test_candidates, details)
