"""Divide recorded interactions and build the matching candidate masks."""
import numpy as np


def binary_matrix(values, name):
    matrix = np.asarray(values)
    if matrix.ndim != 2 or not all(matrix.shape) or not np.isin(matrix, [0, 1]).all():
        raise ValueError(f"{name} must be a nonempty binary 2-D matrix")
    return matrix.astype(bool)


def split_edges(adjacency, seed, validation_fraction=0.1, test_fraction=0.1, mode="edge"):
    original = binary_matrix(adjacency, "Adjacency")
    fractions = np.array([validation_fraction, test_fraction], dtype=float)
    if not np.isfinite(fractions).all() or (fractions <= 0).any() or fractions.sum() >= 1:
        raise ValueError("Held-out fractions must be positive and sum to less than one")
    if mode == "edge":
        units = np.argwhere(original)
    elif mode == "drug":
        units = np.flatnonzero(original.any(axis=1))
    elif mode == "protein":
        units = np.flatnonzero(original.any(axis=0))
    else:
        raise ValueError(f"Unknown split mode: {mode}")
    n_validation = int(len(units) * validation_fraction)
    n_test = int(len(units) * test_fraction)
    if min(n_validation, n_test, len(units) - n_validation - n_test) < 1:
        raise ValueError("Too few known edges or active entities for nonempty splits")
    shuffled = np.random.default_rng(seed).permutation(units)
    train, validation, test = (np.zeros_like(original) for _ in range(3))
    # Only known positive edges are split; original zeros stay unlabeled.
    validation_units = shuffled[:n_validation]
    test_units = shuffled[n_validation:n_validation + n_test]
    if mode == "edge":
        for i, j in validation_units:
            validation[i, j] = True
        for i, j in test_units:
            test[i, j] = True
    elif mode == "drug":
        validation[validation_units, :] = original[validation_units, :]
        test[test_units, :] = original[test_units, :]
    else:
        validation[:, validation_units] = original[:, validation_units]
        test[:, test_units] = original[:, test_units]
    train = original & ~(validation | test)
    return train, validation, test


def candidate_masks(original, validation, test, mode="edge"):
    original = binary_matrix(original, "Original adjacency")
    validation = binary_matrix(validation, "Validation labels")
    test = binary_matrix(test, "Test labels")
    if original.shape != validation.shape or original.shape != test.shape:
        raise ValueError("Original, validation and test matrices must have identical shapes")
    if np.any(validation & test) or np.any((validation | test) & ~original):
        raise ValueError("Held-out positives must be disjoint subsets of the known edges")
    if mode == "edge":
        return ~original | validation, ~original | test
    if mode == "drug":
        return ((~original | validation) & validation.any(axis=1)[:, None],
                (~original | test) & test.any(axis=1)[:, None])
    if mode == "protein":
        return ((~original | validation) & validation.any(axis=0)[None, :],
                (~original | test) & test.any(axis=0)[None, :])
    raise ValueError(f"Unknown split mode: {mode}")
