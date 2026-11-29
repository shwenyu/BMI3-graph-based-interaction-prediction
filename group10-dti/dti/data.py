"""Read and align drug × target matrices."""
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Dataset:
    interactions: np.ndarray
    drug_similarity: np.ndarray
    target_similarity: np.ndarray
    drugs: tuple[str, ...]
    targets: tuple[str, ...]


def _ids(items, path):
    ids = tuple(item.strip() for item in items)
    if not ids or any(not item for item in ids) or len(set(ids)) != len(ids):
        raise ValueError(f"{path}: empty or duplicate IDs")
    return ids


def _matrix(path, labeled):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        if labeled:
            raise ValueError(f"{path}: use numeric format for .npy")
        return np.asarray(np.load(path, allow_pickle=False), dtype=float), None, None

    with path.open(encoding="utf-8-sig", newline="") as handle:
        first = next((line for line in handle if line.strip()), "")
        handle.seek(0)
        delimiter = "\t" if "\t" in first else "," if "," in first else None
        rows = (csv.reader(handle, delimiter=delimiter) if delimiter
                else (line.split() for line in handle))
        rows = [row for row in rows if any(cell.strip() for cell in row)]
    if not rows or (labeled and len(rows) < 2):
        raise ValueError(f"{path}: empty matrix")

    row_ids = column_ids = None
    if labeled:
        header, *rows = rows
        if len(header) == len(rows[0]):
            header = header[1:]
        row_ids = _ids([row[0] for row in rows], path)
        column_ids = _ids(header, path)
        rows = [row[1:] for row in rows]
        if any(len(row) != len(column_ids) for row in rows):
            raise ValueError(f"{path}: header and data widths disagree")
    try:
        values = np.asarray(rows, dtype=float)
    except ValueError as error:
        raise ValueError(f"{path}: expected a rectangular numeric matrix") from error
    return values, row_ids, column_ids


def _check(values, name):
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError(f"{name}: expected a nonempty, finite, 2D matrix")


def _reorder(values, row_ids, col_ids, expected_rows, expected_cols, name):
    if set(row_ids) != set(expected_rows) or set(col_ids) != set(expected_cols):
        raise ValueError(f"{name}: IDs do not match the corresponding axes")
    rows = {identifier: i for i, identifier in enumerate(row_ids)}
    cols = {identifier: i for i, identifier in enumerate(col_ids)}
    return values[np.ix_([rows[i] for i in expected_rows], [cols[i] for i in expected_cols])]


def load_dataset(interactions, drug_similarity, target_similarity, *,
                 labeled=True, orientation="auto"):
    a, rows, cols = _matrix(interactions, labeled)
    sd, dr, dc = _matrix(drug_similarity, labeled)
    st, tr, tc = _matrix(target_similarity, labeled)
    for values, name in [(a, "interactions"), (sd, "drug similarity"), (st, "target similarity")]:
        _check(values, name)
    if not np.isin(a, [0, 1]).all():
        raise ValueError("Interactions must contain only 0 and 1")
    if any(s.shape[0] != s.shape[1] or (s < 0).any() for s in (sd, st)):
        raise ValueError("Similarities must be square and nonnegative")

    if labeled:
        forward = set(rows) == set(dr) and set(cols) == set(tr)
        reverse = set(cols) == set(dr) and set(rows) == set(tr)
    else:
        expected = (len(sd), len(st))
        forward, reverse = a.shape == expected, a.T.shape == expected
    if orientation == "auto":
        if forward == reverse:
            raise ValueError("Cannot infer interaction orientation uniquely. Set --orientation and check IDs/shapes.")
        orientation = "drug-target" if forward else "target-drug"
    if orientation == "target-drug" and reverse:
        a, rows, cols = a.T, cols, rows
    elif orientation != "drug-target" or not forward:
        raise ValueError("Interaction axes disagree with --orientation or similarity matrices")

    if labeled:
        drugs, targets = tuple(sorted(rows)), tuple(sorted(cols))
        a = _reorder(a, rows, cols, drugs, targets, "interactions")
        sd = _reorder(sd, dr, dc, drugs, drugs, "drug similarity")
        st = _reorder(st, tr, tc, targets, targets, "target similarity")
    else:
        drugs = tuple(f"drug_{i:06d}" for i in range(len(sd)))
        targets = tuple(f"target_{i:06d}" for i in range(len(st)))
    return Dataset(a.astype(bool), sd, st, drugs, targets)


def load_yamanishi(directory, group):
    prefix = Path(directory) / group
    return load_dataset(*(Path(f"{prefix}_{suffix}.txt")
                          for suffix in ("admat_dgc", "simmat_dc", "simmat_dg")))


def synthetic():
    """Small invented graph with within-group similarity and cross-group holes."""
    drugs = np.arange(12)
    targets = np.arange(8)
    a = ((drugs[:, None] // 3 == targets // 2)
         & ((drugs[:, None] + targets) % 3 != 0))
    sd = np.where(drugs[:, None] // 3 == drugs // 3, 0.9, 0.05)
    st = np.where(targets[:, None] // 2 == targets // 2, 0.8, 0.02)
    np.fill_diagonal(sd, 1)
    np.fill_diagonal(st, 1)
    return Dataset(a, sd, st, tuple(f"SIM_DRUG_{i:02d}" for i in drugs),
                   tuple(f"SIM_TARGET_{i:02d}" for i in targets))
