"""Read labelled DTI matrices, align identifiers, and audit original input files.

Internal interaction axes are always (drug, protein). Input files are never
modified; similarity preprocessing operates on independent floating-point copies.
"""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np


@dataclass
class Dataset:
    drugs: tuple[str, ...]
    proteins: tuple[str, ...]
    interactions: np.ndarray
    drug_similarity: np.ndarray
    protein_similarity: np.ndarray
    audit: dict
    manifest: list[dict]


def _canonical_id(identifier):
    """Normalize the source's hsa:123 edge-list IDs to matrix-style hsa123."""
    return identifier.replace("hsa:", "hsa", 1) if identifier.startswith("hsa:") else identifier


def read_matrix(path):
    """Return (row IDs, column IDs, numeric matrix) from a labelled text file.

    Whitespace-delimited source tables have a header of column IDs and a row ID
    before each row's values. An explicit corner/header label is also accepted.
    """
    path = Path(path)
    lines = [line for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(lines) < 2:
        raise ValueError(f"Expected a labelled matrix with at least one data row: {path}")
    columns = lines[0].split()
    first = lines[1].split()
    if len(columns) == len(first):
        if columns[0].lower() not in {"id", "drug", "protein", "gene", "target"}:
            raise ValueError(f"First data row has too few values in {path}")
        columns = columns[1:]  # Explicit corner label, e.g. 'ID'.
    if not columns:
        raise ValueError(f"Matrix has no column identifiers: {path}")
    columns = tuple(_canonical_id(x) for x in columns)
    rows, values = [], []
    for line_number, line in enumerate(lines[1:], 2):
        fields = line.split()
        if len(fields) != len(columns) + 1:
            raise ValueError(f"Wrong number of fields in {path}, data line {line_number}")
        rows.append(_canonical_id(fields[0]))
        try:
            values.append([float(x) for x in fields[1:]])
        except ValueError as exc:
            raise ValueError(f"Nonnumeric matrix value in {path}, data line {line_number}") from exc
    rows = tuple(rows)
    if len(set(rows)) != len(rows) or len(set(columns)) != len(columns):
        raise ValueError(f"Duplicate identifiers in {path}")
    matrix = np.asarray(values, dtype=float)
    if not np.isfinite(matrix).all():
        raise ValueError(f"Nonfinite matrix value in {path}")
    return rows, columns, matrix


def read_edge_list(path):
    """Read two-column (protein, drug) known-interaction pairs, without a header."""
    path = Path(path)
    pairs = set()
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 2:
            raise ValueError(f"Expected protein and drug IDs in {path}, line {number}")
        pair = tuple(_canonical_id(x) for x in fields)
        if pair in pairs:
            raise ValueError(f"Duplicate interaction in {path}, line {number}")
        pairs.add(pair)
    return pairs


def align_square_matrix(rows, columns, matrix, ids):
    """Reorder both similarity axes by identifiers rather than row positions."""
    rows, columns, ids = tuple(rows), tuple(columns), tuple(ids)
    matrix = np.asarray(matrix, dtype=float)
    if matrix.shape != (len(rows), len(columns)):
        raise ValueError("Similarity dimensions disagree with its identifier lists")
    if any(len(set(x)) != len(x) for x in (rows, columns, ids)):
        raise ValueError("Duplicate similarity or desired identifiers")
    if set(rows) != set(ids) or set(columns) != set(ids):
        raise ValueError("Similarity and interaction identifier sets differ")
    row_index = {value: i for i, value in enumerate(rows)}
    col_index = {value: i for i, value in enumerate(columns)}
    return matrix[np.ix_([row_index[x] for x in ids], [col_index[x] for x in ids])].copy()


def _prepare_similarity(matrix):
    if not np.isfinite(matrix).all() or (matrix < 0).any():
        raise ValueError("Similarity values must be finite and nonnegative")
    original = matrix.copy()
    # Halving before addition avoids overflow when two finite large values sum.
    processed = original / 2 + original.T / 2
    scale = float(processed.max()) if float(processed.max()) > 1 else 1.0
    processed /= scale
    np.fill_diagonal(processed, 0.0)
    return processed, dict(
        original_minimum=float(original.min()), original_maximum=float(original.max()),
        original_max_asymmetry=float(np.max(np.abs(original - original.T))),
        original_nonunit_diagonal=int(np.count_nonzero(~np.isclose(np.diag(original), 1))),
        preprocessing="arithmetic symmetrization, optional divide by maximum, zero diagonal",
        scale_divisor=scale, processed_minimum=float(processed.min()),
        processed_maximum=float(processed.max()),
    )


def validate_dataset(dataset):
    """Check the assembled dataset's axes, binary labels and scoring weights."""
    n_drugs, n_proteins = len(dataset.drugs), len(dataset.proteins)
    if not n_drugs or not n_proteins:
        raise ValueError("A dataset must contain drugs and proteins")
    if len(set(dataset.drugs)) != n_drugs or len(set(dataset.proteins)) != n_proteins:
        raise ValueError("Duplicate dataset identifiers")
    a = np.asarray(dataset.interactions)
    if a.shape != (n_drugs, n_proteins) or not np.isin(a, [0, 1]).all():
        raise ValueError("Expected binary interaction matrix with drug rows and protein columns")
    for matrix, length in [(dataset.drug_similarity, n_drugs), (dataset.protein_similarity, n_proteins)]:
        matrix = np.asarray(matrix)
        if matrix.shape != (length, length) or not np.isfinite(matrix).all() or (matrix < 0).any():
            raise ValueError("Invalid similarity matrix")
        if not np.allclose(matrix, matrix.T) or np.any(np.diag(matrix) != 0):
            raise ValueError("Processed similarity must be symmetric with a zero diagonal")
    return True


def _manifest_entry(path):
    raw = path.read_bytes()
    return dict(file=path.name, bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())


def load_dataset(root, code):
    """Load one filename-prefix dataset from a directory of source TXT files.

    Similarity ID sets determine whether the interaction matrix needs transposing.
    Known-edge lists are optional for compatible alternate inputs; availability and
    the crosscheck result are recorded rather than silently assumed.
    """
    root = Path(root)
    code = str(code)
    if not code or Path(code).name != code or code in {".", ".."}:
        raise ValueError("Dataset code must be a filename prefix, without a directory")
    paths = [root / f"{code}_{suffix}.txt" for suffix in ("admat_dgc", "simmat_dc", "simmat_dg")]
    ar, ac, a = read_matrix(paths[0])
    dr, dc, sd = read_matrix(paths[1])
    pr, pc, sp = read_matrix(paths[2])
    drug_rows = set(ar) == set(dr) and set(ac) == set(pr)
    protein_rows = set(ac) == set(dr) and set(ar) == set(pr)
    if drug_rows and protein_rows:
        raise ValueError("Ambiguous interaction orientation: drug and protein identifier sets overlap")
    if drug_rows:
        drugs, proteins, orientation = ar, ac, "drug_rows"
    elif protein_rows:
        drugs, proteins, a, orientation = ac, ar, a.T, "protein_rows; transposed"
    else:
        raise ValueError("Cannot match interaction identifiers to drug/protein similarity matrices")
    if not np.isin(a, [0, 1]).all():
        raise ValueError("Interaction entries must be 0 or 1")
    sd = align_square_matrix(dr, dc, sd, drugs)
    sp = align_square_matrix(pr, pc, sp, proteins)
    sd, drug_audit = _prepare_similarity(sd)
    sp, protein_audit = _prepare_similarity(sp)
    audit = dict(dataset=code, drugs=len(drugs), proteins=len(proteins), edges=int(a.sum()),
                 density=float(a.mean()), source_orientation=orientation,
                 internal_orientation="drug_rows, protein_columns",
                 similarities=dict(drug=drug_audit, protein=protein_audit))
    edge_path = root / f"bind_orfhsa_drug_{code}.txt"
    if edge_path.exists():
        pairs = read_edge_list(edge_path)
        actual = {(proteins[j], drugs[i]) for i, j in np.argwhere(a == 1)}
        if actual != pairs:
            raise ValueError(f"Edge list disagrees with interaction matrix: {edge_path}")
        paths.append(edge_path)
        audit["edge_list_crosscheck"] = "passed"
    else:
        audit["edge_list_crosscheck"] = "not available"
    dataset = Dataset(drugs, proteins, a.astype(bool), sd, sp, audit,
                      [_manifest_entry(path) for path in paths])
    validate_dataset(dataset)
    return dataset
