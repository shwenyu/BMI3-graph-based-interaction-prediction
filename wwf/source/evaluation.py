"""Evaluate recovery of hidden interactions against provisional background pairs."""

from numbers import Integral

import numpy as np


def _binary_array(values, name):
    array = np.asarray(values)
    if array.dtype.kind not in "bifu" or not np.isin(array, [0, 1]).all():
        raise ValueError(f"{name} must contain only binary values")
    return array.astype(bool, copy=False)


def ranking_metrics(labels, scores):
    """Return pooled threshold metrics; tied scores enter the ranking together.

    AP is non-interpolated average precision, not trapezoidal PR area. AP is
    undefined without positives; AUROC is undefined without both label classes.
    Curve arrays include the empty-prediction starting point.
    """
    labels = _binary_array(labels, "labels")
    try:
        scores = np.asarray(scores, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("scores must be numeric") from exc
    if labels.ndim != 1 or labels.shape != scores.shape or not labels.size:
        raise ValueError("labels and scores must be equally sized nonempty 1-D arrays")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")

    order = np.argsort(-scores, kind="stable")
    ranked_labels, ranked_scores = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(ranked_scores[:-1] != ranked_scores[1:]), labels.size - 1]
    counts = ends + 1
    tp = np.cumsum(ranked_labels, dtype=np.int64)[ends].astype(float)
    fp = counts - tp
    positives = int(labels.sum())
    background = int(labels.size - positives)
    precision = np.r_[1.0, tp / counts]
    recall = np.r_[0.0, tp / positives if positives else np.zeros_like(tp)]
    fpr = np.r_[0.0, fp / background if background else np.zeros_like(fp)]
    ap = float(np.sum(np.diff(recall) * precision[1:])) if positives else None
    auroc = (
        float(np.sum(np.diff(fpr) * (recall[:-1] + recall[1:]) / 2))
        if positives and background else None
    )
    return {
        "ap": ap,
        "auroc": auroc,
        "positives": positives,
        "background": background,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "thresholds": np.r_[np.inf, ranked_scores[ends]],
    }


def _evaluation_inputs(scores, hidden, candidates, proteins, top_n, allow_empty=False):
    try:
        scores = np.asarray(scores, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("scores must be numeric") from exc
    hidden = _binary_array(hidden, "hidden")
    candidates = _binary_array(candidates, "candidates")
    if scores.ndim != 2 or not scores.size or scores.shape != hidden.shape or scores.shape != candidates.shape:
        raise ValueError("scores, hidden and candidates must have identical nonempty 2-D shapes")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if isinstance(top_n, bool) or not isinstance(top_n, Integral) or top_n <= 0:
        raise ValueError("top_n must be a positive integer")
    protein_ids = tuple(str(p) for p in proteins)
    if len(protein_ids) != scores.shape[1] or len(set(protein_ids)) != len(protein_ids):
        raise ValueError("proteins must contain one unique identifier per score column")
    if np.any(hidden & ~candidates):
        raise ValueError("every hidden positive must be included among candidates")
    if not allow_empty and not candidates.any():
        raise ValueError("at least one evaluation candidate is required")
    return scores, hidden, candidates, protein_ids


def _visible_degrees(visible, shape):
    graph = _binary_array(visible, "visible")
    if graph.shape != shape:
        raise ValueError("visible must have the same shape as scores")
    return graph.sum(axis=1), graph.sum(axis=0)


def evaluate(scores, hidden, candidates, proteins, top_n=10, visible=None):
    """Evaluate identical candidate sets, including cold-start hidden positives.

    Top-N ties are broken by protein identifier, independently of labels.
    Precision divides by min(top_n, candidate count). Macro precision and recall
    include only drugs with hidden positives, with coverage counts reported.
    Per-drug rows retain drugs without hidden positives or candidates. Supplying
    the visible graph adds visible drug degree and a cold-start indicator.
    """
    scores, hidden, candidates, protein_ids = _evaluation_inputs(
        scores, hidden, candidates, proteins, top_n)
    drug_degrees = _visible_degrees(visible, scores.shape)[0] if visible is not None else None

    pooled = ranking_metrics(hidden[candidates], scores[candidates])
    curves = {key: pooled.pop(key) for key in ("precision", "recall", "fpr", "thresholds")}
    rows = []
    for drug in range(scores.shape[0]):
        targets = np.flatnonzero(candidates[drug])
        ranked = sorted(targets, key=lambda target: (-float(scores[drug, target]), protein_ids[target]))
        top = ranked[:top_n]
        positives = int(hidden[drug].sum())
        hits = int(hidden[drug, top].sum())
        rows.append({
            "drug_index": drug,
            "candidates": int(targets.size),
            "hidden": positives,
            "hits": hits,
            "precision": hits / len(top) if top else None,
            "recall": hits / positives if positives else None,
        })
        if drug_degrees is not None:
            rows[-1].update(visible_degree=int(drug_degrees[drug]),
                            cold_start_drug=bool(drug_degrees[drug] == 0))

    eligible = [row for row in rows if row["hidden"] > 0]
    queried = [row for row in rows if row["candidates"] > 0]
    pooled.update({
        "macro_top_precision": float(np.mean([r["precision"] for r in eligible])) if eligible else None,
        "macro_top_recall": float(np.mean([r["recall"] for r in eligible])) if eligible else None,
        "eligible_drugs": len(eligible),
        "drugs_without_hidden": len(rows) - len(eligible),
        "queried_drugs": len(queried),
        "queried_drugs_without_hidden": sum(r["hidden"] == 0 for r in queried),
        "drugs_without_candidates": len(rows) - len(queried),
        "candidate_count": int(candidates.sum()),
        "top_n": int(top_n),
    })
    return pooled, rows, curves


def evaluate_subgroups(scores, hidden, candidates, proteins, visible, top_n=10):
    """Evaluate disjoint warm/cold pair domains defined only by visible degrees.

    Every evaluation candidate belongs to exactly one subgroup. Each subgroup
    restricts both candidate and hidden-positive masks to its domain; rankings
    and top-N denominators are recomputed inside that candidate subset. Empty
    subgroups are retained with zero counts and undefined metrics, not omitted.
    """
    scores, hidden, candidates, protein_ids = _evaluation_inputs(
        scores, hidden, candidates, proteins, top_n, allow_empty=True)
    drug_degrees, protein_degrees = _visible_degrees(visible, scores.shape)
    warm_drugs = drug_degrees[:, None] > 0
    warm_proteins = protein_degrees[None, :] > 0
    domains = (
        ("warm", warm_drugs & warm_proteins),
        ("cold-drug-only", ~warm_drugs & warm_proteins),
        ("cold-protein-only", warm_drugs & ~warm_proteins),
        ("cold-both", ~warm_drugs & ~warm_proteins),
    )
    results = []
    assigned_candidates = np.zeros_like(candidates, dtype=np.uint8)
    for name, domain in domains:
        subset = candidates & domain
        subset_hidden = hidden & domain
        assigned_candidates += subset
        if subset.any():
            metrics, _, _ = evaluate(scores, subset_hidden, subset, protein_ids, top_n=top_n)
        else:
            metrics = {
                "ap": None, "auroc": None, "positives": 0, "background": 0,
                "macro_top_precision": None, "macro_top_recall": None,
                "eligible_drugs": 0, "drugs_without_hidden": scores.shape[0],
                "queried_drugs": 0, "queried_drugs_without_hidden": 0,
                "drugs_without_candidates": scores.shape[0], "candidate_count": 0,
                "top_n": int(top_n),
            }
        results.append(dict(subgroup=name, **metrics))
    if not np.array_equal(assigned_candidates, candidates.astype(np.uint8)):
        raise AssertionError("Subgroups must partition the evaluation candidates exactly")
    return results
