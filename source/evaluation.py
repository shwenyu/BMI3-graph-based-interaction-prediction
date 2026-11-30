"""Measure how well a ranking recovers the hidden recorded interactions."""
import numpy as np


def ranking_metrics(labels, scores):
    labels, scores = np.asarray(labels), np.asarray(scores, dtype=float)
    if labels.ndim != 1 or labels.shape != scores.shape or not labels.size:
        raise ValueError("Labels and scores must be equally sized nonempty vectors")
    if not np.isin(labels, [0, 1]).all() or not np.isfinite(scores).all():
        raise ValueError("Labels must be binary and scores finite")
    order = np.argsort(-scores, kind="stable")
    labels, scores = labels[order].astype(bool), scores[order]
    ends = np.append(np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1)
    tp = np.cumsum(labels)[ends].astype(float)
    fp = ends + 1 - tp
    positives, background = int(labels.sum()), int((~labels).sum())
    ap, auroc = None, None
    if positives:
        recall = tp / positives
        ap = float(np.sum(np.diff(np.r_[0, recall]) * (tp / (ends + 1))))
        if background:
            auroc = float(np.sum(np.diff(np.r_[0, fp / background]) *
                                 (np.r_[0, recall[:-1]] + recall) / 2))
    return dict(ap=ap, auroc=auroc, positives=positives, background=background)


def evaluate(scores, hidden, candidates, proteins, top_n=10):
    scores, hidden, candidates = np.asarray(scores), np.asarray(hidden), np.asarray(candidates)
    if scores.ndim != 2 or not all(scores.shape) or scores.shape != hidden.shape or scores.shape != candidates.shape:
        raise ValueError("Scores, labels and candidates must be matching nonempty matrices")
    if not np.isfinite(scores).all() or not np.isin(hidden, [0, 1]).all() or not np.isin(candidates, [0, 1]).all():
        raise ValueError("Scores must be finite; labels and candidates must be binary")
    if isinstance(top_n, (bool, np.bool_)) or not isinstance(top_n, (int, np.integer)) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    if len(proteins) != scores.shape[1] or len(set(proteins)) != len(proteins):
        raise ValueError("Protein IDs must be unique and match score columns")
    hidden, candidates = hidden.astype(bool), candidates.astype(bool)
    if np.any(hidden & ~candidates):
        raise ValueError("Every hidden positive must be a candidate")
    result = ranking_metrics(hidden[candidates], scores[candidates])
    details = []
    for i in range(len(scores)):
        targets = np.flatnonzero(candidates[i])
        top = sorted(targets, key=lambda j: (-float(scores[i, j]), proteins[j]))[:top_n]
        positives, hits = int(hidden[i].sum()), int(hidden[i, top].sum())
        details.append(dict(drug_index=i, candidates=len(targets), hidden=positives,
                            hits=hits, precision=hits / len(top) if top else None,
                            recall=hits / positives if positives else None))
    eligible = [r for r in details if r["hidden"] > 0]
    result.update(macro_top_precision=float(np.mean([r["precision"] for r in eligible])) if eligible else None,
                  macro_top_recall=float(np.mean([r["recall"] for r in eligible])) if eligible else None,
                  eligible_drugs=len(eligible), drugs_without_hidden=len(details) - len(eligible), top_n=top_n)
    return result, details
