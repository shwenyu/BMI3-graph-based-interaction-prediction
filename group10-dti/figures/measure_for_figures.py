"""Analysis driver for the figures. Uses the group's existing dti package.
Run from the figure bundle with --project pointing to the original project.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

PARSER = argparse.ArgumentParser(description=__doc__)
PARSER.add_argument("--project", required=True, type=Path)
PARSER.add_argument("--out", required=True, type=Path)
ARGS = PARSER.parse_args()
PROJECT = ARGS.project.resolve()
sys.path.insert(0, str(PROJECT))

from dti.benchmark import Config, _score, _tune, _weights
from dti.data import load_yamanishi
from dti.evaluation import metrics, ranked, split_edges
from dti.model import explain

SEEDS = range(42, 47)
FRACTIONS = (0.1, 0.2, 0.3)
K = [5, 10, None]
ALPHAS = [0, 0.25, 0.5, 0.75, 1]
TABLES = defaultdict(list)


def split_masks(a, mode, fraction, seed):
    if mode == "edge":
        split = split_edges(a, 0.10, fraction, seed)
        return split.train, split.validation, split.test, split.validation | ~a, split.test | ~a
    # Assign whole entities uniformly. Keep validation entities fixed across test fractions.
    axis = 0 if mode == "drug" else 1
    n = a.shape[axis]
    perm = np.random.default_rng(seed).permutation(n)
    nv = max(1, int(n * 0.10 + 0.5))
    nt = max(1, int(n * fraction + 0.5))
    def scope(indices):
        keep = np.zeros(n, bool)
        keep[indices] = True
        return np.broadcast_to(keep[:, None] if axis == 0 else keep[None, :], a.shape)
    val = scope(perm[:nv])
    test = scope(perm[nv:nv + nt])
    return a & ~(val | test), a & val, a & test, val, test


def diffusion(graph):
    # Initial unit resources on observed targets, distributed target -> drug -> target.
    a = graph.astype(float)
    target_degrees = np.maximum(1, a.sum(axis=0))
    drug_degrees = np.maximum(1, a.sum(axis=1))
    return ((a / target_degrees) @ a.T / drug_degrees) @ a


def drug_shortlist(scores, test, scope):
    precision, recall = [], []
    for d in np.flatnonzero(test.any(axis=1)):
        ids = np.flatnonzero(scope[d])
        top = ids[ranked(scores[d, ids])[:10]]
        hits = test[d, top].sum()
        precision.append(hits / len(top))
        recall.append(hits / test[d].sum())
    return np.mean(precision), np.mean(recall)


def pr_for_display(labels, scores, key):
    order = ranked(scores)
    ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), len(scores)-1]
    tp = np.cumsum(labels[order])[ends]
    recall = tp / labels.sum()
    precision = tp / (ends + 1)
    for i in range(len(ends)):
        TABLES["pr_points"].append(dict(**key, recall=recall[i], precision=precision[i]))


def evaluate(data, group, mode, fraction, seed):
    a = data.interactions
    graph, val, test, vs, ts = split_masks(a, mode, fraction, seed)
    refit = graph | val
    assert np.array_equal(graph.astype(int) + val + test, a)
    assert not (refit & ts).any() and not (test & vs).any() and not (graph & vs).any()
    if mode != "edge":
        axis = 1 if mode == "drug" else 0
        assert not (refit.any(axis=axis) & test.any(axis=axis)).any()
        assert not (graph.any(axis=axis) & val.any(axis=axis)).any()
    key = dict(group=group, mode=mode, fraction=fraction, seed=seed)
    TABLES["split_audit"].append(dict(**key, drugs=a.shape[0], proteins=a.shape[1],
        train=int(graph.sum()), validation=int(val.sum()), test=int(test.sum()),
        realized_edge_fraction=test.sum()/a.sum(), test_candidates=int(ts.sum()),
        test_prevalence=test.sum()/ts.sum(), eligible_drugs=int(test.any(axis=1).sum()),
        tested_proteins=int(test.any(axis=0).sum()), val_candidates=int(vs.sum())))
    # Reuse the group's independent validation AP selection and weight construction.
    start = perf_counter()
    selected, grid = _tune(data, graph, np.flatnonzero(vs), val[vs], K, [1.0], ALPHAS, seed)
    tune_ms = (perf_counter() - start) * 1000
    TABLES["validation_grid"].extend(dict(**key, **row) for row in grid)
    configs = {"random": None, "target_degree": None, "dti_diffusion": None, **selected}
    # Controlled ablation: change only the neighbourhood size.
    configs.update({"equal_k5": Config(5, 1.0, 0.5), "equal_all": Config(None, 1.0, 0.5)})
    for method, config in configs.items():
        model = "equal_fusion" if method in ("equal_k5","equal_all") else method
        start = perf_counter()
        weights = _weights(data, model, config) if config else None
        prep_ms = (perf_counter() - start) * 1000 if config else 0.0
        def score():
            if model == "dti_diffusion":
                return diffusion(refit)
            # Use an independent random stream for ranking versus edge partition.
            return _score(refit, model, weights, config, seed + 100000)
        scores = score()
        times = []
        for _ in range(3):
            start = perf_counter()
            score()
            times.append((perf_counter()-start)*1000)
        result = metrics(test[ts], scores[ts], [10])
        p10, r10 = drug_shortlist(scores, test, ts)
        TABLES["per_run"].append(dict(**key, method=method, **result, drug_p10=p10,
            drug_r10=r10, eligible_drugs=int(test.any(axis=1).sum()), score_ms=np.median(times),
            prep_ms=prep_ms, tuning_grid_ms=tune_ms, k=("all" if config.k is None else config.k) if config else "",
            alpha=config.alpha if config else "", q=config.q if config else ""))
        if mode == "edge" and fraction == 0.1 and seed == 42 and method in ("fusion","drug_only","protein_only","dti_diffusion"):
            pr_for_display(test[ts], scores[ts], dict(**key, method=method))
        if mode == "edge" and fraction == 0.1 and method == "fusion":
            flat = np.flatnonzero(ts)
            for rank, index in enumerate(flat[ranked(scores.ravel()[flat])[:10]], 1):
                i, j = np.unravel_index(index, a.shape)
                if group == "e" and seed == 42 and rank == 1:
                    example = dict(seed=seed, drug=data.drugs[i], target=data.targets[j],
                        status="held_out_known" if test[i,j] else "unlabeled", score=float(scores[i,j]),
                        evidence=explain(refit, data, *weights, i, j, config.alpha))
                    assert np.isclose(sum(x["contribution"] for x in example["evidence"]), scores[i,j])
                    (ARGS.out/"worked_example.json").write_text(json.dumps(example, indent=2))
                TABLES["top_pairs"].append(dict(**key, rank=rank, drug=data.drugs[i],
                    target=data.targets[j], score=scores[i,j], held_out_known=int(test[i,j])))


def main():
    out = ARGS.out
    out.mkdir(parents=True, exist_ok=True)
    matrix_root = PROJECT / "data/yamanishi"
    for group in ("e","ic","gpcr","nr"):
        dataset = load_yamanishi(matrix_root, group)
        for mode in ("edge","drug","protein"):
            for fraction in FRACTIONS:
                for seed in SEEDS:
                    evaluate(dataset, group, mode, fraction, seed)
            print(group, mode, flush=True)
    for name, rows in TABLES.items():
        with (out / (name + ".csv")).open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    files = list(matrix_root.glob("*.txt")) + list((PROJECT/"dti").glob("*.py"))
    manifest = dict(python=platform.python_version(), numpy=np.__version__, platform=platform.platform(),
        seeds=list(SEEDS), fractions=list(FRACTIONS), alpha=ALPHAS, k=K, q=1,
        hashes={str(f.relative_to(PROJECT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2))

if __name__ == "__main__":
    main()
