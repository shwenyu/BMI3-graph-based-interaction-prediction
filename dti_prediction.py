"""Score drug–target interactions by two-sided voting and benchmark the rankings.

Run: python dti_prediction.py --demo
Run: python dti_prediction.py --help
Requires Python 3.10+ and NumPy. Each run evaluates one target family.
"""

import argparse
import csv
import sys
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter

import numpy as np


def read_matrix(path):
    """Read a whitespace-delimited labelled matrix. IDs cannot contain spaces."""
    lines = [line.split() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
             if line.strip()]
    if len(lines) < 2 or len(lines[1]) < 2:
        raise ValueError(f"{path}: expected a header and labelled numeric rows")
    width = len(lines[1]) - 1
    cols = lines[0][1:] if len(lines[0]) == width + 1 else lines[0]
    rows = [line[0] for line in lines[1:]]
    if len(cols) != width or any(len(line) != width + 1 for line in lines[1:]):
        raise ValueError(f"{path}: inconsistent matrix dimensions")
    if len(set(cols)) != width or len(set(rows)) != len(rows):
        raise ValueError(f"{path}: duplicate IDs")
    values = np.array([line[1:] for line in lines[1:]], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite matrix entry")
    return rows, cols, values


def align_similarity(matrix, ids):
    rows, cols, values = matrix
    if set(rows) != set(ids) or set(cols) != set(ids):
        raise ValueError("Similarity and interaction matrices have different ID sets")
    if (values < 0).any():
        raise ValueError("Negative similarity weight")
    aligned = values[np.ix_([rows.index(i) for i in ids], [cols.index(i) for i in ids])]
    symmetric = (aligned + aligned.T) / 2
    np.fill_diagonal(symmetric, 0)
    return symmetric


def load_inputs(args):
    drugs, proteins, edges = read_matrix(args.interactions)
    drug_matrix = read_matrix(args.drug_sim)
    protein_matrix = read_matrix(args.protein_sim)
    if set(drugs) != set(drug_matrix[0]) and set(proteins) == set(drug_matrix[0]):
        drugs, proteins, edges = proteins, drugs, edges.T
    if not np.isin(edges, [0, 1]).all():
        raise ValueError("Expected a binary interaction matrix")
    # Canonical order makes tied scores reproducible across file orderings.
    di, pi = np.argsort(drugs), np.argsort(proteins)
    drugs, proteins = sorted(drugs), sorted(proteins)
    return (drugs, proteins, edges[np.ix_(di, pi)].astype(bool),
            align_similarity(drug_matrix, drugs), align_similarity(protein_matrix, proteins))


def demo_inputs():
    """Synthetic data with overlapping group structure, solely for checking the CLI."""
    rng = np.random.default_rng(17)
    drug_groups = np.arange(36) % 4
    target_groups = np.arange(32) % 4
    related = drug_groups[:, None] == target_groups
    edges = rng.random(related.shape) < np.where(related, 0.55, 0.035)

    def similarity(groups):
        noise = rng.uniform(0, 0.2, (len(groups), len(groups)))
        scores = (noise + noise.T) / 2 + 0.8 * (groups[:, None] == groups)
        np.fill_diagonal(scores, 0)
        return scores

    return ([f"D{i:02}" for i in range(len(drug_groups))],
            [f"P{i:02}" for i in range(len(target_groups))],
            edges, similarity(drug_groups), similarity(target_groups))


def split_graph(edges, mode, fraction, validation_fraction, rng):
    """Split positive edges or positive-degree entities into disjoint partitions."""
    if mode == "edge":
        active = np.flatnonzero(edges)
    else:
        active = np.flatnonzero(edges.any(axis=1 if mode == "drug" else 0))
    if len(active) < 3:
        raise ValueError(f"{mode}: need at least three positive edges or active entities")
    shuffled = rng.permutation(active)
    n_test = max(1, round(fraction * len(active)))
    n_val = max(1, round(validation_fraction * len(active)))
    if n_test + n_val >= len(active):
        raise ValueError("Split leaves no training units. Reduce the holdout fractions.")

    def masks(indices):
        selected = np.zeros_like(edges)
        if mode == "edge":
            selected.flat[indices] = True
            domain = np.ones_like(edges)
        elif mode == "drug":
            selected[indices, :] = True
            domain = selected
        else:
            selected[:, indices] = True
            domain = selected
        return selected & edges, domain

    test, test_domain = masks(shuffled[:n_test])
    val, val_domain = masks(shuffled[n_test:n_test + n_val])
    train = edges & ~(test | val)
    # Other partitions' known positives must never be used as evaluation negatives.
    return train, val, val_domain & (~edges | val), test, test_domain & (~edges | test)


def neighbor_weights(similarity, k):
    weights = similarity.copy()
    if 0 < k < weights.shape[1]:
        discard = np.argsort(-weights, axis=1, kind="stable")[:, k:]
        np.put_along_axis(weights, discard, 0.0, axis=1)
    totals = weights.sum(axis=1, keepdims=True)
    return np.divide(weights, totals, out=np.zeros_like(weights), where=totals > 0)


def fusion(drug, protein, drug_available, protein_available, alpha):
    combined = alpha * drug + (1 - alpha) * protein
    return np.where(drug_available, np.where(protein_available, combined, drug),
                    np.where(protein_available, protein, 0.0))


def rank_metrics(labels, scores):
    """AP and AUROC with equal scores entering at the same threshold."""
    order = np.argsort(-scores, kind="stable")
    sorted_y, sorted_s = labels[order], scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_s)), len(scores) - 1]
    tp = np.cumsum(sorted_y)[ends]
    fp = ends + 1 - tp
    new_pos = np.diff(np.r_[0, tp])
    ap = np.sum(new_pos * tp / (ends + 1)) / tp[-1]
    new_neg = np.diff(np.r_[0, fp])
    auc = np.sum(new_neg * (tp - new_pos / 2)) / (tp[-1] * fp[-1]) if fp[-1] else np.nan
    return ap, auc


def evaluate(scores, truth, candidates):
    ap, auc = rank_metrics(truth[candidates], scores[candidates])
    precisions, recalls = [], []
    for i in np.flatnonzero(truth.any(axis=1)):
        available = np.flatnonzero(candidates[i])
        order = np.argsort(-scores[i, available], kind="stable")
        top = available[order[:10]]
        hits = truth[i, top].sum()
        precisions.append(hits / len(top))
        recalls.append(hits / truth[i].sum())
    return ap, auc, np.mean(precisions), np.mean(recalls), len(recalls)


def benchmark(data, mode, fraction, seed, args, writer, ranking_writer=None):
    drugs, proteins, edges, sd, sp = data
    split_rng, score_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    train, val, val_pool, test, test_pool = split_graph(
        edges, mode, fraction, args.validation_fraction, split_rng)
    visible = train.astype(float)

    def timed(fn):
        start = perf_counter()
        value = fn()
        return value, (perf_counter() - start) * 1000

    def drug_scores():
        weights = neighbor_weights(sd, args.neighbors)
        return weights @ visible, weights.any(axis=1)[:, None] & train.any(axis=0)

    def protein_scores():
        weights = neighbor_weights(sp, args.neighbors)
        return visible @ weights.T, train.any(axis=1)[:, None] & weights.any(axis=1)

    (drug, da), td = timed(drug_scores)
    (protein, pa), tp = timed(protein_scores)
    # The validation graph is hidden throughout. Ties prefer the first alpha listed.
    def validation_ap(a):
        scores = fusion(drug, protein, da, pa, a)
        return rank_metrics(val[val_pool], scores[val_pool])[0]

    alpha = max(args.alphas, key=validation_ap)
    both, tf = timed(lambda: fusion(drug, protein, da, pa, alpha))
    if ranking_writer is not None:
        for i in np.flatnonzero(test_pool.any(axis=1)):
            available = np.flatnonzero(test_pool[i])
            order = np.argsort(-both[i, available], kind="stable")[:10]
            for rank, j in enumerate(available[order], start=1):
                ranking_writer.writerow([mode, fraction, seed, drugs[i], rank, proteins[j],
                                         drug[i, j], protein[i, j], both[i, j],
                                         int(da[i, j]), int(pa[i, j]), int(test[i, j])])
    random, tr = timed(lambda: score_rng.random(edges.shape))
    degree, tg = timed(lambda: np.broadcast_to(train.sum(axis=0).astype(float), edges.shape))
    for name, scores, elapsed in [("random", random, tr), ("target_degree", degree, tg),
                                  ("drug_only", drug, td), ("protein_only", protein, tp),
                                  ("two_sided", both, td + tp + tf)]:
        ap, auc, precision, recall, queries = evaluate(scores, test, test_pool)
        writer.writerow([mode, fraction, seed, args.neighbors, name, alpha if name == "two_sided" else "",
                         train.sum(), val.sum(), test.sum(), test_pool.sum(), queries,
                         *[f"{v:.6g}" for v in (ap, auc, precision, recall, elapsed)]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--demo", action="store_true", help="use synthetic matrices")
    parser.add_argument("--interactions", help="labelled binary DTI matrix")
    parser.add_argument("--drug-sim", help="labelled square drug similarity matrix")
    parser.add_argument("--protein-sim", help="labelled square protein similarity matrix")
    parser.add_argument("--modes", nargs="+", choices=["edge", "drug", "protein"], default=["edge"])
    parser.add_argument("--fractions", nargs="+", type=float, default=[0.1], help="test fractions")
    parser.add_argument("--validation-fraction", type=float, default=0.1, help="fraction of all split units")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.5, 0.25, 0.75],
                        help="candidate drug-side weights selected by validation AP")
    parser.add_argument("--neighbors", type=int, default=0, help="neighbors per side, 0 uses all")
    parser.add_argument("--rankings", help="write two-sided top 10 test candidates per drug to a new CSV")
    args = parser.parse_args()
    paths = [args.interactions, args.drug_sim, args.protein_sim]
    if (args.demo and any(paths)) or (not args.demo and not all(paths)):
        parser.error("choose --demo or supply all three matrix files")
    if any(not 0 < f < 1 or f + args.validation_fraction >= 1 for f in args.fractions):
        parser.error("each test fraction must be positive and leave room for validation and training")
    if not 0 < args.validation_fraction < 1 or args.neighbors < 0 or min(args.seeds) < 0:
        parser.error("invalid validation fraction, neighbor count or seed")
    if any(not 0 <= a <= 1 for a in args.alphas):
        parser.error("alpha must be between 0 and 1")
    try:
        data = demo_inputs() if args.demo else load_inputs(args)
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow("mode test_fraction seed neighbors method alpha train_edges validation_edges "
                        "test_edges candidates evaluated_drugs AP AUROC precision_at_10 recall_at_10 scoring_ms".split())
        with ExitStack() as files:
            ranking_writer = None
            if args.rankings:
                output = files.enter_context(open(args.rankings, "x", newline="", encoding="utf-8"))
                ranking_writer = csv.writer(output)
                ranking_writer.writerow("mode test_fraction seed drug rank target drug_score protein_score "
                                        "fused_score drug_available protein_available hidden_positive".split())
            for mode in args.modes:
                for fraction in args.fractions:
                    for seed in args.seeds:
                        benchmark(data, mode, fraction, seed, args, writer, ranking_writer)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Input error: {error}\n")


if __name__ == "__main__":
    main()
