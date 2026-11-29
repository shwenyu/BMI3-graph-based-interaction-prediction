"""Validation, independent within-repeat test evaluation, and exports."""
import csv
from dataclasses import dataclass
from itertools import product
import json
import platform
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter
import tracemalloc

import numpy as np

from .evaluation import candidates, metrics, ranked, split_edges
from .model import drug_only, explain, protein_only, random_scores, target_degree, topk_weights, two_sided


@dataclass(frozen=True)
class Config:
    k: int | None
    q: float
    alpha: float | None = None


def _measure(function):
    start = perf_counter()
    result = function()
    elapsed = perf_counter() - start
    # A separate allocation pass keeps tracing overhead out of the timing.
    tracemalloc.start()
    try:
        function()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, elapsed, peak


def _params(config):
    if config is None:
        return dict(k="", q="", alpha="")
    return dict(k="all" if config.k is None else config.k, q=config.q,
                alpha="" if config.alpha is None else config.alpha)


def _tune(dataset, graph, indices, labels, neighbors, powers, alphas, seed):
    rows = []
    for method, scorer in [
        ("random", lambda: random_scores(graph, seed)),
        ("target_degree", lambda: target_degree(graph)),
    ]:
        rows.append(dict(method=method, **_params(None),
                         **metrics(labels, scorer().ravel()[indices])))

    best = {}
    for k, q in product(neighbors, powers):
        d = drug_only(graph, topk_weights(dataset.drug_similarity, k, q)).ravel()[indices]
        p = protein_only(graph, topk_weights(dataset.target_similarity, k, q)).ravel()[indices]
        comparisons = [
            ("drug_only", None, d), ("protein_only", None, p),
            ("equal_fusion", 0.5, two_sided(d, p, 0.5)),
        ]
        comparisons.extend(("fusion", alpha, two_sided(d, p, alpha)) for alpha in alphas)
        for method, alpha, scores in comparisons:
            config = Config(k, q, alpha)
            result = metrics(labels, scores)
            rows.append(dict(method=method, **_params(config), **result))
            effective_alpha = 0.5 if alpha is None else alpha
            key = (-result["ap"], abs(effective_alpha - 0.5), effective_alpha,
                   float("inf") if k is None else k, q)
            if method not in best or key < best[method][0]:
                best[method] = (key, config)
    return {method: config for method, (_, config) in best.items()}, rows


def _weights(dataset, method, config):
    wd = wt = None
    if method != "protein_only":
        wd = topk_weights(dataset.drug_similarity, config.k, config.q)
    if method != "drug_only":
        wt = topk_weights(dataset.target_similarity, config.k, config.q)
    return wd, wt


def _score(graph, method, weights, config, seed):
    if method == "random":
        return random_scores(graph, seed)
    if method == "target_degree":
        return target_degree(graph)
    wd, wt = weights
    if method == "drug_only":
        return drug_only(graph, wd)
    if method == "protein_only":
        return protein_only(graph, wt)
    return two_sided(drug_only(graph, wd), protein_only(graph, wt), config.alpha)


def _write_csv(path, rows, fields=None):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _examples(dataset, graph, scores, weights, config, indices, labels, count, seed):
    selected = []
    for label in (True, False):
        subset = indices[labels == label]
        ordered = subset[ranked(scores.ravel()[subset])[:count]]
        for index in ordered:
            i, j = np.unravel_index(index, graph.shape)
            paths = explain(graph, dataset, *weights, i, j, config.alpha)
            selected.append(dict(seed=seed, drug=dataset.drugs[i], target=dataset.targets[j],
                                 status="held_out_known" if label else "unlabeled",
                                 score=float(scores[i, j]), evidence=paths))
    return selected


def benchmark(dataset, output, *, name, synthetic, seeds, val_fraction, test_fraction,
              neighbors, powers, alphas, cutoffs, cases):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Output directory must be empty: {output}")
    results, validation, examples, audits = [], [], [], []
    candidate_rows = []
    for seed in seeds:
        split = split_edges(dataset.interactions, val_fraction, test_fraction, seed)
        val_indices, val_labels = candidates(split.validation, split.unlabeled)
        test_indices, test_labels = candidates(split.test, split.unlabeled)
        start = perf_counter()
        selected, rows = _tune(dataset, split.train, val_indices, val_labels,
                               neighbors, powers, alphas, seed)
        tuning_seconds = perf_counter() - start
        validation.extend(dict(seed=seed, **row) for row in rows)
        refit = split.train | split.validation
        audits.append(dict(seed=seed, train=int(split.train.sum()), validation=int(val_labels.sum()),
                           test=int(test_labels.sum()), unlabeled=int(split.unlabeled.sum()),
                           train_isolated_drugs=int((~split.train.any(axis=1)).sum()),
                           train_isolated_targets=int((~split.train.any(axis=0)).sum()),
                           validation_prevalence=float(val_labels.mean()),
                           test_prevalence=float(test_labels.mean()), tuning_seconds=tuning_seconds))
        for method, config in {"random": None, "target_degree": None, **selected}.items():
            if config is None:
                weights, prep_time, prep_peak = (), 0.0, 0
            else:
                weights, prep_time, prep_peak = _measure(lambda: _weights(dataset, method, config))
            scores, sec, peak = _measure(lambda: _score(refit, method, weights, config, seed))
            candidate_scores = scores.ravel()[test_indices]
            result = metrics(test_labels, candidate_scores, cutoffs)
            results.append(dict(seed=seed, method=method, **_params(config), **result,
                                preprocess_seconds=prep_time, score_seconds=sec,
                                preprocess_peak_bytes=prep_peak, score_peak_bytes=peak))
            if method == "fusion":
                examples.extend(_examples(dataset, refit, scores, weights, config, test_indices,
                                          test_labels, cases, seed))
                for rank, pos in enumerate(ranked(candidate_scores)[:max(cutoffs)], 1):
                    i, j = np.unravel_index(test_indices[pos], refit.shape)
                    candidate_rows.append(dict(seed=seed, rank=rank, drug=dataset.drugs[i],
                                               target=dataset.targets[j],
                                               status="held_out_known" if test_labels[pos] else "unlabeled",
                                               score=float(candidate_scores[pos])))

    summary = []
    for method in dict.fromkeys(row["method"] for row in results):
        group = [row for row in results if row["method"] == method]
        for key in group[0]:
            if key in {"seed", "method", "k", "q", "alpha"}:
                continue
            values = [row[key] for row in group]
            summary.append(dict(method=method, metric=key, mean=mean(values),
                                sample_sd=stdev(values) if len(values) > 1 else "", repeats=len(values)))
    for name_csv, rows in [("test_per_repeat", results), ("summary", summary),
                           ("validation_grid", validation), ("split_audit", audits),
                           ("fusion_rankings", candidate_rows)]:
        _write_csv(output / f"{name_csv}.csv", rows)
    (output / "cases.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n",
                                       encoding="utf-8")
    metadata = dict(dataset=name, synthetic=synthetic, shape=list(dataset.interactions.shape),
                    known_edges=int(dataset.interactions.sum()), seeds=list(seeds),
                    val_fraction=val_fraction, test_fraction=test_fraction, k=list(neighbors),
                    q=list(powers), alpha=list(alphas), cutoffs=list(cutoffs), cases_per_status=cases,
                    numpy=np.__version__, python=platform.python_version(), platform=platform.platform(),
                    background="all originally unlabeled pairs",
                    selection="maximum validation AP independently per method and repeat",
                    memory="incremental traced allocation peak, separately measured per phase")
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
