"""Compare held-out-edge rankings on the same repeated splits."""
import csv
from itertools import combinations
from math import sqrt
from statistics import mean, stdev


def stars(p):
    if p is None or p >= 0.05:
        return ""
    if p < 0.001:
        return "***"
    return "**" if p < 0.01 else "*"


def pairwise_tests(output, experiment, tables, metrics, methods):
    """Correct the paired t statistic for overlap and adjust across all comparisons."""
    metrics_file = output / "metrics.csv"
    if (experiment.get("config", {}).get("mode") != "edge"
            or not metrics_file.is_file() or max(r["runs"] for t in tables.values() for r in t.values()) < 2):
        return []

    from scipy.stats import t

    ratios = {(r["dataset"], int(r["seed"])): r["test"] / (r["train"] + r["validation"])
              for r in experiment["runs"]}
    by_method = {}
    with metrics_file.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["dataset"], row["method"]
            seed = int(row["seed"])
            runs = by_method.setdefault(key, {})
            if seed in runs or (key[0], seed) not in ratios:
                raise ValueError("Each metric row must match one recorded split and method")
            runs[seed] = row

    comparisons = []
    for dataset in tables:
        for metric in metrics:
            for left, right in combinations(methods, 2):
                first = by_method[dataset, left]
                second = by_method[dataset, right]
                if first.keys() != second.keys():
                    raise ValueError("Methods must use the same seeds within each dataset")
                seeds = sorted(seed for seed in first if first[seed][metric] and second[seed][metric])
                differences = [float(second[s][metric]) - float(first[s][metric]) for s in seeds]
                n = len(seeds)
                ratio = mean(ratios[dataset, s] for s in seeds) if n else None
                difference = mean(differences) if n else None
                se = stdev(differences) * sqrt(1 / n + ratio) if n >= 2 else None
                p = float(2 * t.sf(abs(difference / se), n - 1)) if se else None
                comparisons.append(dict(dataset=dataset, metric=metric, method_a=left,
                                        method_b=right, seeds=n, mean_b_minus_a=difference,
                                        corrected_se=se, test_to_visible_edge_ratio=ratio,
                                        p_raw=p, p_holm=None))

    # Undefined tests count toward the family size but do not receive a star.
    ordered = sorted((r for r in comparisons if r["p_raw"] is not None), key=lambda r: r["p_raw"])
    adjusted = 0.0
    for rank, row in enumerate(ordered):
        adjusted = min(1.0, max(adjusted, (len(comparisons) - rank) * row["p_raw"]))
        row["p_holm"] = adjusted
    for row in comparisons:
        row["significance"] = stars(row["p_holm"])
        row["shown_in_figure"] = bool(row["method_b"] == "two-sided-topk" and row["significance"])
    return comparisons
