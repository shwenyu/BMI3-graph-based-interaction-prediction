"""Draw the benchmark summary. AI-assisted; sources are listed in README.md."""
import argparse
import csv
from pathlib import Path

import numpy as np
from data import project_path

METHODS = {
    "random": "Random", "target-degree": "Target degree", "dti-only": "DTI paths",
    "drug-only": "Drug only", "protein-only": "Protein only",
    "two-sided": "Two-sided", "two-sided-topk": "Top-k fusion",
}
DATASETS = {"e": "Enzyme", "ic": "Ion channel", "gpcr": "GPCR", "nr": "Nuclear receptor"}
COLORS = ("#80a2d3", "#f5b264", "#00baee", "#82cfad", "#57c1b5", "#bbcf5c", "#ebdf5a")
METRICS = ("ap", "auroc", "macro_top_precision", "macro_top_recall", "score_seconds")


def optional_number(value, label, bounded=False):
    if value is None or value.strip() in ("", "None", "null"):
        return None
    number = float(value)
    if not np.isfinite(number) or number < 0 or (bounded and number > 1):
        raise ValueError(f"Invalid {label}: {value}")
    return number


def read_results(results):
    """Read one summary row per dataset and method; blanks mean undefined."""
    required = {"dataset", "method", "runs", "top_n"}
    required.update(f"{metric}_{stat}" for metric in METRICS for stat in ("mean", "sd"))
    tables, cutoffs = {}, set()
    with (project_path(results) / "summary.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("summary.csv is missing required columns")
        for original in reader:
            code, method = original["dataset"].strip(), original["method"].strip()
            if not code or method not in METHODS or method in tables.get(code, {}):
                raise ValueError(f"Unknown or duplicate dataset/method: {code}/{method}")
            row = dict(runs=int(original["runs"]), top_n=int(original["top_n"]))
            if row["runs"] < 1 or row["top_n"] < 1:
                raise ValueError("runs and top_n must be positive")
            cutoffs.add(row["top_n"])
            for metric in METRICS:
                mean = optional_number(original[f"{metric}_mean"], metric, metric != "score_seconds")
                sd = optional_number(original[f"{metric}_sd"], metric + " SD")
                if mean is None and sd is not None:
                    raise ValueError("A standard deviation needs a defined mean")
                row[f"{metric}_mean"], row[f"{metric}_sd"] = mean, sd
            tables.setdefault(code, {})[method] = row
    if not tables or len(cutoffs) != 1 or len({tuple(sorted(t)) for t in tables.values()}) != 1:
        raise ValueError("Results need matching methods and top_n across datasets")
    return tables


def draw_panel(ax, tables, metric, label, methods):
    from matplotlib.ticker import PercentFormatter

    datasets = [code for code in DATASETS if code in tables]
    datasets.extend(code for code in tables if code not in DATASETS)
    positions = np.arange(len(datasets))
    width = 0.8 / len(methods)
    scale = 1000 if metric == "score_seconds" else 1
    colors = dict(zip(METHODS, COLORS))
    for index, method in enumerate(methods):
        means = [tables[code][method][f"{metric}_mean"] for code in datasets]
        errors = [tables[code][method][f"{metric}_sd"] for code in datasets]
        means = [np.nan if value is None else scale * value for value in means]
        errors = [0 if value is None else scale * value for value in errors]
        offset = (index - (len(methods) - 1) / 2) * width
        ax.bar(positions + offset, means, width, yerr=errors, label=METHODS[method],
               color=colors[method], capsize=2, error_kw={"linewidth": 0.8})
    ax.set_xticks(positions, [DATASETS.get(code, code) for code in datasets])
    ax.set_ylabel(label)
    ax.set_ylim(bottom=0)
    if metric != "score_seconds":
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis="y", color="#E5E5E5")
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def plot_results(tables, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = project_path(output)
    output.mkdir(parents=True, exist_ok=True)
    first = next(iter(tables.values()))
    methods = [method for method in METHODS if method in first]
    top_n = next(iter(first.values()))["top_n"]
    labels = ("Average precision", "AUROC", f"Precision in top {top_n}",
              f"Recall in top {top_n}", "Scoring time (ms)")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, metric, label in zip(axes.flat, METRICS, labels):
        draw_panel(ax, tables, metric, label, methods)
    handles, names = axes[0, 0].get_legend_handles_labels()
    axes[1, 2].axis("off")
    fig.legend(handles, names, loc="upper center", ncol=len(methods), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for extension in ("png", "pdf"):
        fig.savefig(output / f"benchmark.{extension}", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    output = project_path(args.output)
    plot_results(read_results(output), output)
    print(f"Saved the grouped benchmark figure to {output}")
