"""Draw the benchmark summary. AI-assisted; sources are listed in README.md."""
import argparse
import csv
import json
from math import floor, log10
from pathlib import Path

import numpy as np
from data import project_path
from significance import pairwise_tests

METHODS = {
    "random": "Random", "target-degree": "Target degree", "dti-only": "DTI paths",
    "drug-only": "Drug only", "protein-only": "Protein only",
    "two-sided": "Two-sided", "two-sided-topk": "Two-sided Top-k",
}
DATASETS = {"e": "Enzyme", "ic": "Ion channel", "gpcr": "GPCR", "nr": "Nuclear\nreceptor"}
COLORS = dict(zip(METHODS, ("#80a2d3", "#f5b264", "#82cfad", "#57c1b5",
                          "#bbcf5c", "#00baee", "#ebdf5a")))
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


def draw_panel(ax, tables, metric, label, methods, comparisons):
    from matplotlib.ticker import PercentFormatter

    datasets = [code for code in DATASETS if code in tables]
    datasets.extend(code for code in tables if code not in DATASETS)
    positions = np.arange(len(datasets))
    width = 0.76 / len(methods)
    offsets = {method: (i - (len(methods) - 1) / 2) * width for i, method in enumerate(methods)}
    runtime = metric == "score_seconds"
    values = {}
    for method in methods:
        means = [tables[dataset][method][f"{metric}_mean"] for dataset in datasets]
        values[method] = np.array([float("nan") if value is None else value for value in means])
        if runtime:
            values[method] *= 1000
            values[method][values[method] <= 0] = np.nan

    finite = [value for means in values.values() for value in means if np.isfinite(value)]
    highest = max(finite, default=0.0)
    bottom = 10 ** floor(log10(min(finite, default=1.0))) if runtime else 0.0
    if runtime:
        ax.set_yscale("log")
        ax.set_ylim(bottom, max(bottom * 10, highest * 1.65))
        ax.set_ylabel("Milliseconds (log scale)", fontsize=10)
    else:
        ax.set_ylim(0, min(1, max(0.05, highest * 1.12)))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1 if highest < 0.25 else 0))
    for method in methods:
        ax.bar(positions + offsets[method], values[method] - bottom, width,
               bottom=bottom, label=METHODS[method], color=COLORS[method])
    if not runtime:
        add_brackets(ax, datasets, values, offsets, comparisons, metric)

    ax.set_xticks(positions, [DATASETS.get(code, code) for code in datasets], fontsize=10)
    ax.set_xlim(-0.48, len(datasets) - 0.52)
    ax.tick_params(axis="y", labelsize=10)
    style_panel(ax, label)


def style_panel(ax, label):
    from matplotlib.patches import Rectangle
    ax.grid(axis="y", color="#E4E4E4", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color("#454545")
        spine.set_linewidth(0.85)
    ax.add_patch(Rectangle((0, 1), 1, 0.12, transform=ax.transAxes, clip_on=False,
                           facecolor="#E4E4E4", edgecolor="#454545", linewidth=0.85))
    ax.text(0.5, 1.06, label, transform=ax.transAxes, ha="center", va="center",
            fontsize=12, fontweight="bold")


def add_brackets(ax, datasets, values, offsets, comparisons, metric):
    upper = ax.get_ylim()[1]
    ticks = [tick for tick in ax.get_yticks() if 0 <= tick <= upper]
    step = upper * 0.095
    for index, dataset in enumerate(datasets):
        pairs = [row for row in comparisons if row["shown_in_figure"]
                 and row["dataset"] == dataset and row["metric"] == metric]
        pairs.sort(key=lambda row: offsets[row["method_a"]], reverse=True)
        highest = max((means[index] for means in values.values() if np.isfinite(means[index])), default=0)
        for level, row in enumerate(pairs, start=1):
            left = index + offsets[row["method_a"]]
            right = index + offsets[row["method_b"]]
            y = highest + level * step
            tip = y - 0.18 * step
            ax.plot([left, left, right, right], [tip, y, y, tip], color="#333333", linewidth=0.8)
            ax.text((left + right) / 2, y + 0.10 * step, row["significance"],
                    ha="center", va="bottom", fontsize=9.5)
            upper = max(upper, y + 1.40 * step)
    ax.set_yticks(ticks)
    ax.set_ylim(0, upper)


def figure_title(experiment, tables):
    title = "DTI benchmark by dataset"
    seeds = sorted(experiment.get("config", {}).get("seed", []))
    if len(seeds) == 1:
        return f"{title} · seed {seeds[0]}"
    if seeds and seeds == list(range(seeds[0], seeds[-1] + 1)):
        return f"{title} · mean across seeds {seeds[0]}–{seeds[-1]}"
    counts = {row["runs"] for table in tables.values() for row in table.values()}
    if len(counts) == 1 and min(counts) > 1:
        return f"{title} · mean across {min(counts)} seeds"
    return title


def plot_results(tables, output):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    output = project_path(output)
    output.mkdir(parents=True, exist_ok=True)
    first = next(iter(tables.values()))
    methods = [method for method in METHODS if method in first]
    top_n = next(iter(first.values()))["top_n"]
    receipt = output / "experiment.json"
    experiment = json.loads(receipt.read_text()) if receipt.is_file() else {}
    comparisons = pairwise_tests(output, experiment, tables, METRICS[:-1], methods)
    if comparisons:
        with (output / "pairwise_significance.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(comparisons)

    labels = ("Average precision (AP)", "AUROC", f"Mean precision in top {top_n} targets",
              f"Mean recall in top {top_n} targets", "Scoring time")
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.2))
    fig.subplots_adjust(left=0.063, right=0.98, bottom=0.09, top=0.86, wspace=0.25, hspace=0.42)
    fig.suptitle(figure_title(experiment, tables), fontsize=17, fontweight="bold", y=0.963)
    panels = (axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[0, 2])
    for ax, metric, label in zip(panels, METRICS, labels):
        draw_panel(ax, tables, metric, label, methods, comparisons)
    handles, names = axes[0, 0].get_legend_handles_labels()
    legend = axes[1, 2]
    legend.set_axis_off()
    legend.legend(handles, names, loc="center", bbox_to_anchor=(0.5, 0.62 if comparisons else 0.5),
                  ncol=2, frameon=False, columnspacing=1.0, fontsize=10)
    if comparisons:
        legend.text(0.5, 0.30, "Holm-adjusted p   * < 0.05   ** < 0.01   *** < 0.001",
                    fontsize=10, ha="center", va="center")
    fig.savefig(output / "benchmark.png", dpi=300)
    with plt.rc_context({"pdf.fonttype": 42}):
        fig.savefig(output / "benchmark.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output"))
    args = parser.parse_args()
    output = project_path(args.output)
    plot_results(read_results(output), output)
    print(f"Saved the grouped benchmark figure to {output}")
