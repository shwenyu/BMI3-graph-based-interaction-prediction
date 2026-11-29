"""Plot saved benchmark summaries and optional individual PR/ROC curves."""
import argparse
from collections import defaultdict
import os
from pathlib import Path
import tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "bmi3-matplotlib"))
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np

from summarize_results import read_csv


def number(value):
    return float(value) if value not in (None, "") else np.nan


def save_figure(figure, directory, name):
    figure.savefig(directory / (name + ".png"), dpi=180, bbox_inches="tight")
    figure.savefig(directory / (name + ".pdf"), bbox_inches="tight",
                   metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def plot_summary(summary, output):
    groups = defaultdict(list)
    fields = ("dataset", "mode", "test_fraction", "validation_fraction", "restore_validation",
              "top_n", "implementation", "protocol_hash", "input_digest", "code_digest")
    for row in summary:
        groups[tuple(row[field] for field in fields)].append(row)
    for group_number, (key, rows) in enumerate(sorted(groups.items())):
        context = dict(zip(fields, key))
        names = [r["method"] for r in rows]
        title = (f"{context['dataset']} | {context['mode']} | test={context['test_fraction']} | "
                 f"restore validation={context['restore_validation']}")
        stem = f"{context['dataset']}_{context['mode']}_test{context['test_fraction']}_{group_number}"
        fig, axes = plt.subplots(2, 2, figsize=(13, 9))
        measures = (("ap", "Average precision"), ("auroc", "AUROC"),
                    ("macro_top_precision", f"Macro precision@{context['top_n']}"),
                    ("macro_top_recall", f"Macro recall@{context['top_n']}"))
        for ax, (metric, label) in zip(axes.flat, measures):
            means = [number(r[metric + "_mean"]) for r in rows]
            stds = [number(r[metric + "_std"]) for r in rows]
            ax.bar(names, means, color="#347AA5")
            defined = np.isfinite(means) & np.isfinite(stds)
            if np.any(defined):
                ax.errorbar(np.flatnonzero(defined), np.asarray(means)[defined],
                            yerr=np.asarray(stds)[defined], fmt="none", capsize=3, color="black")
            ax.set_title(label)
            ax.set_ylim(0, max(1.02, max((v + (s if np.isfinite(s) else 0)
                         for v, s in zip(means, stds) if np.isfinite(v)), default=1) * 1.05))
            ax.tick_params(axis="x", labelrotation=45)
            ax.grid(axis="y", alpha=.25)
        fig.suptitle(title + "\nError bars: sample SD; absent when n < 2", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .94))
        save_figure(fig, output, stem + "_performance")
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        for ax, metric, label in zip(axes, ("score_seconds", "score_peak_traced_mib"),
                                    ("Final scoring time (seconds)", "Peak traced scoring allocations (MiB; not RSS)")):
            ax.bar(names, [number(r[metric + "_mean"]) for r in rows], color="#B36B36")
            ax.set_title(label)
            ax.tick_params(axis="x", labelrotation=45)
            ax.grid(axis="y", alpha=.25)
        fig.suptitle(title)
        fig.tight_layout(rect=(0, 0, 1, .94))
        save_figure(fig, output, stem + "_efficiency")


def plot_curves(root, output):
    for path in sorted(root.rglob("curves.npz")):
        with np.load(path, allow_pickle=False) as curves:
            methods = sorted({name.split("__", 1)[0] for name in curves.files})
            fig, axes = plt.subplots(1, 2, figsize=(11, 5))
            for method in methods:
                recall = curves[f"{method}__recall"]
                precision = curves[f"{method}__precision"]
                fpr = curves[f"{method}__fpr"]
                axes[0].step(recall, precision, where="pre", label=method)
                axes[1].plot(fpr, recall, label=method)
            axes[0].set(xlabel="Recall", ylabel="Precision", title="Precision-recall")
            axes[1].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC")
            axes[1].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=.8)
            for ax in axes:
                ax.set_xlim(0, 1)
                ax.set_ylim(0, 1.02)
                ax.grid(alpha=.25)
            axes[1].legend(fontsize=8)
            relative = path.parent.relative_to(root)
            fig.suptitle(str(relative) + " | provisional background negatives")
            fig.tight_layout(rect=(0, 0, 1, .94))
            save_figure(fig, output, "curves_" + "_".join(relative.parts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Completed experiment directory")
    parser.add_argument("--output", type=Path, help="Defaults to INPUT/figures")
    parser.add_argument("--curves", action="store_true", help="Also plot each split's PR and ROC curves")
    args = parser.parse_args()
    summary = read_csv(args.input / "summary.csv")
    if not summary:
        raise ValueError("Summary has no rows")
    output = args.output or args.input / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plot_summary(summary, output)
    if args.curves:
        plot_curves(args.input, output)
    print(f"Saved figures: {output.resolve()}")


if __name__ == "__main__":
    main()
