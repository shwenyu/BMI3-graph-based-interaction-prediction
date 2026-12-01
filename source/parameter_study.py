"""Summarise validation trials and draw supplementary figure S1."""
import csv
from collections import defaultdict
from statistics import mean

from data import project_path


def parameter_study(output, plot=True):
    output = project_path(output)
    with (output / "parameters.csv").open(newline="") as handle:
        trials = list(csv.DictReader(handle))
    panels = (("Active Top-k", "k"), ("Full-neighbour fusion", "alpha"),
              ("Top-k fusion", "alpha"))
    scores = defaultdict(dict)
    selected = []
    for row in trials:
        dataset, seed = row["dataset"], int(row["seed"])
        topk = row["method"] == "two-sided-topk"
        if row["selected"] == "True":
            selected.append(row)
        for panel, parameter in panels:
            needs_topk = panel != "Full-neighbour fusion"
            if needs_topk != topk:
                continue
            if parameter == "k" and row["neighbor_rule"] != "active":
                continue
            key = panel, dataset, float(row[parameter])
            ap = float(row["validation_ap"])
            scores[key][seed] = max(ap, scores[key].get(seed, ap))
    summary = [dict(panel=p, dataset=d, value=v, seeds=len(s), mean_validation_ap=mean(s.values()))
               for (p, d, v), s in sorted(scores.items())]
    for name, rows in (("parameter_curves", summary), ("selected_parameters", selected)):
        with (output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    if not plot:
        return
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter
    from plot_benchmark import style_panel
    styles = {"e": ("#80a2d3", "o"), "ic": ("#f5b264", "s"),
              "gpcr": ("#57c1b5", "^"), "nr": ("#bbcf5c", "D")}
    labels = {"e": "Enzyme", "ic": "Ion channel", "gpcr": "GPCR", "nr": "Nuclear receptor"}
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), sharey=True)
    seeds = sorted({int(row["seed"]) for row in trials})
    seed_label = f"seed {seeds[0]}" if len(seeds) == 1 else f"mean across {len(seeds)} seeds"
    if len(seeds) > 1 and seeds == list(range(seeds[0], seeds[-1] + 1)):
        seed_label = f"mean across seeds {seeds[0]}–{seeds[-1]}"
    fig.suptitle(f"Two-sided fusion weight · {seed_label}", fontsize=16, fontweight="bold")
    for ax, (panel, parameter) in zip(axes, panels[1:]):
        points = [r for r in summary if r["panel"] == panel]
        present = {r["dataset"] for r in points}
        ordered = [d for d in labels if d in present] + sorted(present.difference(labels))
        for dataset in ordered:
            line = [r for r in points if r["dataset"] == dataset]
            color, marker = styles.get(dataset, (None, "o"))
            ax.plot([r["value"] for r in line], [r["mean_validation_ap"] for r in line],
                    color=color, marker=marker, linewidth=2, label=labels.get(dataset, dataset))
        style_panel(ax, panel)
        ax.set_xlabel("Neighbour count k" if parameter == "k" else "Drug-side weight α")
        ax.set_xticks(sorted({r["value"] for r in points}))
        if not points:
            ax.text(.5,.5,"Rule not evaluated", transform=ax.transAxes, ha="center")
    peak = max(r["mean_validation_ap"] for r in summary if r["panel"] != "Active Top-k")
    axes[0].set_ylim(0, min(1.05, max(.05, peak * 1.08)))
    axes[0].set_ylabel("Mean validation AP")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.subplots_adjust(left=.075, right=.985, bottom=.24, top=.74, wspace=.14)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"supplementary_parameters.{ext}", dpi=250)
    plt.close(fig)

    choices = [r for r in selected if r["method"] == "two-sided-topk"]
    datasets = [d for d in labels if any(r["dataset"] == d for r in choices)]
    datasets += sorted({r["dataset"] for r in choices}.difference(datasets))
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.1 * len(datasets), 3.4),
                             sharey=True, squeeze=False)
    ticks = sorted({int(r["k"]) for r in trials if r["k"]})
    for ax, dataset in zip(axes[0], datasets):
        rows = sorted((r for r in choices if r["dataset"] == dataset), key=lambda r: int(r["seed"]))
        positions = range(len(rows))
        color, marker = styles.get(dataset, (None, "o"))
        ax.plot(positions, [int(r["k"]) for r in rows], color=color, marker=marker, linewidth=2)
        ax.set_xticks(positions, [r["seed"] for r in rows], fontsize=8, rotation=45 if len(rows)>12 else 0)
        ax.set_yticks(ticks)
        ax.margins(y=.12)
        style_panel(ax, labels.get(dataset, dataset))
    axes[0, 0].set_ylabel("Selected k")
    fig.supxlabel("Split seed", fontsize=11)
    fig.suptitle("Neighbour count selected by validation AP", fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=.085, right=.985, bottom=.20, top=.72, wspace=.14)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"supplementary_selected_k.{ext}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parameter_study(parser.parse_args().output)
