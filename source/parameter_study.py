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

    # S2 profiles the active rule at interior weights where both sides contribute.
    active = [r for r in trials if r["neighbor_rule"] == "active" and 0 < float(r["alpha"]) < 1]
    if not active:
        return
    groups = defaultdict(list)
    for row in active:
        groups[row["dataset"], int(row["seed"])].append(row)
    datasets = {d for d, seed in groups}
    fig, ax = plt.subplots(figsize=(11, 5))
    for dataset in [d for d in labels if d in datasets] + sorted(datasets.difference(labels)):
        seeds = sorted(seed for d, seed in groups if d == dataset)
        best = [max(groups[dataset, seed], key=lambda r: float(r["validation_ap"])) for seed in seeds]
        color, marker = styles.get(dataset, (None, "o"))
        ax.plot(seeds, [int(r["k"]) for r in best], color=color, marker=marker,
                linewidth=2.5, markersize=8, label=labels.get(dataset, dataset))
    ax.set(xlabel="Split seed", ylabel="Selected k", title="Active rule only",
           xticks=sorted({seed for d, seed in groups}), yticks=sorted({int(r["k"]) for r in active}))
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + (high - low) * .18)
    ax.grid(axis="y", color="#e4e4e4")
    ax.legend(loc="upper center", frameon=False, ncol=4)
    fig.suptitle("Neighbour count selected by validation AP", fontsize=20, fontweight="bold")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(output / f"supplementary_selected_k.{ext}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parameter_study(parser.parse_args().output)
