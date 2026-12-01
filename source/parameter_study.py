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
    fig, (k_ax, full_ax, topk_ax) = plt.subplots(1, 3, figsize=(12.5, 4))
    topk_ax.sharey(full_ax)
    choices = [r for r in selected if r["method"] == "two-sided-topk"]
    present = {r["dataset"] for r in choices}
    datasets = [d for d in labels if d in present] + sorted(present.difference(labels))
    seeds = sorted({int(r["seed"]) for r in choices})
    for i, dataset in enumerate(datasets):
        color, marker = styles.get(dataset, (None, "o"))
        line = dict(color=color, marker=marker, linewidth=1.8, label=labels.get(dataset, dataset))
        rows = sorted((r for r in choices if r["dataset"] == dataset), key=lambda r: int(r["seed"]))
        # Open markers of different sizes make coincident selections visible.
        k_ax.plot([int(r["seed"]) for r in rows], [int(r["k"]) for r in rows],
                  markerfacecolor="none", markersize=max(4, 10 - 1.7*i), **line)
        for ax, (panel, _) in zip((full_ax, topk_ax), panels[1:]):
            points = [r for r in summary if r["panel"] == panel and r["dataset"] == dataset]
            ax.plot([r["value"] for r in points], [r["mean_validation_ap"] for r in points], **line)

    style_panel(k_ax, "Selected neighbour count")
    k_ax.set(xlabel="Split seed", ylabel="Selected k", yticks=sorted({int(r["k"]) for r in trials if r["k"]}))
    k_ax.set_xticks(seeds)
    k_ax.tick_params(axis="x", labelrotation=45 if len(seeds) > 12 else 0)
    k_ax.margins(y=.12)
    for ax, (panel, _) in zip((full_ax, topk_ax), panels[1:]):
        style_panel(ax, panel)
        ax.set_xlabel("Drug-side weight α")
        ax.set_xticks(sorted({r["value"] for r in summary if r["panel"] == panel}))
    full_ax.set_ylabel("Mean validation AP")
    full_ax.set_ylim(bottom=0)
    full_ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    topk_ax.tick_params(labelleft=False)
    handles, names = full_ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Neighbour count and two-sided fusion weight", fontsize=16, fontweight="bold")
    fig.subplots_adjust(left=.06, right=.985, bottom=.25, top=.75, wspace=.30)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"supplementary_parameters.{ext}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parameter_study(parser.parse_args().output)
