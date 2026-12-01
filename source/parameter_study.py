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
    labels = {"e": "Enzyme", "ic": "Ion channel", "gpcr": "GPCR", "nr": "Nuclear receptor"}
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, (panel, parameter) in zip(axes, panels):
        points = [r for r in summary if r["panel"] == panel]
        for dataset in sorted({r["dataset"] for r in points}):
            line = [r for r in points if r["dataset"] == dataset]
            ax.plot([r["value"] for r in line], [r["mean_validation_ap"] for r in line],
                    marker="o", label=labels.get(dataset, dataset))
        ax.set_title(panel)
        ax.set_xlabel("Neighbour count k" if parameter == "k" else "Drug-side weight α")
        ax.set_xticks(sorted({r["value"] for r in points}))
        ax.grid(axis="y", alpha=.25)
        if not points:
            ax.text(.5,.5,"Rule not evaluated", transform=ax.transAxes, ha="center")
    axes[0].set_ylabel("Mean validation AP")
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    handles, names = axes[1].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0,.10,1,1))
    for ext in ("png", "pdf"):
        fig.savefig(output / f"supplementary_parameters.{ext}", dpi=250)
    plt.close(fig)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parameter_study(parser.parse_args().output)
