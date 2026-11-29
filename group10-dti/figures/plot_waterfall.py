"""Draw Group 10's hatched PR waterfall with Matplotlib.

Run in the extracted folder: python plot_waterfall.py
Optional: python plot_waterfall.py --data pr_profiles.csv --out figures
Requirements: Python 3.10+, NumPy, Matplotlib 3.7+.

Drawing reference: the supplied figure04_3d_hatched.py (perspective panes,
hatched curtains and observed-value markers). The PR data and plot are specific
to the Group 10 benchmark. Precision at k/n is the precision at the first tied
score threshold recovering at least k hidden edges. Its mean over k equals AP.
"""
import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np


FAMILIES = {"e": "Enzymes", "ic": "Ion channels",
            "gpcr": "GPCRs", "nr": "Nuclear receptors"}
# Depth order, front to back. The label also identifies the depth-axis tick.
METHODS = [
    ("drug_only", "D", "Drug only", "#806197", "#E3D9EA", "o"),
    ("protein_only", "P", "Protein only", "#3E795F", "#D6E8DB", "s"),
    ("dti_diffusion", "N", "DTI diffusion", "#AF623A", "#F2D9C6", "^"),
    ("fusion", "F", "Tuned fusion", "#236C80", "#BBDBE4", "D"),
]
INK = "#24343C"
MUTED = "#56646B"


def read_profiles(path):
    profiles = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["family"], row["method"], int(row["seed"]))
            recovered = int(row["hidden_edges_recovered"])
            total = int(row["hidden_edges_total"])
            precision = float(row["precision"])
            if not 1 <= recovered <= total or not 0 <= precision <= 1:
                raise ValueError(f"Invalid precision or recall count for {key}")
            if recovered in profiles[key]:
                raise ValueError(f"Duplicate recall point for {key}")
            profiles[key][recovered] = (total, precision)

    result = {}
    for family in FAMILIES:
        expected_seeds = None
        expected_n = None
        for method, *_ in METHODS:
            runs = sorted((seed, data) for (g, m, seed), data in profiles.items()
                          if g == family and m == method)
            seeds = [seed for seed, _ in runs]
            if len(seeds) < 2 or (expected_seeds is not None and seeds != expected_seeds):
                raise ValueError(f"Need at least two matched splits for {family}/{method}")
            expected_seeds = seeds
            curves = []
            for seed, data in runs:
                n = len(data)
                if set(data) != set(range(1, n + 1)) or any(v[0] != n for v in data.values()):
                    raise ValueError(f"Incomplete recall grid for {family}/{method}/{seed}")
                if expected_n is not None and expected_n != n:
                    raise ValueError(f"Different hidden-edge counts within {family}")
                expected_n = n
                curves.append([data[k][1] for k in range(1, n + 1)])
            result[family, method] = np.asarray(curves)
    return result


def style_axes(ax):
    ax.view_init(elev=24, azim=-54)
    ax.set_box_aspect((1.72, 1.42, 1.03), zoom=1.07)
    ax.set(xlim=(0, 1), ylim=(-.12, 3.12), zlim=(0, 1))
    ax.set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
    ax.set_yticks(range(4), [m[1] for m in METHODS])
    ax.set_zticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
    ax.set_xlabel("Recall", labelpad=1)
    ax.set_zlabel("Precision", labelpad=1)
    for axis, tint in zip((ax.xaxis, ax.yaxis, ax.zaxis),
                          ("#FAFAFA", "#FAFBFB", "#F3F5F5")):
        axis.set_pane_color(to_rgba(tint))
        axis.pane.set_edgecolor("#B7C0C1")
        axis.pane.set_linewidth(.7)
        axis.line.set_color("#708083")
        axis.line.set_linewidth(.7)
        axis._axinfo["grid"].update(color="#DAE0E1", linewidth=.55)
        axis.set_tick_params(labelsize=8.1, pad=.2, width=.6)
    for label, method in zip(ax.get_yticklabels(), METHODS):
        label.set_color(method[3])
        label.set_fontweight("bold")
    ax.zaxis.set_tick_params(pad=3)


def draw_curtain(ax, depth, method, values):
    _, _, _, dark, light, marker = method
    n = values.shape[1]
    # Interval ((k-1)/n, k/n] uses its measured precision. This preserves AP.
    mean = values.mean(axis=0)
    sd = values.std(axis=0, ddof=1)
    boundaries = np.arange(n + 1) / n
    xs = np.column_stack((boundaries[:-1], boundaries[1:])).ravel()
    zs = np.repeat(mean, 2)
    ys = np.full_like(xs, depth)
    polygon = list(zip(xs, ys, zs)) + [(1, depth, 0), (0, depth, 0)]
    curtain = Poly3DCollection(
        [polygon], facecolors=to_rgba(light, .42), edgecolors=to_rgba(dark, .34),
        linewidths=.26, hatch="//", zorder=2 + .1 * (3 - depth))
    ax.add_collection3d(curtain)
    ax.plot([0, 1], [depth, depth], [0, 0], color=dark, alpha=.45, lw=.65, zorder=2.5)
    line, = ax.plot(xs, ys, zs, color=dark, lw=1.55, zorder=5 + .1 * (3 - depth))
    line.set_path_effects([patheffects.Stroke(linewidth=2.2, foreground="#FFFFFF"),
                           patheffects.Normal()])
    # Place the marks halfway into the observed steps nearest the reference recalls.
    # For n=9 this keeps markers distinct and avoids ambiguous positions on jumps.
    bins = np.unique(np.clip(np.ceil(n * np.array([.2, .4, .6, .8])).astype(int)-1, 0, n-1))
    for index in bins:
        x = (index + .5)/n
        lower, upper = np.clip([mean[index]-sd[index], mean[index]+sd[index]], 0, 1)
        ax.plot([x, x], [depth, depth], [lower, upper], color=dark, lw=.85,
                zorder=6, alpha=.94)
        ax.plot([x], [depth], [mean[index]], marker=marker, ms=3.8, color=dark,
                markeredgecolor="white", markeredgewidth=.45, zorder=7)


def render(profiles, out):
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2,
        "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 9,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "pdf.fonttype": 42, "hatch.linewidth": .35, "hatch.color": "#86989B",
    })
    fig = plt.figure(figsize=(13.6, 9.65), facecolor="white")
    fig.text(.049, .966, "Precision–recall across target families", fontsize=23,
             fontweight="bold", va="top")
    fig.text(.050, .920, "Yamanishi drug–target networks   ·   80/10/10 random edge holdout   ·   Five matched splits",
             fontsize=10.5, color=MUTED, va="top")
    handles = [Line2D([], [], color=dark, lw=1.65, marker=marker, markersize=5,
                      label=f"{code}   {name}") for _,code,name,dark,_,marker in METHODS]
    fig.legend(handles=handles, frameon=False, ncol=4, loc="upper left",
               bbox_to_anchor=(.044,.892), borderaxespad=0, columnspacing=2.7,
               handletextpad=.6, fontsize=9.5)
    for panel, (family, name) in enumerate(FAMILIES.items()):
        col, row = panel % 2, panel // 2
        x = .050 + .486*col
        top = .817 - .370*row
        ref = profiles[family, METHODS[0][0]]
        fig.text(x, top, f"{'ABCD'[panel]}   {name}", fontsize=14,
                 fontweight="bold", va="top")
        fig.text(x, top-.030, f"{ref.shape[1]} hidden edges / split", fontsize=8.7,
                 color=MUTED, va="top")
        fig.text(x, top-.099, "Mean AP", fontsize=9.1, color=INK, fontweight="bold")
        for i, (method, code, _, dark, _, _) in enumerate(reversed(METHODS)):
            y = top - .129 - i*.034
            fig.text(x, y, code, color=dark, fontweight="bold", fontsize=9.5)
            fig.text(x+.017, y, f"{profiles[family,method].mean():.3f}",
                     color=dark, fontsize=10.5)
        ax = fig.add_axes([x+.065, top-.332, .365, .348], projection="3d",
                          proj_type="persp", focal_length=2.8, computed_zorder=False)
        style_axes(ax)
        for depth in reversed(range(len(METHODS))):
            method = METHODS[depth]
            draw_curtain(ax, depth, method, profiles[family, method[0]])
    fig.text(.05, .054, "Steps show mean precision. Markers show selected recall intervals; whiskers span ±1 sample SD, clipped to [0, 1].",
             fontsize=9.5, color=INK)
    fig.text(.05, .026, "Yamanishi et al. (2008)   ·   Group 10   ·   Figure production assisted by OpenAI Codex",
             fontsize=8.1, color=MUTED)
    out.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(out / f"PR_waterfall_hatched.{extension}", dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot the benchmark's five-split PR waterfalls.")
    parser.add_argument("--data", type=Path, default=here/"pr_profiles.csv")
    parser.add_argument("--out", type=Path, default=here)
    args = parser.parse_args()
    render(read_profiles(args.data), args.out)
