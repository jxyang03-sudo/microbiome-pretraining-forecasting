"""Main figures 1 (A) and 2 (B) from the aggregate figure data (fig_data.py output); writes PNG and SVG next to itself.

Usage: python make_main_figure.py a|b
Layout approved on 2026-12-09 (draft figure_drafts_20261209/b_main_draft.png). Changes from the draft: the y axis
is the absolute paired difference in patient-macro CLR MSE, the x axis is labeled with the number of labeled
training patients per fold (log2 spacing), and the palette was checked with the reference validator (light mode,
all pairs: CVD Delta E 12.6, normal-vision 23.0; contrast below 3:1 for slots 2 and 3, relieved by marker shape,
line style and the legend).
v2 (after review): reads the pairing-checked data in checked_v2/; the legend uses the arm codes P2 and P1, which the
figure legend text defines; outputs carry the suffix _v2.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
MODEL_NAME = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
STYLE = [("#257de0", "o", "-", 2.0), ("#f47230", "s", "--", 1.3), ("#00b894", "^", "--", 1.3)]
FIGURES = {
    "b": {"pairs": [("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch")],
          "labels": ["P2 − P1", "P2 − Scratch", "P1 − Scratch"],
          "name": "main_figure_2_B_v3"},
    "a": {"pairs": [("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch")],
          "labels": ["With history − single visit", "With history − Scratch", "Single visit − Scratch"],
          "name": "main_figure_1_A_v3"},
}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def series(view, pairs):
    levels = sorted(view["levels"], key=int)
    out = []
    for a, b in pairs:
        rows = []
        for lv in levels:
            c = {(x["first"], x["second"]): x for x in view["levels"][lv]["contrasts"]}[a, b]
            rows.append((c["mean_difference"], *c["ci95"]))
        out.append(np.array(rows))
    return [int(x) for x in levels], out


def main(which):
    spec = FIGURES[which]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), sharey=True)
    offsets = (-0.09, 0.0, 0.09)                                   # dodge in log2 units
    for j, cohort in enumerate(COHORTS):
        for i, model in enumerate(MODELS):
            ax = axes[i, j]
            view = json.loads((HERE / "checked_v2" / f"{which}_{cohort}_{model}.json").read_text(encoding="utf-8"))
            levels, data = series(view, spec["pairs"])
            x = np.log2(levels)
            ax.axhline(0, color=INK2, lw=0.9, zorder=1)
            for (color, marker, ls, lw), v, dx in zip(STYLE, data, offsets):
                ax.plot(x + dx, v[:, 0], color=color, ls=ls, lw=lw, zorder=3)
                ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=color,
                            elinewidth=lw * 0.8, capsize=0, zorder=2)
                ax.plot(x + dx, v[:, 0], ls="none", marker=marker, ms=5.5, mfc=color, mec="white", mew=1.0, zorder=4)
            ax.set_xticks(x, [str(v) for v in levels])
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            n = {view["levels"][lv]["n_test_patients"] for lv in view["levels"]}
            ax.set_title(f"{cohort} · {MODEL_NAME[model]}  (test n = {'/'.join(map(str, sorted(n)))})",
                         fontsize=9.5, loc="left", color=INK)
            if i == 1:
                ax.set_xlabel("Labeled training patients per fold")
            if j == 0:
                ax.set_ylabel("Paired difference in CLR MSE")
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=m, ms=5.5, mfc=c, mec="white") for c, m, ls, lw in STYLE]
    fig.legend(handles, spec["labels"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.01, 0.005, "Below zero: the first arm has the lower error. Bars: 95% patient-bootstrap intervals. "
             "Exploratory comparison.", fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    for ext in ("png", "svg"):
        fig.savefig(HERE / f"{spec['name']}.{ext}", dpi=300)


if __name__ == "__main__":
    main(sys.argv[1])
