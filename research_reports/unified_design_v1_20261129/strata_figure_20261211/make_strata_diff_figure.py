"""Figure 3 (paired differences): forecast error differences by realized compositional change, MSK, 8 labeled patients.

Usage: .venvs/figures-v1/Scripts/python.exe make_strata_diff_figure.py   (writes PNG, SVG and PDF next to itself)
Rows: forecasting pretraining (P2 - Scratch, P2 - History Mean) and pretraining with history vs single visit
(with history - single visit, single visit - Scratch). Columns: HyperIMTS, t-PatchGNN. x: tertiles of the Bray-Curtis
dissimilarity between the last history visit and the target visits; y: paired difference in patient-level CLR MSE
(mean over the stratum's patients) with 95% stratified patient-bootstrap intervals, as reported in the text.
Sources (SHA-256 checked): strata7.json for arm - arm contrasts (P2p - Scratch, Ah15 - As15, As15 - Scratch);
strata7_v3.json for P2p - History Mean. The strata of the two files are identical (gated in strata7_v3).
Styles follow main Figures 1 and 2 for the same contrasts (Ah15 - As15 blue circle, As15 - Scratch aqua triangle,
P2 - Scratch orange square); P2 - History Mean is dark gray with a diamond (History Mean's marker in the absolute
figure). Palette slots 1-3 validated earlier (CVD 12.6, normal 28.1); contrast relieved by markers and legend.
v3: row legend inside the left panel (lower left, empty area); v2 legend collided with the row heading.
v2: interval bars always solid (v1 drew them in the series line style), row legend on its own line below the
row heading (v1 legend overlapped the heading); v1 output kept.
The absolute-error version (make_strata_figure_2x2.py, figure_strata_MSK_8_2x2_v4) moves to the Supplement.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parents[2] / "benchmarks/unified_abc_v1_posthoc7"
V1 = (BENCH / "strata7.json", "3b03b8e5620ac47e01cbcdfdb6b1f011620f4f10711197363a38f4bfc3b1f59c")
V3 = (BENCH / "strata7_v3.json", "fbe3130d876246a44573e945d339f734371763ff8112301b0ec2af48269cac32")
COHORT, LEVEL, FEATURE = "MSK", "8", "bc_last_history_to_target"
MODELS = (("M2", "HyperIMTS"), ("TPG", "t-PatchGNN"))
# (source, key, legend label, color, marker, line style, line width)
ROWS = (("Forecasting pretraining (P2)",
         (("v1", "P2p - Scratch", "P2 − Scratch", "#f47230", "s", "--", 1.4),
          ("v3", "P2p - history_mean", "P2 − History Mean", "#4d4d4d", "D", ":", 1.4))),
        ("Pretraining with history vs. single-visit pretraining",
         (("v1", "Ah15 - As15", "With history − single visit", "#257de0", "o", "-", 2.0),
          ("v1", "As15 - Scratch", "Single visit − Scratch", "#00b894", "^", "--", 1.4))))
OFFSETS = (-0.08, 0.08)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = "figure_strata_MSK_8_diff_v3"


def load(path, sha):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{path.name} changed")
    return json.loads(raw)["cohorts"][COHORT]["models"]


def values(src, model, key):
    """(3, 3) array of mean difference, lower, upper per tertile; and the tertile descriptions."""
    if src == "v1":
        strata = SRC["v1"][model][LEVEL][key][FEATURE]["strata"]
        rows = [(g["mean_difference"], *g["ci95"]) for g in strata]
    else:
        strata = SRC["v3"][model][LEVEL][FEATURE]
        rows = [(g["differences"][key]["mean_difference"], *g["differences"][key]["ci95"]) for g in strata]
    return np.array(rows), strata


SRC = {}


def main():
    SRC["v1"], SRC["v3"] = load(*V1), load(*V3)
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none",
                         "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 7.0), layout="constrained")
    rows = fig.subfigures(2, 1)
    letters = iter("abcd")
    for (row_title, series), sub in zip(ROWS, rows):
        axes = sub.subplots(1, 2, sharey=True)
        sub.suptitle(row_title, x=0.01, ha="left", fontsize=9.5, fontweight="bold")
        for ax, (model, title) in zip(axes, MODELS):
            ax.axhline(0, color=INK2, lw=0.9, zorder=1)
            bounds = None
            for (src, key, _, color, marker, ls, lw), dx in zip(series, OFFSETS):
                v, strata = values(src, model, key)
                desc = [(g["min"], g["max"], g["patients"]) for g in strata]
                if bounds is None:
                    bounds = desc
                elif desc != bounds:
                    raise ValueError("strata differ between sources")
                x = np.arange(len(v)) + dx
                ax.plot(x, v[:, 0], color=color, ls=ls, lw=lw, zorder=3)
                ax.vlines(x, v[:, 1], v[:, 2], colors=color, linestyles="solid", lw=max(lw * 0.8, 1.2), zorder=2)
                ax.plot(x, v[:, 0], ls="none", marker=marker, ms=5.5, mfc=color, mec="white", mew=1.0, zorder=4)
            ticks = [f"{['Low', 'Middle', 'High'][i]}\n{lo:.3f}–{hi:.3f}\n(n = {n})" for i, (lo, hi, n) in enumerate(bounds)]
            ax.set_xticks(np.arange(len(bounds)), ticks)
            ax.set_xlim(-0.4, len(bounds) - 0.6)
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{next(letters)}   {title}", fontsize=9, loc="left", color=INK)
        axes[0].set_ylabel("Paired difference in CLR MSE")
        handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=m, ms=5.5, mfc=c, mec="white")
                   for _, _, _, c, m, ls, lw in series]
        axes[0].legend(handles, [s[2] for s in series], loc="lower left", frameon=False, fontsize=8)
    fig.supxlabel("Compositional change from the last history visit to the target visits (Bray–Curtis tertile)",
                  fontsize=9)
    for ext in ("png", "svg", "pdf"):
        out = HERE / f"{NAME}.{ext}"
        if out.exists():
            raise FileExistsError(out)
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
