"""Figure 3 (2x2): forecast error by realized compositional change, MSK, 8 labeled patients per fold (strata7_v3.json).

Usage: .venvs/figures-v1/Scripts/python.exe make_strata_figure_2x2.py   (writes PNG and SVG next to itself)
Rows: comparison B (forecasting pretraining P2p vs Scratch) and comparison A (pretraining with history Ah15 vs
single-visit pretraining As15, with Scratch). Columns: HyperIMTS, t-PatchGNN. x: tertiles of the Bray-Curtis
dissimilarity between the last history visit and the target visits; y: patient-level CLR MSE, mean over the stratum's
patients (no unpaired intervals; paired differences are in the text). Shared y axis across all panels.
Palette: categorical slots 1-3 of the reference palette (validated: CVD 12.6, normal 28.1; contrast warning relieved by
the legend and distinct markers). Ah15 and As15 share slot 3 (filled solid vs hollow dash-dot), being the two arms of
comparison A. References are neutral grays (History Mean dashed; pooled ridge dotted, row B only).
v4 (after review): row headings name the arms compared, As15 hollow down-triangle drawn on top,
tick labels in both rows (equal panel heights), 3-decimal tertile bounds, PDF with embedded TrueType fonts.
v3: row headings read "Comparison A/B" (not panel letters). v2: row headings instead of long panel titles (v1 titles collided), references drawn beneath the
neural series, constrained layout with subfigures; v1 output kept. Supersedes figure_strata_MSK_8_v3 (made by make_strata_figure.py from strata7_v2.json, kept unchanged); the row B
values are identical in both sources.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "benchmarks/unified_abc_v1_posthoc7/strata7_v3.json"
SRC_SHA = "fbe3130d876246a44573e945d339f734371763ff8112301b0ec2af48269cac32"
COHORT, LEVEL, FEATURE = "MSK", "8", "bc_last_history_to_target"
MODELS = (("M2", "HyperIMTS"), ("TPG", "t-PatchGNN"))
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
# key: (legend label, color, marker, line style, line width, hollow)
STYLE = {"P2p": ("Forecasting pretraining (P2)", BLUE, "o", "-", 2.0, False),
         "Ah15": ("Pretraining with history", AQUA, "o", "-", 2.0, False),
         "As15": ("Single-visit pretraining", AQUA, "v", "-.", 1.6, True),
         "Scratch": ("Scratch", ORANGE, "s", "-", 1.6, False),
         "history_mean": ("History Mean", "#4d4d4d", "D", "--", 1.3, False),
         "pooled_ridge": ("Pooled ridge regression (top row only)", "#9a9a9a", "^", ":", 1.5, False)}
ROWS = (("B", "Forecasting pretraining (P2) vs. Scratch", ("P2p", "Scratch", "history_mean", "pooled_ridge")),
        ("A", "Pretraining with history vs. single-visit pretraining", ("Ah15", "As15", "Scratch", "history_mean")))
LEGEND_ORDER = ("P2p", "Ah15", "As15", "Scratch", "history_mean", "pooled_ridge")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = "figure_strata_MSK_8_2x2_v4"
REFERENCES = ("history_mean", "pooled_ridge")


def handle(key):
    _, c, mk, ls, lw, hollow = STYLE[key]
    return plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=mk, ms=6, mfc="white" if hollow else c,
                      mec=c if hollow else "white", mew=1.3 if hollow else 1.0)


def main():
    raw = SRC.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_SHA:
        raise ValueError("strata7_v3.json changed")
    data = json.loads(raw)["cohorts"][COHORT]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(7.2, 7.2), layout="constrained")
    top, *rows = fig.subfigures(3, 1, height_ratios=(0.11, 1, 1))
    letters = iter("abcd")
    axes_all = []
    for r, ((comp, row_title, keys), sub) in enumerate(zip(ROWS, rows)):
        axes = sub.subplots(1, 2, sharey=True)
        sub.suptitle(row_title, x=0.01, ha="left", fontsize=9.5, fontweight="bold")
        for ax, (model, title) in zip(axes, MODELS):
            strata = data["models"][model][LEVEL][FEATURE]
            x = np.arange(len(strata))
            for key in keys:
                _, color, marker, ls, lw, hollow = STYLE[key]
                ref = key in REFERENCES
                m = np.array([g["absolute"][key]["mean"] for g in strata])
                ax.plot(x, m, color=color, ls=ls, lw=lw, zorder=2 if ref else 3)
                ax.plot(x, m, ls="none", marker=marker, ms=6, mfc="white" if hollow else color,
                        mec=color if hollow else "white", mew=1.3 if hollow else 1.0, zorder=2.5 if ref else (5 if hollow else 4))
            ticks = [f"{['Low', 'Middle', 'High'][i]}\n{g['min']:.3f}–{g['max']:.3f}\n(n = {g['patients']})"
                     for i, g in enumerate(strata)]
            ax.set_xticks(x, ticks)
            ax.set_xlim(-0.4, len(strata) - 0.6)
            ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(f"{next(letters)}   {title}", fontsize=9, loc="left", color=INK)
        axes[0].set_ylabel("Mean patient-level CLR MSE")
        axes_all.extend(axes)
    lo = min(a.get_ylim()[0] for a in axes_all)
    hi = max(a.get_ylim()[1] for a in axes_all)
    for a in axes_all:
        a.set_ylim(lo, hi)
    top.legend([handle(k) for k in LEGEND_ORDER], [STYLE[k][0] for k in LEGEND_ORDER], loc="center", ncol=3,
               frameon=False, fontsize=8)
    rows[-1].supxlabel("Compositional change from the last history visit to the target visits (Bray–Curtis tertile)",
                       fontsize=9)
    plt.rcParams["pdf.fonttype"] = 42
    for ext in ("png", "svg", "pdf"):
        out = HERE / f"{NAME}.{ext}"
        if out.exists():
            raise FileExistsError(out)
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
