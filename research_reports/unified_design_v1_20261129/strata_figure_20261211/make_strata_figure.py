"""Figure: forecast error by realized compositional change, MSK, 8 labeled patients per fold (aggregates of strata7_v2.json).

Usage: .venvs/figures-v1/Scripts/python.exe make_strata_figure.py   (writes PNG and SVG next to itself)
Two panels (HyperIMTS, t-PatchGNN). x: tertiles of the Bray-Curtis dissimilarity between the last history visit and the
target visits; y: patient-level CLR MSE, mean over the stratum's patients, with 95% stratified patient-bootstrap intervals.
Series: forecasting pretraining (P2), Scratch, History Mean, pooled ridge regression (the stronger linear reference in MSK).
Palette: neural series take categorical slots 1-2 of the reference palette (validated earlier with slot 3: CVD 12.6,
normal 23.0); references are neutral grays with dashed/dotted lines and distinct markers, plus a legend. v2: no unpaired intervals (between-patient spread would hide the paired comparisons), shared x label. v3: footnote moved to the figure legend text.
"""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "benchmarks/unified_abc_v1_posthoc7/strata7_v2.json"
SRC_SHA = "cb5284b631530ce7a9ba00243a9613b994a881a85a0cd17265149c36bc0802e3"
COHORT, LEVEL, FEATURE = "MSK", "8", "bc_last_history_to_target"
MODELS = (("M2", "HyperIMTS"), ("TPG", "t-PatchGNN"))
SERIES = (("P2p", "Forecasting pretraining (P2)", "#257de0", "o", "-", 2.0),
          ("Scratch", "Scratch", "#f47230", "s", "-", 1.6),
          ("history_mean", "History Mean", "#4d4d4d", "D", "--", 1.3),
          ("pooled_ridge", "Pooled ridge regression", "#9a9a9a", "^", ":", 1.5))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
NAME = "figure_strata_MSK_8_v3"


def main():
    raw = SRC.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_SHA:
        raise ValueError("strata7_v2.json changed")
    data = json.loads(raw)["cohorts"][COHORT]
    plt.rcParams.update({"font.size": 9, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), sharey=True)
    for ax, (model, title) in zip(axes, MODELS):
        strata = data["models"][model][LEVEL][FEATURE]
        x = np.arange(len(strata))
        for key, label, color, marker, ls, lw in SERIES:
            m = np.array([g["absolute"][key]["mean"] for g in strata])
            ax.plot(x, m, color=color, ls=ls, lw=lw, zorder=3)
            ax.plot(x, m, ls="none", marker=marker, ms=6, mfc=color, mec="white", mew=1.0, zorder=4)
        ticks = [f"{['Low', 'Middle', 'High'][i]}\n{g['min']:.2f}–{g['max']:.2f}\n(n = {g['patients']})"
                 for i, g in enumerate(strata)]
        ax.set_xticks(x, ticks)
        ax.set_xlim(-0.4, len(strata) - 0.6)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"MSK · {title}", fontsize=9.5, loc="left", color=INK)
    axes[0].set_ylabel("Patient-level CLR MSE")
    handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=mk, ms=6, mfc=c, mec="white") for _, _, c, mk, ls, lw in SERIES]
    fig.legend(handles, [s[1] for s in SERIES], loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=8)
    fig.supxlabel("Compositional change from the last history visit to the target visits (Bray–Curtis tertile)",
                  fontsize=9, y=0.03)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    for ext in ("png", "svg"):
        out = HERE / f"{NAME}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None)
        print(out, hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
