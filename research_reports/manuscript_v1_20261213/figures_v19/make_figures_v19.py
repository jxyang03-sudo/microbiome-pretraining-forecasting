"""Figures new in manuscript v19 (PNG and PDF next to this script; never overwritten).

- fig6_detection_status: main-text Figure 6 (detection status of the target feature). Replaces Supplementary
  Figure S3 of v17/v18. Panels: (a) share of target cells per class (Table S13 part a); (b) NEW: share of the
  Scratch error contributed by each class with 8 training patients per fold, computed from Table S13 parts a and b as
  class share x within-class Scratch error / Scratch error over all cells; (c) contribution of each class to the
  paired difference from Scratch (Table S13 part d), as in the former Figure S3.
- figS4_patient_share: Supplementary Figure S4, heatmap of "Patients with lower error, %" for all 120 contrasts of
  Supplementary Table S2 (diverging around 50%).

Every number is parsed from supplement_v18.md (hash-checked). Helper functions and the palette are imported from
figures_v17/make_figures_v17.py (hash-checked, not modified). Checks: the class contributions in (b) add up to the
Scratch error over all cells within rounding; the share of the Scratch error in the two changed classes, over every
architecture and training size, reproduces the ranges printed in the Supplementary Results (60.0-66.2% in HMP2,
53.4-60.9% in MSK) within rounding of the inputs; Table S2 has 120 rows with one value per heatmap cell.

Run: python -B make_figures_v19.py
"""
import hashlib
import importlib.util
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
V17 = MS / "figures_v17" / "make_figures_v17.py"
SUPP = MS / "supplement_v18.md"
HASH = {V17: "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4", SUPP: "3bb142edd15169cdb2f10219f9fccf24908b83058d56f5e0a301c26ecfd2f63b"}
LOG = []


def load_v17():
    spec = importlib.util.spec_from_file_location("figs_v17", V17)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(fig, name):
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=300)
    plt.close(fig)


def fig_detection(v, supp):
    sec = v.section(supp, "### Supplementary Table S13.")
    parts = re.split(r"\nPart [a-d]\. ", sec)
    if len(parts) != 5:
        raise SystemExit("S13: parts")
    pa, pb, pc, pd = (v.rows(p) for p in parts[1:])
    share = {r[0]: np.array([v.ci(x)[0] for x in r[1:5]]) / 100 for r in pa}

    # check: changed classes' share of the Scratch error over all architectures and sizes
    printed = {"HMP2": (60.0, 66.2), "MSK": (53.4, 60.9)}
    for c in v.COHORTS:
        vals = []
        for r in pb:
            if r[0] != c:
                continue
            allc = v.ci(r[3])[0]
            within = np.array([v.ci(x)[0] for x in r[4:8]])
            contrib = share[c] * within
            if abs(contrib.sum() - allc) > 0.05:
                raise SystemExit(f"S13 b: classes do not add up for {r[:3]}: {contrib.sum():.3f} vs {allc}")
            vals.append(100 * (contrib[1] + contrib[2]) / allc)
        lo, hi = min(vals), max(vals)
        LOG.append(f"changed classes, share of Scratch error, {c}: {lo:.2f}-{hi:.2f} (printed {printed[c]})")
        if abs(lo - printed[c][0]) > 0.4 or abs(hi - printed[c][1]) > 0.4:
            raise SystemExit(f"{c}: recomputed range {lo:.2f}-{hi:.2f} does not match {printed[c]}")

    fig = plt.figure(figsize=(7.2, 8.6))
    gs = fig.add_gridspec(3, 1, height_ratios=(0.5, 0.85, 1.9), hspace=0.75)
    # (a) share of cells
    ax = fig.add_subplot(gs[0])
    for k, c in enumerate(v.COHORTS):
        left = 0.0
        for q, s in enumerate(share[c] * 100):
            ax.barh(1 - k, s, left=left, color=v.CLASS_GRAY[q], edgecolor="white", lw=1.5, height=0.6)
            if s >= 5:
                ax.text(left + s / 2, 1 - k, f"{s:.1f}", ha="center", va="center", fontsize=7,
                        color=v.INK if q < 2 else "white")
            left += s
        LOG.append(f"share of cells {c}: " + " ".join(f"{x * 100:.1f}" for x in share[c]))
    ax.set_yticks([1, 0], list(v.COHORTS))
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of target cells, %")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("a   Detection status of the target cells (last history visit → target visit)", fontsize=9, loc="left")
    hs = [Rectangle((0, 0), 1, 1, color=col) for col in v.CLASS_GRAY]
    ax.legend(hs, v.CLASSES, ncol=4, frameon=False, fontsize=6.6, loc="upper center", bbox_to_anchor=(0.42, -0.55),
              handlelength=1.4, columnspacing=1.0)
    # (b) share of the Scratch error, 8 training patients
    ax = fig.add_subplot(gs[1])
    groups = [(c, m) for c in v.COHORTS for m in v.MODELS]
    for g, (c, m) in enumerate(groups):
        r, = [r for r in pb if r[:3] == [c, m, "8"]]
        allc = v.ci(r[3])[0]
        within = np.array([v.ci(x)[0] for x in r[4:8]])
        pct = 100 * share[c] * within / allc
        left = 0.0
        y = len(groups) - 1 - g
        for q, s in enumerate(pct):
            ax.barh(y, s, left=left, color=v.CLASS_GRAY[q], edgecolor="white", lw=1.5, height=0.62)
            if s >= 5:
                ax.text(left + s / 2, y, f"{s:.1f}", ha="center", va="center", fontsize=7,
                        color=v.INK if q < 2 else "white")
            left += s
        LOG.append(f"share of Scratch error {c} {m} 8: " + " ".join(f"{x:.2f}" for x in pct)
                   + f" (all cells {allc}; within {' '.join(r[4:8])})")
    ax.set_yticks(range(len(groups)), [f"{c} · {m}" for c, m in groups][::-1])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of the Scratch error (CLR MSE), %")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("b   Share of the Scratch error contributed by each class, 8 training patients per fold", fontsize=9,
                 loc="left")
    # (c) contributions to the paired difference from Scratch
    sub = gs[2].subgridspec(2, 2, hspace=0.55, wspace=0.12)
    contrasts = (("With history − Scratch", "A", v.BLUE, "o"), ("Single visit − Scratch", "A", v.AQUA, "^"),
                 ("P2 − Scratch", "B", v.ORANGE, "s"))
    axes = []
    for g, (c, m) in enumerate(groups):
        ax = fig.add_subplot(sub[g // 2, g % 2], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.axhline(0, color=v.INK2, lw=0.9, zorder=1)
        for k, (con, comp, col, mk) in enumerate(contrasts):
            r, = [r for r in pd if r[0] == c and r[1] == comp and r[2] == m and r[3] == "8" and r[4] == con]
            vals = np.array([v.ci(x) for x in r[5:10]])
            xx = np.arange(5) + (k - 1) * 0.2
            ax.plot(xx, vals[:, 0], ls="none", marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5, zorder=3)
            ax.errorbar(xx, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]], fmt="none", ecolor=col,
                        elinewidth=1.0, capsize=1.8, capthick=1.0, zorder=4)
            LOG.append(f"contribution {c} {m} 8 {con}: " + " ".join(r[5:10]))
        ax.set_xticks(range(5), ["All\ncells"] + list(v.CLASS_SHORT), fontsize=6.3)
        v.tidy(ax)
        ax.set_title(("c   " if g == 0 else "") + f"{c} · {m}", fontsize=8.5, loc="left")
        if g % 2 == 0:
            ax.set_ylabel("Contribution to paired MSE\ndifference (% of total\nScratch MSE)", fontsize=7.5)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    hs = [plt.Line2D([], [], color=col, ls="none", marker=mk, ms=5, mec="white") for _, _, col, mk in contrasts]
    fig.legend(hs, [c for c, *_ in contrasts], loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.045))
    v.note(fig, "b: class share of cells × Scratch error within the class ÷ Scratch error over all cells. c: contribution "
           "of each class to the paired difference from Scratch with 8 training patients per fold; the four classes add "
           "up to All cells. Bars: 95% patient-bootstrap intervals (Table S13).", y=0.003, size=6.8)
    fig.subplots_adjust(left=0.17, right=0.98, top=0.96, bottom=0.125)
    save(fig, "fig6_detection_status")


CONTRASTS = (("A", "With history − single visit"), ("A", "With history − Scratch"), ("A", "Single visit − Scratch"),
             ("B", "P2 − P1"), ("B", "P2 − Scratch"), ("B", "P1 − Scratch"))


def fig_patient_share(v, supp):
    t = v.rows(v.section(supp, "### Supplementary Table S2."))
    if len(t) != 120:
        raise SystemExit(f"S2: {len(t)} rows")
    val = {}
    for r in t:
        comp = r[1][0]
        key = (r[0], r[2], int(r[3]), comp, r[4])
        if key in val:
            raise SystemExit(f"S2: duplicate {key}")
        val[key] = int(r[7])
    cmap = LinearSegmentedColormap.from_list("div", [v.ORANGE, "#f2f2f2", v.BLUE])
    norm = TwoSlopeNorm(vmin=0, vcenter=50, vmax=100)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0))
    for i, m in enumerate(v.MODELS):
        for j, c in enumerate(v.COHORTS):
            ax = axes[i, j]
            lv = v.LEVELS[c]
            grid = np.array([[val[(c, m, n, comp, con)] for n in lv] for comp, con in CONTRASTS], dtype=float)
            ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
            for a in range(grid.shape[0]):
                for b in range(grid.shape[1]):
                    x = grid[a, b]
                    ax.text(b, a, f"{x:.0f}", ha="center", va="center", fontsize=7.5,
                            color="white" if abs(x - 50) > 30 else v.INK)
                LOG.append(f"patient share {c} {m} {CONTRASTS[a][1]}: " + " ".join(f"{x:.0f}" for x in grid[a]))
            ax.set_xticks(range(len(lv)), [str(n) for n in lv])
            ax.set_yticks(range(len(CONTRASTS)), [f"{comp}: {con}" for comp, con in CONTRASTS] if j == 0 else [])
            ax.axhline(2.5, color="white", lw=2.5)
            ax.tick_params(length=0, labelsize=7.5)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f"{c} · {m}", fontsize=8.5, loc="left")
            if i == 1:
                ax.set_xlabel(v.XLABEL)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axes, orientation="horizontal", fraction=0.035, pad=0.11, aspect=45)
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.set_label("Patients for whom the first-named arm had lower error, %", fontsize=7.5)
    cb.ax.tick_params(labelsize=7)
    cb.outline.set_visible(False)
    v.note(fig, "Each cell: share of test patients (HMP2, n = 107; MSK, n = 210) with lower error for the first-named arm. "
           "Above 50 (blue): the first arm had lower error in more than half of the patients. The share does not show "
           "the size of the differences (Table S2).", y=0.005, size=6.8)
    fig.subplots_adjust(left=0.24, right=0.98, top=0.95, bottom=0.25, hspace=0.35, wspace=0.08)
    save(fig, "figS4_patient_share")


def main():
    if hashlib.sha256(SUPP.read_bytes()).hexdigest() != HASH[SUPP]:
        raise SystemExit("input changed: supplement_v18.md")
    v17_sha = hashlib.sha256(V17.read_bytes()).hexdigest()
    if v17_sha != HASH[V17]:
        raise SystemExit("input changed: make_figures_v17.py")
    LOG.append(f"helpers from {V17.name} sha256 {v17_sha}")
    v = load_v17()
    supp = SUPP.read_text(encoding="utf-8")
    v.style()
    fig_detection(v, supp)
    fig_patient_share(v, supp)
    out = HERE / "values_log_v19.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
