"""Figures for manuscript v17 (written next to this script as PNG and PDF; never overwritten).

Main text: fig1_design (new schematic), fig2_comparison_A and fig3_comparison_B (the former Figures 1 and 2,
redrawn from the same pairing-checked data with the axis label "Training patients per fold"), fig4_linear_references
(new). Figure 5 and Supplementary Figure S1 are the existing strata figures and are not redrawn (they carry no label
wording). Supplement: figS2_next_training_size, figS3_detection_status, figS4_screening (new).

Every number in the new data figures is parsed from supplement_v16.md (hash-checked); the v17 text changes only
wording, not numbers. The A and B figures repeat the plotting code of
unified_design_v1_20261129/figure_data_20261210/make_main_figure.py (v3 layout) with the new axis label, and read its
checked_v2 inputs after a SHA-256 check. Palette: blue #257de0, orange #f47230 and aqua #00b894 plus neutral grays;
validated with the dataviz reference validator (light mode, all pairs: CVD Delta E 12.6, normal vision 23.0; orange and
aqua below 3:1 contrast, relieved by marker shape, line style and legends). No figure uses more than these three hues.

Run: python -B make_figures_v17.py
"""
import hashlib
import json
from pathlib import Path
import re
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
WS = MS.parent / "unified_design_v1_20261129"
SUPP, MAIN = MS / "supplement_v16.md", MS / "manuscript_v16.md"
CHECKED_DIR = WS / "figure_data_20261210" / "checked_v2"
HASH = {SUPP: "cb772e685e5ffe70354caeeb782cdd68d093b6560fb6d559c801f19cfe8abd46",
        MAIN: "c32d5c082119631d499e24ee6453fbec24ebcd7e3e2cce6afe1b2faa1c9b2c5a",
        CHECKED_DIR / "a_HMP2_M2.json": "99f6941e89832f5c5f55c38877ead77cc00fc9652948ab5e27f6a886c699d36a",
        CHECKED_DIR / "a_HMP2_TPG.json": "bcbfdba86ec4966acbc6004c3a36633f0ebb5656ee3bca5d76350c5bcbfed2db",
        CHECKED_DIR / "a_MSK_M2.json": "24d4a2a4bcfec2aef4785423658bb45180529f50285287e370bcb178a973adf5",
        CHECKED_DIR / "a_MSK_TPG.json": "387113d8f845406d9b44c873dd740928383c7c27f963055cbcf90fe4b453f7f9",
        CHECKED_DIR / "b_HMP2_M2.json": "cf6f0a0b720d4935a03dd00e13cadd69eb47c64905080c86f23192dbb9b3f9fb",
        CHECKED_DIR / "b_HMP2_TPG.json": "c5527f1e6cc23f1cbb13641feb126d211bba1ee52303cd6daa87301c8d58532c",
        CHECKED_DIR / "b_MSK_M2.json": "e49fe7511be6f3ff43edcb3504222f0bd177b3fa4ee4fd6cf661abe09b76151c",
        CHECKED_DIR / "b_MSK_TPG.json": "540d6931f9c7215f0937f76ea4d85b04f4f14a251a9b0dc28484a2b52afd71c0"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#7a7a7a"
ARMS = {  # label in the tables -> (legend label, color, marker, line style)
    "Scratch": ("Scratch", GRAY, "D", "-"),
    "A: with history": ("A: with history", BLUE, "o", "-"),
    "A: single visit": ("A: single visit", AQUA, "^", "--"),
    "B: P2": ("B: P2 (forecasting)", ORANGE, "s", "-"),
    "B: P1": ("B: P1 (masked reconstruction)", AQUA, "v", "-."),
}
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}
COHORTS, MODELS = ("HMP2", "MSK"), ("HyperIMTS", "t-PatchGNN")
XLABEL = "Training patients per fold"
NUM = r"[+−-]?\d+(?:\.\d+)?"
CI = re.compile(rf"^({NUM}) \(({NUM}) to ({NUM})\)$")
LOG = []


def f(s):
    return float(s.replace("−", "-").replace("+", ""))


def ci(cell):
    m = CI.match(cell.strip())
    if not m:
        raise SystemExit(f"not an interval cell: {cell!r}")
    return tuple(f(x) for x in m.groups())


def section(text, start):
    i = text.index(start)
    j = text.find("\n### ", i + len(start))
    return text[i: j if j > 0 else len(text)]


def rows(block):
    out = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block.splitlines()
           if line.startswith("|") and not line.startswith("|---")]
    return out[1:] if out else out   # drop the header


def style():
    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "svg.fonttype": "none",
                         "pdf.fonttype": 42})


def note(fig, text, y=0.005, size=7, width=135):
    fig.text(0.01, y, textwrap.fill(text, width), fontsize=size, color=INK2, va="bottom")


def tidy(ax):
    ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=300)
    plt.close(fig)


def dodge_plot(ax, x, est, lo, hi, color, marker, ls, lw=1.4, alpha=1.0, ms=5):
    ax.plot(x, est, color=color, ls=ls, lw=lw, zorder=3, alpha=alpha)
    ax.errorbar(x, est, yerr=[est - lo, hi - est], fmt="none", ecolor=color, elinewidth=max(lw * 0.8, 0.9), capsize=0,
                zorder=2, alpha=alpha)
    ax.plot(x, est, ls="none", marker=marker, ms=ms, mfc=color, mec="white", mew=0.9, zorder=4, alpha=alpha)


# ------------------------------------------------------------------------- Figures 2 and 3 (comparisons A and B)
MAIN_STYLE = [(BLUE, "o", "-", 2.0), (ORANGE, "s", "--", 1.3), (AQUA, "^", "--", 1.3)]
MAIN_FIGS = {
    "a": {"pairs": [("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch")],
          "labels": ["With history − single visit", "With history − Scratch", "Single visit − Scratch"],
          "name": "fig2_comparison_A"},
    "b": {"pairs": [("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch")],
          "labels": ["P2 − P1", "P2 − Scratch", "P1 − Scratch"],
          "name": "fig3_comparison_B"},
}
MODEL_CODE = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}


def fig_main(which):
    spec = MAIN_FIGS[which]
    with plt.rc_context({"font.size": 9}):
        fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), sharey=True)
        offsets = (-0.09, 0.0, 0.09)
        for j, cohort in enumerate(COHORTS):
            for i, model in enumerate(("M2", "TPG")):
                ax = axes[i, j]
                view = json.loads((CHECKED_DIR / f"{which}_{cohort}_{model}.json").read_text(encoding="utf-8"))
                levels = sorted(view["levels"], key=int)
                data = []
                for a, b in spec["pairs"]:
                    r = []
                    for lv in levels:
                        c = {(x["first"], x["second"]): x for x in view["levels"][lv]["contrasts"]}[a, b]
                        r.append((c["mean_difference"], *c["ci95"]))
                    data.append(np.array(r))
                x = np.log2([int(v) for v in levels])
                ax.axhline(0, color=INK2, lw=0.9, zorder=1)
                for (color, marker, ls, lw), v, dx in zip(MAIN_STYLE, data, offsets):
                    ax.plot(x + dx, v[:, 0], color=color, ls=ls, lw=lw, zorder=3)
                    ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=color,
                                elinewidth=lw * 0.8, capsize=0, zorder=2)
                    ax.plot(x + dx, v[:, 0], ls="none", marker=marker, ms=5.5, mfc=color, mec="white", mew=1.0, zorder=4)
                LOG.append(f"main {which} {cohort} {model}: first contrast " + ", ".join(f"{v:+.3f}" for v in data[0][:, 0]))
                ax.set_xticks(x, levels)
                tidy(ax)
                n = {view["levels"][lv]["n_test_patients"] for lv in view["levels"]}
                ax.set_title(f"{cohort} · {MODEL_CODE[model]}  (test n = {'/'.join(map(str, sorted(n)))})",
                             fontsize=9.5, loc="left", color=INK)
                if i == 1:
                    ax.set_xlabel(XLABEL)
                if j == 0:
                    ax.set_ylabel("Paired difference in CLR MSE")
        handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=m, ms=5.5, mfc=c, mec="white")
                   for c, m, ls, lw in MAIN_STYLE]
        fig.legend(handles, spec["labels"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995))
        fig.text(0.01, 0.005, "Below zero: the first arm has the lower error. Bars: 95% patient-bootstrap intervals. "
                 "Exploratory comparison.", fontsize=7.5, color=INK2)
        fig.tight_layout(rect=(0, 0.025, 1, 0.95))
        save(fig, spec["name"])


# --------------------------------------------------------------------------- Figure 4: linear references (S4)
def fig_linear(supp):
    t = rows(section(supp, "### Supplementary Table S4."))
    if len(t) != 160:
        raise SystemExit(f"S4: {len(t)} rows")
    ref = {"HMP2": "Linear mixed-effects model", "MSK": "Pooled ridge regression"}
    order = ("A: with history", "B: P1", "Scratch", "B: P2")          # emphasized series drawn last
    emph = {"Scratch": (1.6, 1.0, 5.2), "B: P2": (2.0, 1.0, 5.6), "A: with history": (1.0, 0.45, 4.2),
            "B: P1": (1.0, 0.45, 4.2)}
    offs = {"Scratch": -0.13, "A: with history": -0.045, "B: P1": 0.045, "B: P2": 0.13}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
    for j, c in enumerate(COHORTS):
        for i, m in enumerate(MODELS):
            ax = axes[i, j]
            ax.axhline(0, color=INK2, lw=0.9, zorder=1)
            x = np.log2(LEVELS[c])
            for arm in order:
                pts = []
                for lv in LEVELS[c]:
                    r, = [r for r in t if r[:5] == [c, m, arm, ref[c], str(lv)]]
                    pts.append(ci(r[7]))
                p = np.array(pts)
                lab, col, mk, ls = ARMS[arm]
                lw, al, ms = emph[arm]
                dodge_plot(ax, x + offs[arm], p[:, 0], p[:, 1], p[:, 2], col, mk, ls, lw=lw, alpha=al, ms=ms)
                LOG.append(f"linear {c} {m} {arm}: " + ", ".join(f"{v[0]:+.1f}" for v in pts))
            ax.set_xticks(x, [str(v) for v in LEVELS[c]])
            tidy(ax)
            short = "mixed-effects model" if c == "HMP2" else "pooled ridge regression"
            ax.set_title(f"{c} · {m} vs. {short}", fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel(XLABEL)
            if j == 0:
                ax.set_ylabel("Difference, % of the reference error")
    legend_order = ("B: P2", "Scratch", "A: with history", "B: P1")
    hs = [plt.Line2D([], [], color=ARMS[a][1], ls=ARMS[a][3], lw=emph[a][0], marker=ARMS[a][2], ms=5, mfc=ARMS[a][1],
                     mec="white", alpha=emph[a][1]) for a in legend_order]
    fig.legend(hs, [ARMS[a][0] for a in legend_order], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.995), fontsize=8)
    note(fig, "Below zero: the neural model has the lower error. Bars: 95% patient-bootstrap intervals. Each cohort "
         "against its stronger linear reference. Exploratory comparison.")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    save(fig, "fig4_linear_references")


# ------------------------------------------------------------------- Figure S2: next larger training size (S3)
def fig_next_size(supp):
    t = rows(section(supp, "### Supplementary Table S3."))
    if len(t) != 180:
        raise SystemExit(f"S3: {len(t)} rows")
    order = ("B: P2", "B: P1", "A: with history")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
    offs = (-0.1, 0.0, 0.1)
    for j, c in enumerate(COHORTS):
        lv = LEVELS[c]
        x = np.arange(len(lv) - 1, dtype=float)
        for i, m in enumerate(MODELS):
            ax = axes[i, j]
            ax.axhline(0, color=INK2, lw=0.9, zorder=1)
            for arm, dx in zip(order, offs):
                pts = []
                for a, b in zip(lv[:-1], lv[1:]):
                    r, = [r for r in t if r[:5] == [c, m, arm, str(a), str(b)]]
                    pts.append(ci(r[6]))
                p = np.array(pts)
                lab, col, mk, ls = ARMS[arm]
                dodge_plot(ax, x + dx, p[:, 0], p[:, 1], p[:, 2], col, mk, ls)
                LOG.append(f"next size {c} {m} {arm}: " + ", ".join(f"{v[0]:+.1f}" for v in pts))
            ax.set_xticks(x, [f"{a} vs. {b}" for a, b in zip(lv[:-1], lv[1:])])
            tidy(ax)
            ax.set_title(f"{c} · {m}", fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel("Training patients per fold: pretrained arm vs. Scratch")
            if j == 0:
                ax.set_ylabel("Difference, % of Scratch error\nat the larger training size")
    hs = [plt.Line2D([], [], color=ARMS[a][1], ls=ARMS[a][3], marker=ARMS[a][2], ms=5, mfc=ARMS[a][1], mec="white")
          for a in order]
    fig.legend(hs, [ARMS[a][0] for a in order], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995),
               fontsize=8)
    note(fig, "Pretrained arm at one training size minus Scratch at the next larger training size, same test patients. "
         "Below zero: the pretrained arm has the lower error. Bars: 95% patient-bootstrap intervals.")
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    save(fig, "figS2_next_training_size")


# --------------------------------------------------------------------------------- Figure S3: detection (S13)
CLASSES = ("Not detected → not detected", "Not detected → detected", "Detected → not detected", "Detected → detected")
CLASS_SHORT = ("Not det. →\nnot det.", "Not det. →\ndetected", "Detected →\nnot det.", "Detected →\ndetected")
CLASS_GRAY = ("#e4e4e4", "#a6a6a6", "#717171", "#3b3b3b")


def fig_detection(supp):
    sec = section(supp, "### Supplementary Table S13.")
    parts = re.split(r"\nPart [a-d]\. ", sec)
    if len(parts) != 5:
        raise SystemExit("S13: parts")
    pa, pb, pc, pd = (rows(p) for p in parts[1:])
    fig = plt.figure(figsize=(7.2, 8.2))
    gs = fig.add_gridspec(3, 2, height_ratios=(0.55, 1.0, 1.9), hspace=0.62, wspace=0.25)
    ax = fig.add_subplot(gs[0, :])
    for k, r in enumerate(pa):
        left = 0.0
        for q, cell in enumerate(r[1:]):
            v = ci(cell)[0]
            ax.barh(1 - k, v, left=left, color=CLASS_GRAY[q], edgecolor="white", lw=1.5, height=0.6)
            if v >= 5:
                ax.text(left + v / 2, 1 - k, f"{v:.1f}", ha="center", va="center", fontsize=7,
                        color=INK if q < 2 else "white")
            left += v
        LOG.append(f"detection share {r[0]}: " + " ".join(r[1:]))
    ax.set_yticks([1, 0], [r[0] for r in pa])
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of target cells, %")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("a   Detection status of the target cells (last history visit → target visit)", fontsize=9, loc="left")
    hs = [Rectangle((0, 0), 1, 1, color=c) for c in CLASS_GRAY]
    ax.legend(hs, CLASSES, ncol=4, frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, -0.5))
    ax = fig.add_subplot(gs[1, :])
    groups = [(c, m) for c in COHORTS for m in MODELS]
    gstyle = {("HMP2", "HyperIMTS"): ("o", "#191919"), ("HMP2", "t-PatchGNN"): ("o", "#9a9a9a"),
              ("MSK", "HyperIMTS"): ("s", "#191919"), ("MSK", "t-PatchGNN"): ("s", "#9a9a9a")}
    for g, (c, m) in enumerate(groups):
        r, = [r for r in pb if r[:3] == [c, m, "8"]]
        vals = np.array([ci(x) for x in r[4:8]])
        xx = np.arange(4) + (g - 1.5) * 0.12
        mk, col = gstyle[c, m]
        ax.errorbar(xx, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]], fmt=mk, color=col, ms=4,
                    mec="white", mew=0.6, elinewidth=1.0, capsize=1.8, label=f"{c} · {m}", zorder=3)
        LOG.append(f"detection scratch error {c} {m} 8: " + " ".join(r[3:8]))
    ax.set_xticks(range(4), [s.replace("\n", " ") for s in CLASS_SHORT], fontsize=7.5)
    ax.set_ylabel("Scratch error within class\n(CLR MSE)")
    tidy(ax)
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    ax.set_title("b   Scratch error within each class, 8 training patients per fold", fontsize=9, loc="left")
    sub = gs[2, :].subgridspec(2, 2, hspace=0.55, wspace=0.12)
    contrasts = (("With history − Scratch", "A", BLUE, "o"), ("Single visit − Scratch", "A", AQUA, "^"),
                 ("P2 − Scratch", "B", ORANGE, "s"))
    axes = []
    for g, (c, m) in enumerate(groups):
        ax = fig.add_subplot(sub[g // 2, g % 2], sharey=axes[0] if axes else None)
        axes.append(ax)
        ax.axhline(0, color=INK2, lw=0.9, zorder=1)
        for k, (con, comp, col, mk) in enumerate(contrasts):
            r, = [r for r in pd if r[0] == c and r[1] == comp and r[2] == m and r[3] == "8" and r[4] == con]
            vals = np.array([ci(x) for x in r[5:10]])
            xx = np.arange(5) + (k - 1) * 0.2
            ax.plot(xx, vals[:, 0], ls="none", marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5, zorder=3)
            ax.errorbar(xx, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]], fmt="none", ecolor=col,
                        elinewidth=1.0, capsize=1.8, capthick=1.0, zorder=4)
            LOG.append(f"detection contribution {c} {m} 8 {con}: " + " ".join(r[5:10]))
        ax.set_xticks(range(5), ["All\ncells"] + list(CLASS_SHORT), fontsize=6.3)
        tidy(ax)
        ax.set_title(("c   " if g == 0 else "") + f"{c} · {m}", fontsize=8.5, loc="left")
        if g % 2 == 0:
            ax.set_ylabel("Contribution to paired MSE\ndifference (% of total\nScratch MSE)", fontsize=7.5)
        else:
            plt.setp(ax.get_yticklabels(), visible=False)
    hs = [plt.Line2D([], [], color=col, ls="none", marker=mk, ms=5, mec="white") for _, _, col, mk in contrasts]
    fig.legend(hs, [c for c, *_ in contrasts], loc="lower center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.03))
    note(fig, "c: contribution of each class to the paired difference from Scratch with 8 training patients per fold; "
         "the four classes add up to All cells. Bars: 95% patient-bootstrap intervals (Table S13).", y=0.003, size=6.8)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.95, bottom=0.115)
    save(fig, "figS3_detection_status")


# ------------------------------------------------------------------------------------ Figure S4: screen (S1)
def fig_screening(supp):
    t = rows(section(supp, "### Supplementary Table S1."))
    if len(t) != 11:
        raise SystemExit(f"S1: {len(t)} rows")
    pat = re.compile(r"^(\d\.\d+) \((\d\.\d+)–(\d\.\d+)\)$")
    rec = []
    for r in t:
        m = pat.match(r[1])
        if not m:
            raise SystemExit(f"S1 cell {r[1]!r}")
        rec.append((r[0], *map(float, m.groups()), r[3]))
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for k, (name, est, lo, hi, status) in enumerate(rec):
        y = len(rec) - 1 - k
        main = status == "Main analyses"
        col = BLUE if main else GRAY
        ax.plot([lo, hi], [y, y], color=col, lw=1.6 if main else 1.1, zorder=2)
        ax.plot(est, y, marker="o", ms=5, color=col, mec=col, zorder=3)
        ax.text(1.02, y, f"{est:.3f} ({lo:.3f}–{hi:.3f})", transform=ax.get_yaxis_transform(), fontsize=7,
                va="center", color=INK)
        LOG.append(f"screening {name}: {est:.3f} ({lo:.3f}-{hi:.3f}) {status}")
    ax.axvline(1, color=INK2, lw=0.9, zorder=1)
    ax.set_yticks(range(len(rec)), [r[0] for r in rec][::-1])
    for lab in ax.get_yticklabels():
        if lab.get_text() in ("HyperIMTS (port)", "t-PatchGNN (port)"):
            lab.set_fontweight("bold")
            lab.set_color(INK)
    ax.set_xscale("log")
    ticks = [0.9, 1.0, 1.1, 1.25, 1.5, 1.75]
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Ratio of forecast error to History Mean (log scale)")
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(1.02, len(rec) - 0.35, "Ratio (95% CI)", transform=ax.get_yaxis_transform(), fontsize=7, color=INK2)
    fig.text(0.01, 0.01, "Bold, blue: carried forward to the main analyses. Below 1: lower error than History Mean. "
             "Bars: 95% intervals (Table S1).", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 0.8, 1))
    save(fig, "figS4_screening")


# ------------------------------------------------------------------------------------ Figure 1: study design
def need(main, *snippets):
    for s in snippets:
        if s not in main:
            raise SystemExit(f"Figure 1: {s!r} not found in the manuscript")


def box(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.008,rounding_size=0.015", fc=fc, ec=INK2, lw=0.8))
    ax.text(x + 0.012, y + h - 0.012, title, fontsize=7.8, fontweight="bold", va="top")
    ax.text(x + 0.012, y + h - 0.04, body, fontsize=6.6, va="top", linespacing=1.35)


def visit(ax, x, y, kind, masked=(), h=0.075, w=0.022, nf=6):
    """One visit as a column of nf feature cells. kind: obs, target-masked, target-full, unused."""
    ch = h / nf
    for q in range(nf):
        yy = y + q * ch
        if kind == "unused":
            ax.add_patch(Rectangle((x, yy), w, ch, fc="white", ec="#bdbdbd", lw=0.6, ls=(0, (2, 1.5))))
        elif kind == "target-full" or (kind == "target-masked" and q in masked):
            ax.add_patch(Rectangle((x, yy), w, ch, fc=ORANGE, ec="white", lw=0.6))
            ax.text(x + w / 2, yy + ch / 2, "?", fontsize=5.5, ha="center", va="center", color="white", fontweight="bold")
        else:
            ax.add_patch(Rectangle((x, yy), w, ch, fc="#9dc8f7", ec="white", lw=0.6))


def fig_design(main):
    need(main, "1709 (1536 / 173)", "932 (792 / 140)", "25 public studies in curatedMetagenomicData",
         "| Labeled training patients per fold | 8, 16, 32, 48, 64 | 8, 16, 32, 64, 128 |",
         "| Validation patients per fold | 16 | 33 |", "| History window, days | 0 to 56 | −30 to 28 |",
         "| Target window, days | 57 onwards | 29 to 84 |", "| History visits per patient | 4 (3–4); 2–7 | 7 (4–14); 2–26 |",
         "| Target visits per patient | 9 (8–14); 1–20 | 2 (1–3); 1–26 |",
         "| Days from last history visit to targets¹ | 133.0 (119.0–147.0) | 28.0 (14.0–40.0) |",
         "| Time origin (day 0) | Study week 0³ | First transplant |",
         "three repetitions of five-fold cross-validation", "three *training seeds*",
         "a random 15% of the features of one target visit", "(60 weeks for HMP2, 120 days for MSK)",
         "copying a pretrained encoder into a model with a randomly initialized forecasting head",
         "All parameters of the encoder and of the forecasting head were then trained")
    fig = plt.figure(figsize=(7.2, 8.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # ---- a: workflow; Scratch bypasses pretraining
    ax.text(0.02, 0.988, "a", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.988, "Study workflow", fontsize=9, va="top")
    y, h, w = 0.80, 0.16, 0.218
    xs = (0.02, 0.265, 0.51, 0.755)
    box(ax, xs[0], y, w, h, "Pretraining data",
        "HMP2: 1,709 people from 25\nother studies in curated-\nMetagenomicData\n\n"
        "MSK: 932 other participants\nof the same cohort", "#eef5fd")
    box(ax, xs[1], y, w, h, "Pretrain encoder",
        "A: masked reconstruction,\nwith history vs. single visit\n\n"
        "B, same history: P2\nforecasting vs. P1 masked\nreconstruction", "#eef5fd")
    box(ax, xs[2], y, w, h, "Fine-tune",
        "Encoder + new forecasting\nhead, all parameters trained\n\n"
        "Training patients per fold:\nHMP2 8–64, MSK 8–128\n\n5 folds × 3 repetitions\n× 3 training seeds", "#fdf1ea")
    box(ax, xs[3], y, w, h, "Evaluate",
        "Test patients: HMP2 107,\nMSK 210; CLR MSE paired\nby patient\n\n"
        "References: History Mean,\nLast Observation, linear\nmodels", "#f3f3f3")
    for x0 in xs[:3]:
        ax.annotate("", xy=(x0 + w + 0.025, y + h / 2), xytext=(x0 + w + 0.002, y + h / 2),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
    yb = y - 0.03   # Scratch: random initialization, straight to fine-tuning
    ax.text(xs[1] + w / 2, yb, "Scratch: no pretraining", fontsize=6.8, ha="center", va="center",
            color=INK, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=INK2, lw=0.7, ls=(0, (3, 2))))
    ax.annotate("", xy=(xs[2] + 0.03, y - 0.002), xytext=(xs[1] + w / 2 + 0.08, yb),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, ls=(0, (3, 2)),
                                connectionstyle="angle,angleA=0,angleB=90,rad=4"))
    # ---- b: inputs and targets during pretraining
    ax.text(0.02, 0.72, "b", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.72, "Inputs and targets of one pretraining example (one person; columns are visits, cells are "
            "features)", fontsize=9, va="top")
    rows_b = [
        ("A: with history", "all earlier visits + the target visit\nwith 15% of its features hidden",
         ["obs", "obs", "obs", "target-masked", "unused"]),
        ("A: single visit", "the target visit alone, 15% of its\nfeatures hidden, at its original time",
         ["unused", "unused", "unused", "target-masked", "unused"]),
        ("B: P1 (masked reconstruction)", "visits up to a cut-off + the target\nvisit with 15% of its features hidden",
         ["obs", "obs", "unused", "target-masked", "unused"]),
        ("B: P2 (forecasting)", "visits up to a cut-off; all features\nof the target visit are predicted",
         ["obs", "obs", "unused", "target-full", "unused"]),
    ]
    vx = (0.33, 0.39, 0.45, 0.53, 0.60)
    for k, (name, desc, kinds) in enumerate(rows_b):
        yy = 0.59 - k * 0.1
        ax.text(0.03, yy + 0.05, name, fontsize=7.8, fontweight="bold", va="center")
        ax.text(0.03, yy + 0.018, desc, fontsize=6.6, va="center", color=INK2, linespacing=1.3)
        ax.plot([0.31, 0.64], [yy - 0.006, yy - 0.006], color=INK2, lw=0.7)
        for x0, kind in zip(vx, kinds):
            visit(ax, x0, yy, kind, masked=(1, 4))
        if name.startswith("B"):
            ax.annotate("", xy=(vx[1] + 0.03, yy + 0.08), xytext=(vx[1] + 0.03, yy - 0.006),
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7, ls=(0, (2, 1.5))))
            ax.text(vx[1] + 0.03, yy - 0.02, "cut-off", fontsize=5.8, color=INK2, ha="center")
        ax.text(vx[3] + 0.011, yy - 0.02, "target", fontsize=5.8, color=INK2, ha="center")
    ax.text(0.645, 0.59 - 3 * 0.1 - 0.02, "time →", fontsize=6.3, color=INK2)
    lx, ly = 0.70, 0.62
    for q, (fc, ec, ls, lab) in enumerate((("#9dc8f7", "white", "-", "Observed input"),
                                           (ORANGE, "white", "-", "Hidden; predicted and supervised"),
                                           ("white", "#bdbdbd", (0, (2, 1.5)), "Visit not used as input"))):
        ax.add_patch(Rectangle((lx, ly - q * 0.035), 0.022, 0.018, fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(lx + 0.032, ly - q * 0.035 + 0.009, lab, fontsize=6.8, va="center")
    ax.text(0.70, 0.505, "Schematic: 2 of 6 cells are hidden\nhere; 15% of the features were\nhidden in the study.",
            fontsize=6.4, va="top", color=INK2, linespacing=1.35)
    ax.text(0.70, 0.415, "Downstream (all arms and Scratch):\nevery visit of the history window\n+ the query times of the "
            "target\nvisits → compositions of all\ntarget visits", fontsize=6.8, va="top", linespacing=1.35)
    # ---- c: downstream time windows
    ax.text(0.02, 0.215, "c", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.215, "Downstream time windows (days)", fontsize=9, va="top")
    for k, (c, lo, hi, cut, end, origin, hv, tv, gap, ticks, endlab) in enumerate((
            ("HMP2", 0, 420, 56, 420, "day 0: study week 0", "4 (3–4)", "9 (8–14)", "133", (0, 56, 140, 280, 420),
             "420: end of the\nmodel time window"),
            ("MSK", -30, 84, 28, 84, "day 0: first transplant", "7 (4–14)", "2 (1–3)", "28", (-30, 0, 28, 56, 84),
             None))):
        yy = 0.13 - k * 0.09
        x0, x1 = 0.12, 0.66
        sx = lambda d: x0 + (d - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        ax.text(0.03, yy + 0.012, c, fontsize=8.5, fontweight="bold", va="center")
        ax.text(x0, yy + 0.032, origin, fontsize=6.2, va="bottom", color=INK2)
        ax.add_patch(Rectangle((sx(lo), yy), sx(cut) - sx(lo), 0.024, fc="#9dc8f7", ec="none"))
        ax.add_patch(Rectangle((sx(cut), yy), sx(end) - sx(cut), 0.024, fc="#fbd3bd", ec="none"))
        ax.text((sx(lo) + sx(cut)) / 2, yy + 0.012, "history", fontsize=6.3, ha="center", va="center")
        ax.text((sx(cut) + sx(end)) / 2, yy + 0.012, "targets", fontsize=6.3, ha="center", va="center")
        ax.plot([x0, x1], [yy, yy], color=INK2, lw=0.7)
        for d in ticks:
            ax.plot([sx(d), sx(d)], [yy - 0.006, yy], color=INK2, lw=0.7)
            ax.text(sx(d), yy - 0.011, f"{d}".replace("-", "−"), fontsize=6.2, ha="center", va="top", color=INK2)
        if endlab:
            ax.text(sx(hi), yy - 0.03, endlab.split(": ", 1)[1], fontsize=5.6, ha="center", va="top", color=INK2,
                    linespacing=1.2)
        ax.text(0.69, yy + 0.012, f"History visits {hv}; target visits {tv};\nlast history visit to targets {gap} days",
                fontsize=6.4, va="center", color=INK, linespacing=1.3)
    fig.text(0.02, 0.006, "Visit numbers and days: median (interquartile range) across patients (Table 1).",
             fontsize=6.5, color=INK2)
    save(fig, "fig1_design")


def main():
    for p, h in HASH.items():
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    supp, main_text = SUPP.read_text(encoding="utf-8"), MAIN.read_text(encoding="utf-8")
    style()
    fig_design(main_text)
    fig_main("a")
    fig_main("b")
    fig_linear(supp)
    fig_next_size(supp)
    fig_detection(supp)
    fig_screening(supp)
    out = HERE / "values_log_v17.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
