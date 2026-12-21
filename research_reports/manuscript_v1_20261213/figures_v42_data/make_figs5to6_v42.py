"""Figures 5 and 6 for manuscript v42, redrawn at the printed width (PNG and PDF next to this script; never
overwritten).

Researcher request of 2026-12-19: enlarge the type of Figures 1-6 without changing their content. Both figures were
drawn 7.2 in wide and printed at the 5.15 in text width (scale 0.715). These are drawn at 5.15 in with type of at least
7 pt. Only the figure size, type and marker sizes, legend columns and line breaks change; data, marks, colors, line
styles, offsets and words are those of the sources, except that the four panels of Figure 6c are stacked in one
column with a shared class axis, labeled once at the bottom, and one axis title (at 7 pt, the class labels do not fit
under five ticks in half the width):

- Figure 5: unified_design_v1_20261129/strata_figure_20261211/make_strata_diff_figure.py (figure_strata_MSK_8_diff_v3),
  same hash-checked inputs strata7.json and strata7_v3.json; the panel letters and the stratum descriptions are
  produced by the same code. The values drawn are logged; the old script logged none, so they are compared with the
  same quantities read again from the JSON files by the old script's own loader (loaded via importlib, main() not run).
- Figure 6: fig_detection of figures_v19/make_figures_v19.py, with the helpers of figures_v17/make_figures_v17.py.
  supplement_v18.md, its input, is no longer in the folder; Table S13 is read from supplement_v42.md (hash-checked),
  and every logged value is compared with figures_v19/values_log_v19.txt, so the numbers drawn are those of v19. The
  check that the classes add up and the printed ranges of the changed classes are repeated.

After drawing, the checks of make_figs2to4_v42.py are applied: smallest type, every text inside the figure, no two
texts overlapping.

Run: python -B make_figs5to6_v42.py
"""
import hashlib
import importlib.util
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
WS = MS.parent / "unified_design_v1_20261129"
FIG24 = HERE / "make_figs2to4_v42.py"
STRATA = WS / "strata_figure_20261211" / "make_strata_diff_figure.py"
V19 = MS / "figures_v19" / "make_figures_v19.py"
V19_LOG = MS / "figures_v19" / "values_log_v19.txt"
SUPP = MS / "supplement_v42.md"
HASH = {STRATA: "566452436053d543b6cf48f9dcea28cf028538b811d4a4d7f8756e85ae4d5412", V19: "4b4f70faa81e5a546b4f2e882deae404ad6b28ff12988e72a9397d4071a92943", SUPP: "a40caa15b72864357bebb8aececd7a297b6911b531098f9318b80453f67e140c"}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load(FIG24, "figs2to4_v42")      # W, wrap, check, save, rc and the v17 helpers (C.H)
v = C.H
LOG = []


# --------------------------------------------------------------------------- Figure 5: strata, MSK, 8 patients
def fig5(S, height=5.6):
    S.SRC["v1"], S.SRC["v3"] = S.load(*S.V1), S.load(*S.V3)
    with C.rc():
        fig = plt.figure(figsize=(C.W, height), layout="constrained")
        rows = fig.subfigures(2, 1)
        letters = iter("abcd")
        for (row_title, series), sub in zip(S.ROWS, rows):
            axes = sub.subplots(1, 2, sharey=True)
            sub.suptitle(row_title, x=0.01, ha="left", fontsize=8.0, fontweight="bold")
            for ax, (model, title) in zip(axes, S.MODELS):
                ax.axhline(0, color=S.INK2, lw=0.9, zorder=1)
                bounds = None
                for (src, key, _, color, marker, ls, lw), dx in zip(series, S.OFFSETS):
                    vals, strata = S.values(src, model, key)
                    desc = [(g["min"], g["max"], g["patients"]) for g in strata]
                    if bounds is None:
                        bounds = desc
                    elif desc != bounds:
                        raise ValueError("strata differ between sources")
                    x = np.arange(len(vals)) + dx
                    ax.plot(x, vals[:, 0], color=color, ls=ls, lw=lw, zorder=3)
                    ax.vlines(x, vals[:, 1], vals[:, 2], colors=color, linestyles="solid", lw=max(lw * 0.8, 1.2),
                              zorder=2)
                    ax.plot(x, vals[:, 0], ls="none", marker=marker, ms=4.5, mfc=color, mec="white", mew=0.8, zorder=4)
                    LOG.append(f"fig5 {model} {key}: " + "; ".join(f"{a:+.4f} ({b:+.4f}, {c:+.4f})" for a, b, c in vals))
                ticks = [f"{['Low', 'Middle', 'High'][i]}\n{lo:.3f}–{hi:.3f}\n(n = {n})"
                         for i, (lo, hi, n) in enumerate(bounds)]
                ax.set_xticks(np.arange(len(bounds)), ticks)
                ax.set_xlim(-0.4, len(bounds) - 0.6)
                ax.grid(axis="y", color=S.GRID, lw=0.6, zorder=0)
                ax.set_axisbelow(True)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.set_title(f"{next(letters)}   {title}", fontsize=7.5, loc="left", color=S.INK)
            axes[0].set_ylabel("Paired difference in CLR MSE")
            handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=m, ms=4.5, mfc=c, mec="white")
                       for _, _, _, c, m, ls, lw in series]
            axes[0].legend(handles, [s[2] for s in series], loc="lower left", frameon=False, fontsize=7.0)
        fig.supxlabel(C.wrap(fig, "Compositional change from the last history visit to the target visits "
                             "(Bray–Curtis tertile)", C.W - 0.2, 7.5), fontsize=7.5)
        C.save(fig, "fig5_strata_MSK_8")


def fig5_reference(S):
    """The same quantities, read again by the old script's loader, for the comparison."""
    S.SRC["v1"], S.SRC["v3"] = S.load(*S.V1), S.load(*S.V3)
    out = []
    for _, series in S.ROWS:
        for model, _ in S.MODELS:
            for src, key, *_ in series:
                vals, _ = S.values(src, model, key)
                out.append(f"fig5 {model} {key}: " + "; ".join(f"{a:+.4f} ({b:+.4f}, {c:+.4f})" for a, b, c in vals))
    return out


# --------------------------------------------------------------------------- Figure 6: detection status (S13)
def fig6(supp, height=7.55):
    sec = v.section(supp, "### Supplementary Table S13.")
    parts = re.split(r"\nPart [a-d]\. ", sec)
    if len(parts) != 5:
        raise SystemExit("S13: parts")
    pa, pb, pc, pd = (v.rows(p) for p in parts[1:])
    share = {r[0]: np.array([v.ci(x)[0] for x in r[1:5]]) / 100 for r in pa}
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

    with C.rc():
        fig = plt.figure(figsize=(C.W, height))
        left_in, right_in = 1.14, 0.22
        aw = C.W - left_in - right_in

        def axes_at(top, h, sharex=None, sharey=None):
            return fig.add_axes((left_in / C.W, 1 - (top + h) / height, aw / C.W, h / height), sharex=sharex,
                                sharey=sharey)

        title_w = aw - 0.1
        # (a) share of cells
        title_a = C.wrap(fig, "a   Detection status of the target cells (last history visit → target visit)", title_w, 7.5)
        top = 0.08 + 0.16 * (title_a.count("\n") + 1)
        ax = axes_at(top, 0.55)
        for k, c in enumerate(v.COHORTS):
            left = 0.0
            for q, s_ in enumerate(share[c] * 100):
                ax.barh(1 - k, s_, left=left, color=v.CLASS_GRAY[q], edgecolor="white", lw=1.2, height=0.6)
                if s_ >= 5:
                    ax.text(left + s_ / 2, 1 - k, f"{s_:.1f}", ha="center", va="center", fontsize=7,
                            color=v.INK if q < 2 else "white")
                left += s_
            LOG.append(f"share of cells {c}: " + " ".join(f"{x * 100:.1f}" for x in share[c]))
        ax.set_yticks([1, 0], list(v.COHORTS))
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of target cells, %")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(title_a, fontsize=7.5, loc="left")
        hs = [Rectangle((0, 0), 1, 1, color=col) for col in v.CLASS_GRAY]
        ax.legend(hs, v.CLASSES, ncol=2, frameon=False, fontsize=7.0, loc="upper center", bbox_to_anchor=(0.42, -0.62),
                  handlelength=1.4, columnspacing=1.2)
        # (b) share of the Scratch error, 8 training patients
        title_b = C.wrap(fig, "b   Share of the Scratch error contributed by each class, 8 training patients per "
                         "fold", title_w, 7.5)
        top += 0.55 + 0.42 + 0.40 + 0.08 + 0.16 * (title_b.count("\n") + 1)
        ax = axes_at(top, 0.95)
        groups = [(c, m) for c in v.COHORTS for m in v.MODELS]
        for g, (c, m) in enumerate(groups):
            r, = [r for r in pb if r[:3] == [c, m, "8"]]
            allc = v.ci(r[3])[0]
            within = np.array([v.ci(x)[0] for x in r[4:8]])
            pct = 100 * share[c] * within / allc
            left = 0.0
            y = len(groups) - 1 - g
            for q, s_ in enumerate(pct):
                ax.barh(y, s_, left=left, color=v.CLASS_GRAY[q], edgecolor="white", lw=1.2, height=0.62)
                if s_ >= 5:
                    ax.text(left + s_ / 2, y, f"{s_:.1f}", ha="center", va="center", fontsize=7,
                            color=v.INK if q < 2 else "white")
                left += s_
            LOG.append(f"share of Scratch error {c} {m} 8: " + " ".join(f"{x:.2f}" for x in pct)
                       + f" (all cells {allc}; within {' '.join(r[4:8])})")
        ax.set_yticks(range(len(groups)), [f"{c} · {m}" for c, m in groups][::-1])
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of the Scratch error (CLR MSE), %")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_title(title_b, fontsize=7.5, loc="left")
        # (c) contributions to the paired difference from Scratch: four panels stacked, sharing the class axis
        top += 0.95 + 0.42 + 0.20
        contrasts = (("With history − Scratch", "A", v.BLUE, "o"), ("Single visit − Scratch", "A", v.AQUA, "^"),
                     ("P2 − Scratch", "B", v.ORANGE, "s"))
        axes = []
        ph, pg = 0.50, 0.24
        for g, (c, m) in enumerate(groups):
            top_g = top + 0.16 + g * (ph + pg)
            ax = axes_at(top_g, ph, sharex=axes[0] if axes else None, sharey=axes[0] if axes else None)
            axes.append(ax)
            ax.axhline(0, color=v.INK2, lw=0.9, zorder=1)
            for k, (con, comp, col, mk) in enumerate(contrasts):
                r, = [r for r in pd if r[0] == c and r[1] == comp and r[2] == m and r[3] == "8" and r[4] == con]
                vals = np.array([v.ci(x) for x in r[5:10]])
                xx = np.arange(5) + (k - 1) * 0.2
                ax.plot(xx, vals[:, 0], ls="none", marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5, zorder=3)
                ax.errorbar(xx, vals[:, 0], yerr=[vals[:, 0] - vals[:, 1], vals[:, 2] - vals[:, 0]], fmt="none",
                            ecolor=col, elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=4)
                LOG.append(f"contribution {c} {m} 8 {con}: " + " ".join(r[5:10]))
            v.tidy(ax)
            ax.set_title(("c   " if g == 0 else "") + f"{c} · {m}", fontsize=7.5, loc="left")
            if g < 3:
                plt.setp(ax.get_xticklabels(), visible=False)
        axes[-1].set_xticks(range(5), ["All\ncells"] + list(v.CLASS_SHORT), fontsize=7.0)
        c_mid = top + 0.16 + (4 * ph + 3 * pg) / 2
        fig.text(0.10 / C.W, 1 - c_mid / height, "Contribution to paired MSE\ndifference (% of total\nScratch MSE)",
                 fontsize=7.0, rotation=90, ha="left", va="center", ma="center")
        top_leg = top + 0.16 + 4 * ph + 3 * pg + 0.36
        hs = [plt.Line2D([], [], color=col, ls="none", marker=mk, ms=4.5, mec="white") for _, _, col, mk in contrasts]
        fig.legend(hs, [c for c, *_ in contrasts], loc="upper center", ncol=3, frameon=False, fontsize=7.0,
                   bbox_to_anchor=(0.5, 1 - top_leg / height))
        note = C.wrap(fig, "b: class share of cells × Scratch error within the class ÷ Scratch error over all cells. "
                      "c: contribution of each class to the paired difference from Scratch with 8 training patients "
                      "per fold; the four classes add up to All cells. Bars: 95% patient-bootstrap intervals "
                      "(Table S13).", C.W - 0.1, 7.0)
        fig.text(0.01, 0.003, note, fontsize=7.0, color=v.INK2, va="bottom")
        C.save(fig, "fig6_detection_status")


def main():
    for p, h in HASH.items():
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    v.style()
    S = load(STRATA, "strata_v3")
    fig5(S)
    ref5 = fig5_reference(S)
    got5 = [line for line in LOG if line.startswith("fig5 ")]
    if got5 != ref5:
        raise SystemExit("Figure 5 values differ from the old loader")
    fig6(SUPP.read_text(encoding="utf-8"))
    old = set(V19_LOG.read_text(encoding="utf-8").splitlines())
    got6 = [line for line in LOG if not line.startswith("fig5 ")]
    missing = [line for line in got6 if line not in old]
    if missing:
        raise SystemExit(f"Figure 6 values differ from values_log_v19.txt: {missing[:3]}")
    print(f"  Figure 5: {len(got5)} series equal to the old loader; Figure 6: {len(got6)} logged values equal to "
          f"figures_v19/values_log_v19.txt")
    out = HERE / "values_log_figs5to6_v42.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
