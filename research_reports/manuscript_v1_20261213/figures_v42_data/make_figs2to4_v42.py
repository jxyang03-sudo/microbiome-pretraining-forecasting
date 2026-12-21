"""Figures 2, 3 and 4 for manuscript v42, redrawn at the printed width (PNG and PDF next to this script; never
overwritten).

Researcher request of 2026-12-19: enlarge the type of Figures 1-6 without changing their content. The v17/v33 figures
were drawn 7.2 in wide and printed at the 5.15 in text width (scale 0.715), so their type printed at 4.5-7.2 pt. These
are drawn at 5.15 in, so type prints at the sizes set here, at least 7 pt. The plotting code is that of
figures_v17/make_figures_v17.py (fig_main for Figures 2 and 3, fig_linear for Figure 4, hash-checked and loaded for its
helpers, constants and parsers; its main() is not run), with the same data, marks, colors, line styles, offsets, labels
and notes; the Figure 4 note says "neural network model", as in figures_v33_fig4/make_fig4_v33.py. Only the figure
size, the type sizes, the legend columns and line breaks in titles, axis labels and notes change. Inputs: the
checked_v2 JSON files of Figures 2 and 3 (SHA-256 checked by the v17 HASH table) and Table S4 of supplement_v42.md
(hash-checked; it now also lists single-visit pretraining, 200 rows instead of 160, and Figure 4 draws the same four
arms as before). The values drawn are logged and compared with figures_v17/values_log_v17.txt (Figures 2 and 3: the
first contrast of every panel, the values v17 logged; Figure 4: every series). After drawing, the script checks the
smallest type, that every text lies inside the figure and that no two texts overlap.

Run: python -B make_figs2to4_v42.py
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.ticker import FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
V17 = MS / "figures_v17" / "make_figures_v17.py"
V17_SHA = "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"
V17_LOG = MS / "figures_v17" / "values_log_v17.txt"
SUPP = MS / "supplement_v42.md"
SUPP_SHA = "a40caa15b72864357bebb8aececd7a297b6911b531098f9318b80453f67e140c"
_spec = importlib.util.spec_from_file_location("figures_v17_helpers", V17)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)          # definitions only; its main() is not run
INK, INK2 = H.INK, H.INK2

W = 5.15
MIN_PT = 7.0
SIZES = {"base": 7.5, "title": 7.5, "tick": 7.0, "legend": 7.5, "note": 7.0}
LOG = []


def wrap(fig, s, width_in, size):
    """Greedy wrap at word boundaries, using the measured width of the text."""
    r = fig.canvas.get_renderer()
    words, lines, cur = s.split(" "), [], ""
    for w_ in words:
        trial = w_ if not cur else cur + " " + w_
        t = fig.text(0, 0, trial, fontsize=size)
        ok = t.get_window_extent(r).width / fig.dpi <= width_in
        t.remove()
        if ok or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w_
    lines.append(cur)
    return "\n".join(lines)


def check(fig, name):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    hidden = set()                      # tick labels outside the view limits are not drawn
    for ax in fig.axes:
        for axis, (lo, hi) in ((ax.xaxis, sorted(ax.get_xlim())), (ax.yaxis, sorted(ax.get_ylim()))):
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden.update((id(tick.label1), id(tick.label2)))
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in hidden]
    small = sorted({t.get_fontsize() for t in texts if t.get_fontsize() < MIN_PT})
    if small:
        raise SystemExit(f"{name}: type below {MIN_PT} pt: {small}")
    fb = fig.bbox
    boxes = []
    for t in texts:
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise SystemExit(f"{name}: text outside the figure: {t.get_text()!r}")
        boxes.append((t.get_text(), bb))
    clash = [(a[:30], b[:30]) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:] if ba.overlaps(bb)]
    if clash:
        raise SystemExit(f"{name}: overlapping texts: {clash}")
    print(f"  {name}: {len(texts)} texts; smallest type {min(t.get_fontsize() for t in texts)} pt; none outside the "
          f"figure; no overlaps; {W} x {fig.get_figheight():.2f} in")


def save(fig, name):
    check(fig, name)
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=400 if ext == "png" else None)
    plt.close(fig)


def rc():
    return plt.rc_context({"font.size": SIZES["base"], "xtick.labelsize": SIZES["tick"],
                           "ytick.labelsize": SIZES["tick"], "axes.labelsize": SIZES["base"]})


# ------------------------------------------------------------------------- Figures 2 and 3 (comparisons A and B)
def fig_main(which, height=4.6):
    spec = H.MAIN_FIGS[which]
    with rc():
        fig, axes = plt.subplots(2, 2, figsize=(W, height), sharey=True)
        offsets = (-0.09, 0.0, 0.09)
        for j, cohort in enumerate(H.COHORTS):
            for i, model in enumerate(("M2", "TPG")):
                ax = axes[i, j]
                view = json.loads((H.CHECKED_DIR / f"{which}_{cohort}_{model}.json").read_text(encoding="utf-8"))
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
                for (color, marker, ls, lw), v, dx in zip(H.MAIN_STYLE, data, offsets):
                    ax.plot(x + dx, v[:, 0], color=color, ls=ls, lw=lw, zorder=3)
                    ax.errorbar(x + dx, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="none", ecolor=color,
                                elinewidth=lw * 0.8, capsize=0, zorder=2)
                    ax.plot(x + dx, v[:, 0], ls="none", marker=marker, ms=4.5, mfc=color, mec="white", mew=0.8,
                            zorder=4)
                LOG.append(f"main {which} {cohort} {model}: first contrast " + ", ".join(f"{v:+.3f}" for v in data[0][:, 0]))
                ax.set_xticks(x, levels)
                H.tidy(ax)
                n = {view["levels"][lv]["n_test_patients"] for lv in view["levels"]}
                ax.set_title(f"{cohort} · {H.MODEL_CODE[model]}  (test n = {'/'.join(map(str, sorted(n)))})",
                             fontsize=SIZES["title"], loc="left", color=INK)
                if i == 1:
                    ax.set_xlabel(H.XLABEL)
                if j == 0:
                    ax.set_ylabel("Paired difference in CLR MSE")
        handles = [plt.Line2D([], [], color=c, ls=ls, lw=lw, marker=m, ms=4.5, mfc=c, mec="white")
                   for c, m, ls, lw in H.MAIN_STYLE]
        fig.legend(handles, spec["labels"], loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.995),
                   fontsize=SIZES["legend"], handlelength=2.2, columnspacing=1.2)
        note = wrap(fig, "Below zero: the first arm has the lower error. Bars: 95% patient-bootstrap intervals. "
                    "Exploratory comparison.", W - 0.1, SIZES["note"])
        fig.text(0.01, 0.005, note, fontsize=SIZES["note"], color=INK2, va="bottom")
        nl = note.count("\n") + 1
        fig.tight_layout(rect=(0, (0.03 + 0.13 * nl) / height, 1, 1 - 0.30 / height))
        save(fig, spec["name"])


# --------------------------------------------------------------------------- Figure 4: linear references (S4)
def fig_linear(supp, height=4.7):
    t = H.rows(H.section(supp, "### Supplementary Table S4."))
    if len(t) != 200:                  # 160 rows in v17; the 40 single-visit rows are not drawn, as in v17
        raise SystemExit(f"S4: {len(t)} rows")
    ref = {"HMP2": "Linear mixed-effects model", "MSK": "Pooled ridge regression"}
    order = ("A: with history", "B: P1", "Scratch", "B: P2")          # emphasized series drawn last
    emph = {"Scratch": (1.6, 1.0, 4.6), "B: P2": (2.0, 1.0, 5.0), "A: with history": (1.0, 0.45, 3.8),
            "B: P1": (1.0, 0.45, 3.8)}
    offs = {"Scratch": -0.13, "A: with history": -0.045, "B: P1": 0.045, "B: P2": 0.13}
    with rc():
        fig, axes = plt.subplots(2, 2, figsize=(W, height), sharey=True)
        panel_w = (W - 0.9) / 2
        for j, c in enumerate(H.COHORTS):
            for i, m in enumerate(H.MODELS):
                ax = axes[i, j]
                ax.axhline(0, color=INK2, lw=0.9, zorder=1)
                x = np.log2(H.LEVELS[c])
                for arm in order:
                    pts = []
                    for lv in H.LEVELS[c]:
                        r, = [r for r in t if r[:5] == [c, m, arm, ref[c], str(lv)]]
                        pts.append(H.ci(r[7]))
                    p = np.array(pts)
                    lab, col, mk, ls = H.ARMS[arm]
                    lw, al, ms = emph[arm]
                    H.dodge_plot(ax, x + offs[arm], p[:, 0], p[:, 1], p[:, 2], col, mk, ls, lw=lw, alpha=al, ms=ms)
                    LOG.append(f"linear {c} {m} {arm}: " + ", ".join(f"{v[0]:+.1f}" for v in pts))
                ax.set_xticks(x, [str(v) for v in H.LEVELS[c]])
                ax.yaxis.set_major_locator(MultipleLocator(2.5))      # the v33 ticks (-10.0 to 5.0 by 2.5)
                ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}".replace("-", "−")))
                H.tidy(ax)
                short = "mixed-effects model" if c == "HMP2" else "pooled ridge regression"
                ax.set_title(wrap(fig, f"{c} · {m} vs. {short}", panel_w, SIZES["title"]), fontsize=SIZES["title"],
                             loc="left")
                if i == 1:
                    ax.set_xlabel(H.XLABEL)
                if j == 0:
                    ax.set_ylabel(wrap(fig, "Difference, % of the reference error", 1.45, SIZES["base"]))
        legend_order = ("B: P2", "Scratch", "A: with history", "B: P1")
        hs = [plt.Line2D([], [], color=H.ARMS[a][1], ls=H.ARMS[a][3], lw=emph[a][0], marker=H.ARMS[a][2], ms=4.5,
                         mfc=H.ARMS[a][1], mec="white", alpha=emph[a][1]) for a in legend_order]
        fig.legend(hs, [H.ARMS[a][0] for a in legend_order], loc="upper center", ncol=2, frameon=False,
                   bbox_to_anchor=(0.5, 0.995), fontsize=SIZES["legend"], handlelength=2.2, columnspacing=1.2)
        note = wrap(fig, "Below zero: the neural network model has the lower error. Bars: 95% patient-bootstrap "
                    "intervals. Each cohort against its stronger linear reference. Exploratory comparison.",
                    W - 0.1, SIZES["note"])
        fig.text(0.01, 0.005, note, fontsize=SIZES["note"], color=INK2, va="bottom")
        nl = note.count("\n") + 1
        fig.tight_layout(rect=(0, (0.03 + 0.13 * nl) / height, 1, 1 - 0.42 / height))
        save(fig, "fig4_linear_references")


def main():
    for p, h in ((V17, V17_SHA), (SUPP, SUPP_SHA)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    for p, h in H.HASH.items():
        if p.name.endswith(".json") and hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    H.style()
    fig_main("a")
    fig_main("b")
    fig_linear(SUPP.read_text(encoding="utf-8"))
    old = set(V17_LOG.read_text(encoding="utf-8").splitlines())
    missing = [line for line in LOG if line not in old]
    if missing:
        raise SystemExit(f"values differ from the v17 log: {missing[:3]}")
    print(f"  {len(LOG)} logged series equal to figures_v17/values_log_v17.txt")
    out = HERE / "values_log_figs2to4_v42.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
