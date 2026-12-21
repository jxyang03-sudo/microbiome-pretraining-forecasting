"""Supplementary Figure S8 for manuscript v35: how the targets of one pass were built in comparisons A and B.

Figure 1b already shows one pretraining example of each of the four arms; this figure does not repeat it. It shows only
what Figure 1b does not: the schedule of targets within a pass (A: every visit in turn; B: one random target and cut-off
per person and pass) and a side-by-side summary of the two masked-reconstruction arms with history.
Explanations and numbers are given in the legend (supplement_v35.md) and are not repeated inside the figure.

Researcher's request of 2026-12-19: show how the two masked-reconstruction arms with history differ (A with history and
B P1) and why. Facts drawn from the manuscript text (checked below) and the code: comparison A uses every visit of every
segment with at least two visits as a target once per pass, with all earlier visits of the segment as context
(benchmarks/unified_abc_v1/tasks.py, submission/unified_abc_v1_p1ctx_a/ahist.py); comparison B draws, per person and pass,
one admissible target and then one admissible cut-off, and both B arms receive the visits up to the cut-off
(tasks.py, comparison "B"). Palette and cell drawing as Figure 1 (figures_v33_design). Never overwrites.

Run: python -B make_figS8_v35.py
"""
import hashlib
from pathlib import Path
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
MAIN = HERE.parent / "manuscript_v34.md"
MAIN_SHA = "8d1526ec052b0b863b8c50acd3284d5d3e22803f4ce1643aaf7065743a7b233a"
INK, INK2, BLUE_C, ORANGE = "#191919", "#666666", "#9dc8f7", "#f47230"
NEED = ("Every visit of every segment with at least two visits was used as a reconstruction target once per pass "
        "(4,994 targets in HMP2 and 5,396 in MSK",
        "Each pass drew, for each person, one admissible target visit at random and then one admissible cut-off (507 "
        "people in HMP2 and 623 in MSK",
        "days 28–224 for HMP2 and days 6–57 for MSK",
        "An admissible cut-off had at least two visits up to and including it",
        "visits between the cut-off and the target and visits after the target were not used",
        "In the single-visit arm, the input was the target visit alone, at its original time",
        "When the target was the first visit of its segment, the two arms therefore received the same input",
        "All arms of comparison B shared the people, target visits, cut-offs",
        "(A) whether masked-reconstruction pretraining benefits from each person's earlier visits as context",
        "(B) given the same history, whether a forecasting objective transfers better than masked reconstruction")


W, H, GAP = 0.024, 0.062, 0.044                 # visit width, height, spacing (axes fractions)


def visit(ax, x, y, kind, masked=(1, 4), nf=6):
    ch = H / nf
    for q in range(nf):
        yy = y + q * ch
        if kind == "unused":
            ax.add_patch(Rectangle((x, yy), W, ch, fc="white", ec="#bdbdbd", lw=0.6, ls=(0, (2, 1.5))))
        elif kind == "full" or (kind == "masked" and q in masked):
            ax.add_patch(Rectangle((x, yy), W, ch, fc=ORANGE, ec="white", lw=0.5))
            ax.text(x + W / 2, yy + ch / 2, "?", fontsize=4.8, ha="center", va="center", color="white",
                    fontweight="bold")
        else:
            ax.add_patch(Rectangle((x, yy), W, ch, fc=BLUE_C, ec="white", lw=0.5))


def strip(ax, x0, y, kinds, cut=None, target=None, labels=True):
    """One person's six visits, left to right in time."""
    ax.plot([x0 - 0.012, x0 + 5 * GAP + W + 0.012], [y - 0.005, y - 0.005], color=INK2, lw=0.7)
    for k, kind in enumerate(kinds):
        visit(ax, x0 + k * GAP, y, kind)
    if cut is not None:
        xc = x0 + cut * GAP + W + (GAP - W) / 2
        ax.plot([xc, xc], [y - 0.005, y + H + 0.006], color=INK2, lw=0.7, ls=(0, (2, 1.5)))
        if labels:
            ax.text(xc, y - 0.02, "cut-off", fontsize=6.2, color=INK2, ha="center")
    if target is not None and labels:
        ax.text(x0 + target * GAP + W / 2, y - 0.02, "target", fontsize=6.2, color=INK2, ha="center")


def wrap(ax, x, y, text, width, size=7.2, **kw):
    ax.text(x, y, "\n".join(textwrap.wrap(text, width)), fontsize=size, va="top", linespacing=1.3, **kw)


XS = (0.07, 0.385, 0.70)                          # three strips per row


def main():
    if hashlib.sha256(MAIN.read_bytes()).hexdigest() != MAIN_SHA:
        raise SystemExit("manuscript_v34.md changed")
    text = MAIN.read_text(encoding="utf-8")
    for s in NEED:
        if s not in text:
            raise SystemExit(f"not in the manuscript: {s!r}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7})
    fig = plt.figure(figsize=(7.2, 8.4 * 0.79))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0.21, 1)                          # 1 data unit = 8.4 in; panel c ends above 0.21
    ax.axis("off")
    # ---- a: comparison A, every visit of a segment in turn (explanations are in the legend, not repeated here)
    ax.text(0.02, 0.99, "a", fontsize=9.5, fontweight="bold", va="top")
    ax.text(0.05, 0.99, "Comparison A, masked reconstruction with history: all targets of one pass for one segment",
            fontsize=8.6, va="top")
    for k in range(6):
        x, y = XS[k % 3], 0.85 - (k // 3) * 0.135
        ax.text(x - 0.012, y + H + 0.012, f"Target: visit {k + 1}", fontsize=7.2, fontweight="bold", va="bottom")
        strip(ax, x, y, ["obs"] * k + ["masked"] + ["unused"] * (5 - k), target=k)
    # ---- b: comparison B, one random target and cut-off per person and pass
    ax.text(0.02, 0.655, "b", fontsize=9.5, fontweight="bold", va="top")
    ax.text(0.05, 0.655, "Comparison B, P1: the target of one person in three passes", fontsize=8.6, va="top")
    for k, (cut, tgt) in enumerate(((2, 4), (1, 3), (2, 5))):
        x, y = XS[k], 0.525
        ax.text(x - 0.012, y + H + 0.012, f"Pass {k + 1}", fontsize=7.2, fontweight="bold", va="bottom")
        kinds = ["obs"] * (cut + 1) + ["unused"] * 5
        kinds[tgt] = "masked"
        strip(ax, x, y, kinds[:6], cut=cut, target=tgt)
    for q, (fc, ec, ls, lab) in enumerate(((BLUE_C, "white", "-", "Observed input"),
                                           (ORANGE, "white", "-", "Hidden; predicted and supervised"),
                                           ("white", "#bdbdbd", (0, (2, 1.5)), "Visit not used as input"))):
        x = (0.05, 0.30, 0.62)[q]
        ax.add_patch(Rectangle((x, 0.455), 0.022, 0.012, fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(x + 0.032, 0.461, lab, fontsize=7.2, va="center")
    # ---- c: the two arms with history side by side
    ax.text(0.02, 0.42, "c", fontsize=9.5, fontweight="bold", va="top")
    ax.text(0.05, 0.42, "The two masked-reconstruction arms with history", fontsize=8.6, va="top")
    cols, widths = (0.05, 0.27, 0.62), (26, 44, 44)
    rows = (("", "Comparison A, with history", "Comparison B, P1"),
            ("Targets per pass", "every visit of every segment with at least two visits",
             "one visit per person, drawn at random"),
            ("Context", "all earlier visits of the segment, up to the target visit",
             "visits up to a cut-off 28–224 days (HMP2) or 6–57 days (MSK) before the target"),
            ("Compared with", "masked reconstruction on single visits", "forecasting (P2)"),
            ("Question", "whether masked reconstruction benefits from each person's earlier visits as context",
             "given the same history, whether forecasting transfers better than masked reconstruction"))
    y, line = 0.387, 0.0158
    for r, cells in enumerate(rows):
        if r:
            ax.plot([0.04, 0.96], [y + 0.007, y + 0.007], color="#d9d9d9", lw=0.6)
        parts = [textwrap.wrap(c, w) or [""] for c, w in zip(cells, widths)]
        for x, lines, k in zip(cols, parts, range(3)):
            ax.text(x, y, "\n".join(lines), fontsize=7.0, va="top", linespacing=1.3,
                    fontweight="bold" if (r == 0 or k == 0) else "normal", color=INK)
        y -= line * max(len(q) for q in parts) + 0.008
    for ext in ("png", "pdf"):
        out = HERE / f"figS8_arms.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
