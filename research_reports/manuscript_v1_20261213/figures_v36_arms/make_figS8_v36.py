"""Supplementary Figure S8 for manuscript v36: how the targets of one pass were built in comparisons A and B.

Same content as figures_v35_arms/make_figS8_v35.py, redrawn at the printed width (370.6 pt = 5.15 in, measured in the
latex_v25 supplement) so that every label prints at 7 pt or more and the "?" of hidden cells at 5.5 pt (review
of v35, item 4.2: the v35 table printed at about 5 pt). In panel b the cut-off label sits below the target label;
table lines share baselines across columns. The table row "Context" is renamed "Earlier visits supplied",
because both masked-reconstruction arms also receive the unmasked features of the target visit (stated in the legend).
Layout is in inches. Figure 1b already shows one pretraining example of each arm; this figure does not repeat it, and
explanations and numbers are given in the legend (supplement_v36.md), not inside the figure. Never overwrites.

Run: python -B make_figS8_v36.py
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
MAIN = HERE.parent / "manuscript_v36.md"
MAIN_SHA = "49fa0011b6b9fd69ab13171ce341ae924653857c7bf7957ffb6690f9babb4526"
INK, INK2, BLUE_C, ORANGE = "#191919", "#666666", "#9dc8f7", "#f47230"
NEED = ("Every visit of every segment with at least two visits was used as a reconstruction target once per pass",
        "Each pass drew, for each person, one admissible target visit at random and then one admissible cut-off",
        "days 28–224 for HMP2 and days 6–57 for MSK",
        "An admissible cut-off had at least two visits up to and including it",
        "visits between the cut-off and the target and visits after the target were not used",
        "In the single-visit arm, the input was the target visit alone, at its original time",
        "masked reconstruction used the same cut-off so that both arms received the same earlier visits",
        "(A) whether masked-reconstruction pretraining benefits from each person's earlier visits as context",
        "(B) given the same history, whether a forecasting objective transfers better than masked reconstruction")

FW = 5.15                                  # figure width, in
CW, CH, NF, GAP = 0.125, 0.085, 5, 0.215   # cell width and height, features per visit, visit spacing (in)
LABEL, TITLE, LETTER, QMARK = 7.0, 8.0, 9.0, 5.5
XS = (0.12, 1.83, 3.54)                     # left edge of the three strips in a row (in)


def visit(ax, x, y, kind, masked=(1, 3)):
    for q in range(NF):
        yy = y + q * CH
        if kind == "unused":
            ax.add_patch(Rectangle((x, yy), CW, CH, fc="white", ec="#bdbdbd", lw=0.6, ls=(0, (2, 1.5))))
        elif kind == "masked" and q in masked:
            ax.add_patch(Rectangle((x, yy), CW, CH, fc=ORANGE, ec="white", lw=0.5))
            ax.text(x + CW / 2, yy + CH / 2, "?", fontsize=QMARK, ha="center", va="center", color="white",
                    fontweight="bold")
        else:
            ax.add_patch(Rectangle((x, yy), CW, CH, fc=BLUE_C, ec="white", lw=0.5))


def strip(ax, x0, y, kinds, title, cut=None, target=None):
    """One person's six visits, left to right in time; y is the bottom of the cells."""
    ax.text(x0 - 0.06, y + NF * CH + 0.07, title, fontsize=LABEL, fontweight="bold", va="bottom")
    ax.plot([x0 - 0.06, x0 + 5 * GAP + CW + 0.06], [y - 0.03, y - 0.03], color=INK2, lw=0.7)
    for k, kind in enumerate(kinds):
        visit(ax, x0 + k * GAP, y, kind)
    if cut is not None:
        xc = x0 + cut * GAP + CW + (GAP - CW) / 2
        ax.plot([xc, xc], [y - 0.03, y + NF * CH + 0.03], color=INK2, lw=0.7, ls=(0, (2, 1.5)))
        ax.plot([xc, xc], [y - 0.03, y - 0.19], color=INK2, lw=0.7, ls=(0, (2, 1.5)))
        ax.text(xc, y - 0.21, "cut-off", fontsize=LABEL, color=INK2, ha="center", va="top")
    ax.text(x0 + target * GAP + CW / 2, y - 0.07, "target", fontsize=LABEL, color=INK2, ha="center", va="top")


def heading(ax, y, letter, text):
    ax.text(0.0, y, letter, fontsize=LETTER, fontweight="bold", va="top")
    ax.text(0.2, y, text, fontsize=TITLE, va="top")


def main():
    if hashlib.sha256(MAIN.read_bytes()).hexdigest() != MAIN_SHA:
        raise SystemExit("manuscript_v36.md changed")
    text = MAIN.read_text(encoding="utf-8")
    for s in NEED:
        if s not in text:
            raise SystemExit(f"not in the manuscript: {s!r}")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": LABEL})
    top = 6.4
    fig = plt.figure(figsize=(FW, top))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, FW)
    ax.set_ylim(0, top)
    ax.axis("off")
    y = top - 0.02
    # ---- a: comparison A, every visit of a segment in turn
    heading(ax, y, "a", "Comparison A, with history: all targets of one segment in one pass")
    for k in range(6):
        yb = y - 0.75 - (k // 3) * 0.98
        strip(ax, XS[k % 3], yb, ["obs"] * k + ["masked"] + ["unused"] * (5 - k), f"Target: visit {k + 1}",
              target=k)
    y -= 2.25
    # ---- b: comparison B, one random target and cut-off per person and pass
    heading(ax, y, "b", "Comparison B, P1: the target of one person in three passes")
    for k, (cut, tgt) in enumerate(((2, 4), (1, 3), (2, 5))):
        kinds = (["obs"] * (cut + 1) + ["unused"] * 5)[:6]
        kinds[tgt] = "masked"
        strip(ax, XS[k], y - 0.75, kinds, f"Pass {k + 1}", cut=cut, target=tgt)
    y -= 1.45
    for x, (fc, ec, ls, lab) in zip((0.2, 1.48, 3.45),
                                    ((BLUE_C, "white", "-", "Observed input"),
                                     (ORANGE, "white", "-", "Hidden; predicted and supervised"),
                                     ("white", "#bdbdbd", (0, (2, 1.5)), "Visit not used as input"))):
        ax.add_patch(Rectangle((x, y - 0.045), 0.16, 0.09, fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(x + 0.22, y, lab, fontsize=LABEL, va="center")
    y -= 0.25
    # ---- c: the two arms with history side by side
    heading(ax, y, "c", "The two masked-reconstruction arms with history")
    cols, widths = (0.2, 1.55, 3.4), (19, 30, 29)
    rows = (("", "Comparison A, with history", "Comparison B, P1"),
            ("Targets per pass", "every visit of every segment with at least two visits",
             "one visit per person, drawn at random"),
            ("Earlier visits supplied", "all earlier visits of the segment",
             "visits up to a cut-off 28–224 days (HMP2) or 6–57 days (MSK) before the target"),
            ("Compared with", "masked reconstruction on single visits", "forecasting (P2)"),
            ("Question", "whether masked reconstruction benefits from each person's earlier visits as context",
             "given the same history, whether forecasting transfers better than masked reconstruction"))
    y -= 0.27
    line = LABEL * 1.3 / 72
    for r, cells in enumerate(rows):
        if r:
            ax.plot([0.15, FW - 0.05], [y + 0.05, y + 0.05], color="#d9d9d9", lw=0.6)
        parts = [textwrap.wrap(c, w) or [""] for c, w in zip(cells, widths)]
        for x, lines, k in zip(cols, parts, range(3)):
            for i, ln in enumerate(lines):           # one baseline per line, shared by the three columns
                ax.text(x, y - LABEL / 72 - i * line, ln, fontsize=LABEL, va="baseline",
                        fontweight="bold" if (r == 0 or k == 0) else "normal", color=INK)
        y -= line * max(len(q) for q in parts) + 0.1
    if y < 0.02:
        raise SystemExit(f"panel c runs past the bottom ({y:.2f} in)")
    print(f"space left below panel c: {y:.2f} in")
    for ext in ("png", "pdf"):
        out = HERE / f"figS8_arms.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=400, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
