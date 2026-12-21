"""Figure 1 for manuscript v33 (written next to this script as PNG and PDF; never overwritten).

Copied from figures_v31_design/make_fig1_v31.py with these changes after the v32 review: panel a says that the encoder
and the new forecasting head are fine-tuned jointly (not "all parameters trained"); panel c gives the interquartile
ranges of the days from the last history visit to the targets (Table 1); panel d is simplified, with larger type, and
says "best eligible checkpoint" and "matched initialization"; the learning-rate rule is left to the legend. The checks
read manuscript_v33.md.

Earlier description (v31):

Panels a-c are those of figures_v17/make_figures_v17.py (code copied unchanged except for the checks, which now read
manuscript_v30.md, and the vertical positions: panels b and c moved up, so that the figure with panel d fits the
text block). Panel d is new (researcher's request of 2026-12-18): what pretraining passes
to the downstream task. Checked against the code: only the encoder weights at the arm's selected checkpoint are copied
(load_encoder_state, strict); the pretext heads and the optimizer state are not; the forecasting head is new, with the
same initialization in every arm and in Scratch (head digest checked); encoder and head are trained together, the encoder
at 1 or 0.1 times the head learning rate; the feature panel, pseudocount and mu/tau, fitted once on the pretraining-training
participants, and the mapping of days to model time are used by every arm, Scratch included. Palette and helpers as v17.

Run: python -B make_fig1_v31.py
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
MAIN = MS / "manuscript_v33.md"
MAIN_SHA = "2a04e32b53abaddd57fcb0dd83ed085049a58f09bec81bc5c3b8a59cd9b9d271"
V17 = MS / "figures_v17" / "make_figures_v17.py"
V17_SHA = "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"
_spec = importlib.util.spec_from_file_location("figures_v17_helpers", V17)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)          # definitions only; its main() is not run
INK, INK2, BLUE, ORANGE = H.INK, H.INK2, H.BLUE, H.ORANGE
style = H.style
YMIN = -0.208                        # panel d below the v17 panels; same scale as v17 (b and c moved closer)


def save(fig, name):
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=300)
    plt.close(fig)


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
    need(main, "1,709 (1,536 / 173)", "932 (792 / 140)", "25 public studies in curatedMetagenomicData",
         "| Training patients per fold | 8, 16, 32, 48, 64 | 8, 16, 32, 64, 128 |",
         "| Validation patients per fold | 16 | 33 |", "| History window, days | 0 to 56 | −30 to 28 |",
         "| Target window, days | 57 onwards | 29 to 84 |", "| History visits per patient | 4 (3–4); 2–7 | 7 (4–14); 2–26 |",
         "| Target visits per patient | 9 (8–14); 1–20 | 2 (1–3); 1–26 |",
         "| Days from last history visit to targets¹ | 133.0 (119.0–147.0) | 28.0 (14.0–40.0) |",
         "| Time origin (day 0) | Study week 0³ | First transplant |",
         "three repetitions of five-fold cross-validation", "three *training seeds*",
         "a random 15% of the features of one target visit", "420 days, for HMP2 and 120 days for MSK)",
         "copying a pretrained encoder into a model with a randomly initialized forecasting head",
         "The encoder and the forecasting head were then trained together",
         "The encoder weights are the only weights carried from pretraining to the downstream task",
         "The encoder at the selected checkpoint was transferred", "selected its own checkpoint",
         "The learning rate of the forecasting head was 1 × 10⁻³", "from 1 × 10⁻³ and 1 × 10⁻⁴",
         "the same head initialization", "best eligible checkpoint", "matched initialization across all arms and Scratch", "were applied unchanged to pretraining-validation and downstream data")
    fig = plt.figure(figsize=(7.2, 8.4 * (1 - YMIN)))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(YMIN, 1)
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
        "Encoder + new forecasting\nhead, fine-tuned jointly\n\n"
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
    ax.text(0.02, 0.745, "b", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.745, "Inputs and targets of one pretraining example (one person; columns are visits, cells are "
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
        yy = 0.615 - k * 0.1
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
    ax.text(0.645, 0.615 - 3 * 0.1 - 0.02, "time →", fontsize=6.3, color=INK2)
    lx, ly = 0.70, 0.645
    for q, (fc, ec, ls, lab) in enumerate((("#9dc8f7", "white", "-", "Observed input"),
                                           (ORANGE, "white", "-", "Hidden; predicted and supervised"),
                                           ("white", "#bdbdbd", (0, (2, 1.5)), "Visit not used as input"))):
        ax.add_patch(Rectangle((lx, ly - q * 0.035), 0.022, 0.018, fc=fc, ec=ec, lw=0.8, ls=ls))
        ax.text(lx + 0.032, ly - q * 0.035 + 0.009, lab, fontsize=6.8, va="center")
    ax.text(0.70, 0.53, "Schematic: 2 of 6 cells are hidden\nhere; 15% of the features were\nhidden in the study.",
            fontsize=6.4, va="top", color=INK2, linespacing=1.35)
    ax.text(0.70, 0.44, "Downstream (all arms and Scratch):\nevery visit of the history window\n+ the query times of the "
            "target\nvisits → compositions of all\ntarget visits", fontsize=6.8, va="top", linespacing=1.35)
    # ---- c: downstream time windows
    ax.text(0.02, 0.255, "c", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.255, "Downstream time windows (days)", fontsize=9, va="top")
    for k, (c, lo, hi, cut, end, origin, hv, tv, gap, ticks, endlab) in enumerate((
            ("HMP2", 0, 420, 56, 420, "day 0: study week 0", "4 (3–4)", "9 (8–14)", "133 (119–147)", (0, 56, 140, 280, 420),
             "420: end of the\nmodel time window"),
            ("MSK", -30, 84, 28, 84, "day 0: first transplant", "7 (4–14)", "2 (1–3)", "28 (14–40)", (-30, 0, 28, 56, 84),
             None))):
        yy = 0.17 - k * 0.09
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
        ax.text(0.69, yy + 0.012, f"History visits {hv}; target visits {tv}\ndays from last history visit to targets:\n{gap}",
                fontsize=6.4, va="center", color=INK, linespacing=1.3)
    ax.text(0.02, 0.04, "Visit numbers and days: median (interquartile range) across patients (Table 1).",
            fontsize=6.5, color=INK2, va="bottom")
    panel_d(ax)
    save(fig, "fig1_design")


def rbox(ax, x, y, w, h, fc, ec=INK2, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.008", fc=fc, ec=ec, lw=0.8,
                                ls=ls))


def two_lines(ax, x, y, bold, plain, size=9.0):
    ax.text(x, y + 0.009, bold, fontsize=size, fontweight="bold", ha="center", va="center")
    ax.text(x, y - 0.012, plain, fontsize=size - 0.6, ha="center", va="center", color=INK)


def panel_d(ax):
    """What pretraining passes to the downstream task (simplified in v33, larger type)."""
    ax.text(0.02, 0.015, "d", fontsize=10, fontweight="bold", va="top")
    ax.text(0.05, 0.015, "What pretraining passes to the downstream task", fontsize=9, va="top")
    ax.text(0.19, -0.022, "Pretraining (one arm)", fontsize=8.6, ha="center", va="center", color=INK2)
    ax.text(0.79, -0.022, "Downstream model", fontsize=8.6, ha="center", va="center", color=INK2)
    bh = 0.05
    r1, r2 = -0.085, -0.150                       # lower edges of the two rows
    rbox(ax, 0.02, r1, 0.34, bh, "#9dc8f7", ec="none")
    two_lines(ax, 0.19, r1 + bh / 2, "Pretrained encoder", "best eligible checkpoint of the arm")
    rbox(ax, 0.60, r1, 0.38, bh, "#9dc8f7", ec="none")
    two_lines(ax, 0.79, r1 + bh / 2, "Encoder, fine-tuned", "pretrained copy, or random (Scratch)")
    ax.annotate("", xy=(0.596, r1 + bh / 2), xytext=(0.364, r1 + bh / 2),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.8))
    ax.text(0.48, r1 + bh / 2 + 0.006, "copy weights", fontsize=8.6, ha="center", va="bottom", fontweight="bold")
    rbox(ax, 0.02, r2, 0.34, bh, "#e4e4e4", ec="none")
    two_lines(ax, 0.19, r2 + bh / 2, "Pretext head", "and optimizer state")
    ax.annotate("", xy=(0.41, r2 + bh / 2), xytext=(0.364, r2 + bh / 2),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0))
    ax.text(0.418, r2 + bh / 2, "discarded", fontsize=8.6, va="center", color=INK2)
    rbox(ax, 0.60, r2, 0.38, bh, "#fbd3bd", ec="none")
    two_lines(ax, 0.79, r2 + bh / 2, "New forecasting head", "matched initialization in all arms")
    yb = YMIN + 0.006
    rbox(ax, 0.02, yb, 0.96, 0.042, "#f3f3f3", ec="#bdbdbd")
    ax.text(0.5, yb + 0.021, "Shared by every arm, including Scratch: feature panel, pseudocount, $\\mu_j$ and "
            "$\\tau_j$ (fitted on the\npretraining-training participants), and the mapping of days to model time",
            fontsize=8.2, ha="center", va="center", linespacing=1.3)


def main():
    for p, h in ((MAIN, MAIN_SHA), (V17, V17_SHA)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    style()
    fig_design(MAIN.read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.exit(main())
