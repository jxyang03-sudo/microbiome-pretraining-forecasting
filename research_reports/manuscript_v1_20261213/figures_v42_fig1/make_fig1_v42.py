"""Figure 1 for manuscript v42, redrawn at the printed width (written next to this script as PNG and PDF; never
overwritten).

Researcher request of 2026-12-19: enlarge the type of Figures 1-6 without changing their content. The v33 figure was
drawn 7.2 in wide and printed at the 5.15 in text width (scale 0.715), so its type printed at 4.1-7.2 pt. This version
is drawn at 5.15 in, so type prints at the sizes set here: at least 7 pt, except the "?" inside the 0.07 in cells of
panel b (5.5 pt, as in Additional file 1: Figure S8). Panels, words, numbers, colors and line styles are those of
figures_v33_design/make_fig1_v33.py; only sizes, positions and line breaks change. Line breaks are computed from the
measured width of the text and fall between the original words (the original break in "curated-MetagenomicData" is
kept); paragraphs inside the panel a boxes are separated by a smaller gap than the blank line of v33; in panel c the
side notes moved below each time axis, so the axes span the full width and "history" fits the HMP2 history window.
After drawing, the script checks the smallest type, that every text lies inside the figure and that no two texts
overlap. At 7 pt the figure is taller than the text height of the PDF (7.68 in); the PDF scales it to that height
(keepaspectratio in latex_v33), so the smallest type there is 7 pt times the printed scale, reported at the end. The
checks of the facts shown read manuscript_v42.md.

Run: python -B make_fig1_v42.py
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
MAIN = MS / "manuscript_v42.md"
MAIN_SHA = "abb6e3d440e07feac1c2ba620d588a00e65b7a177dea9d2bccf6991cd304e0b1"
V17 = MS / "figures_v17" / "make_figures_v17.py"
V17_SHA = "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"
_spec = importlib.util.spec_from_file_location("figures_v17_helpers", V17)
H = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(H)          # definitions only; its main() is not run
INK, INK2, BLUE, ORANGE = H.INK, H.INK2, H.BLUE, H.ORANGE

W = 5.15                             # printed width, in
HMAX = 7.68                          # text height of the PDF, in (for the reported scale)
PANEL, TITLE, HEAD, BODY, SMALL_Q = 9.5, 8.0, 7.5, 7.0, 5.5
MIN_PT = 7.0
LS = 1.18                            # line spacing
LIGHT_BLUE, LIGHT_ORANGE = "#9dc8f7", "#fbd3bd"


class Canvas:
    """Axes in inches, y measured downwards from the top (converted when drawing)."""

    def __init__(self, height):
        self.h = height
        self.fig = plt.figure(figsize=(W, height))
        self.ax = self.fig.add_axes((0, 0, 1, 1))
        self.ax.set_xlim(0, W)
        self.ax.set_ylim(0, height)
        self.ax.axis("off")
        self.r = self.fig.canvas.get_renderer()

    def y(self, t):
        return self.h - t

    def text(self, x, t, s, **kw):
        return self.ax.text(x, self.y(t), s, **kw)

    def width(self, s, size, weight="normal"):
        tt = self.ax.text(0, 0, s, fontsize=size, fontweight=weight)
        w = tt.get_window_extent(self.r).width / self.fig.dpi
        tt.remove()
        return w

    def wrap(self, s, width, size, weight="normal"):
        """Greedy wrap of each original line at word boundaries (and after a hyphen that ends a token)."""
        out = []
        for line in s.split("\n"):
            if not line:
                out.append("")
                continue
            cur = ""
            for word in line.split(" "):
                trial = word if not cur else cur + " " + word
                if self.width(trial, size, weight) <= width:
                    cur = trial
                    continue
                if cur:
                    out.append(cur)
                cur = word
                if self.width(cur, size, weight) > width:
                    raise SystemExit(f"word too wide for {width:.2f} in at {size} pt: {word!r}")
            out.append(cur)
        return "\n".join(out)


def line_h(size, n):
    return n * size * LS / 72


def need(main, *snippets):
    for s in snippets:
        if s not in main:
            raise SystemExit(f"Figure 1: {s!r} not found in the manuscript")


def draw(cv):
    ax = cv.ax
    t = 0.04
    # ------------------------------------------------------------------ a: workflow
    cv.text(0.03, t, "a", fontsize=PANEL, fontweight="bold", va="top")
    cv.text(0.22, t, "Study workflow", fontsize=TITLE, va="top")
    t += 0.24
    gap, m = 0.08, 0.03
    w = (W - 2 * m - 3 * gap) / 4
    pad = 0.045
    pgap = 0.07                                     # gap between paragraphs (a blank line in v33)
    bodies = (("Pretraining data", "HMP2: 1,709 people from 25 other studies in curated- MetagenomicData\n\n"
               "MSK: 932 other participants of the same cohort", "#eef5fd"),
              ("Pretrain encoder", "A: masked reconstruction, with history vs. single visit\n\n"
               "B, same history: P2 forecasting vs. P1 masked reconstruction", "#eef5fd"),
              ("Fine-tune", "Encoder + new forecasting head, fine-tuned jointly\n\n"
               "Training patients per fold: HMP2 8–64, MSK 8–128\n\n5 folds × 3 repetitions × 3 training seeds",
               "#fdf1ea"),
              ("Evaluate", "Test patients: HMP2 107, MSK 210; CLR MSE paired by patient\n\n"
               "References: History Mean, Last Observation, linear models", "#f3f3f3"))
    wrapped = []
    for title, body, fc in bodies:
        paras = [cv.wrap(pp, w - 2 * pad, BODY).replace("curated- ", "curated-\n") for pp in body.split("\n\n")]
        wrapped.append((cv.wrap(title, w - 2 * pad, HEAD, "bold"), paras, fc))
    para_h = lambda paras: sum(line_h(BODY, len(pp.split("\n"))) for pp in paras) + pgap * (len(paras) - 1)  # noqa
    bh = 0.06 + line_h(HEAD, 1) + 0.05 + max(para_h(pp) for _, pp, _ in wrapped) + 0.05
    for k, (title, body, fc) in enumerate(wrapped):
        x = m + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, cv.y(t + bh)), w, bh, boxstyle="round,pad=0,rounding_size=0.06", fc=fc,
                                    ec=INK2, lw=0.8))
        cv.text(x + pad, t + 0.06, title, fontsize=HEAD, fontweight="bold", va="top")
        tp = t + 0.06 + line_h(HEAD, 1) + 0.05
        for pp in body:
            cv.text(x + pad, tp, pp, fontsize=BODY, va="top", linespacing=LS)
            tp += line_h(BODY, len(pp.split("\n"))) + pgap
        if k < 3:
            ax.annotate("", xy=(x + w + gap - 0.005, cv.y(t + bh / 2)), xytext=(x + w + 0.005, cv.y(t + bh / 2)),
                        arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, mutation_scale=8))
    xs = [m + k * (w + gap) for k in range(4)]
    t += bh
    ts = t + 0.14                                   # Scratch: random initialization, straight to fine-tuning
    scratch = "Scratch: no pretraining"
    cv.text(xs[1] + w / 2, ts, scratch, fontsize=BODY, ha="center", va="center", color=INK,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=INK2, lw=0.7, ls=(0, (3, 2))))
    s_right = xs[1] + w / 2 + cv.width(scratch, BODY) / 2 + 0.08
    ax.annotate("", xy=(xs[2] + 0.30, cv.y(t + 0.005)), xytext=(s_right, cv.y(ts)),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9, ls=(0, (3, 2)), mutation_scale=8,
                                shrinkA=0, shrinkB=0, connectionstyle="angle,angleA=0,angleB=90,rad=0"))
    t = ts + 0.20
    # ------------------------------------------------------------------ b: pretraining inputs and targets
    cv.text(0.03, t, "b", fontsize=PANEL, fontweight="bold", va="top")
    title_b = cv.wrap("Inputs and targets of one pretraining example (one person; columns are visits, cells are "
                      "features)", W - 0.25, TITLE)
    cv.text(0.22, t, title_b, fontsize=TITLE, va="top", linespacing=LS)
    t += line_h(TITLE, len(title_b.split("\n"))) + 0.08
    rows_b = [
        ("A: with history", "all earlier visits + the target visit with 15% of its features hidden",
         ["obs", "obs", "obs", "target-masked", "unused"]),
        ("A: single visit", "the target visit alone, 15% of its features hidden, at its original time",
         ["unused", "unused", "unused", "target-masked", "unused"]),
        ("B: P1 (masked reconstruction)", "visits up to a cut-off + the target visit with 15% of its features hidden",
         ["obs", "obs", "unused", "target-masked", "unused"]),
        ("B: P2 (forecasting)", "visits up to a cut-off; all features of the target visit are predicted",
         ["obs", "obs", "unused", "target-full", "unused"]),
    ]
    left_w = 1.70
    vx = (1.86, 2.10, 2.34, 2.64, 2.92)
    ax_x0, ax_x1 = 1.78, 3.30
    cw, ch, nf = 0.12, 0.052, 6
    col_h = ch * nf
    lab_t = 0.06                                     # labels below the axis line
    top = t
    b_top = t
    for k, (name, desc, kinds) in enumerate(rows_b):
        name_w = cv.wrap(name, left_w, HEAD, "bold")
        d = cv.wrap(desc, left_w, BODY)
        text_h = 0.02 + line_h(HEAD, len(name_w.split("\n"))) + 0.04 + line_h(BODY, len(d.split("\n")))
        cv.text(0.05, top + 0.02, name_w, fontsize=HEAD, fontweight="bold", va="top", linespacing=LS)
        cv.text(0.05, top + 0.02 + line_h(HEAD, len(name_w.split("\n"))) + 0.04, d, fontsize=BODY, va="top",
                color=INK2, linespacing=LS)
        base = top + col_h
        ax.plot([ax_x0, ax_x1], [cv.y(base + 0.03), cv.y(base + 0.03)], color=INK2, lw=0.7)
        for x0, kind in zip(vx, kinds):
            for q in range(nf):
                yy = cv.y(base - q * ch)
                if kind == "unused":
                    ax.add_patch(Rectangle((x0, yy), cw, ch, fc="white", ec="#bdbdbd", lw=0.6, ls=(0, (2, 1.5))))
                elif kind == "target-full" or (kind == "target-masked" and q in (1, 4)):
                    ax.add_patch(Rectangle((x0, yy), cw, ch, fc=ORANGE, ec="white", lw=0.6))
                    ax.text(x0 + cw / 2, yy + ch / 2, "?", fontsize=SMALL_Q, ha="center", va="center",
                            color="white", fontweight="bold")
                else:
                    ax.add_patch(Rectangle((x0, yy), cw, ch, fc=LIGHT_BLUE, ec="white", lw=0.6))
        if name.startswith("B"):
            xc = (vx[1] + cw + vx[2]) / 2
            ax.plot([xc, xc], [cv.y(base + 0.03), cv.y(top - 0.02)], color=INK2, lw=0.7, ls=(0, (2, 1.5)))
            cv.text(xc, base + lab_t, "cut-off", fontsize=BODY, color=INK2, ha="center", va="top")
        cv.text(vx[3] + cw / 2, base + lab_t, "target", fontsize=BODY, color=INK2, ha="center", va="top")
        last_base = base
        top = max(base + lab_t + line_h(BODY, 1) + 0.05, top + text_h + 0.07)
    cv.text(ax_x1, last_base + lab_t, "time →", fontsize=BODY, color=INK2, ha="right", va="top")
    rx = 3.42
    rw = W - rx - 0.03
    ly = b_top + 0.02
    for q, (fc, ec, ls, lab) in enumerate((("#9dc8f7", "white", "-", "Observed input"),
                                           (ORANGE, "white", "-", "Hidden; predicted and supervised"),
                                           ("white", "#bdbdbd", (0, (2, 1.5)), "Visit not used as input"))):
        lab_w = cv.wrap(lab, rw - 0.22, BODY)
        ax.add_patch(Rectangle((rx, cv.y(ly + 0.12)), 0.13, 0.12, fc=fc, ec=ec, lw=0.8, ls=ls))
        cv.text(rx + 0.2, ly + 0.06, lab_w, fontsize=BODY, va="center", linespacing=LS)
        ly += max(0.22, line_h(BODY, len(lab_w.split("\n"))) + 0.1)
    ly += 0.08
    note = cv.wrap("Schematic: 2 of 6 cells are hidden here; 15% of the features were hidden in the study.", rw, BODY)
    cv.text(rx, ly, note, fontsize=BODY, va="top", color=INK2, linespacing=LS)
    ly += line_h(BODY, len(note.split("\n"))) + 0.16
    down = cv.wrap("Downstream (all arms and Scratch):\nevery visit of the history window + the query times of the "
                   "target visits → compositions of all target visits", rw, BODY)
    cv.text(rx, ly, down, fontsize=BODY, va="top", linespacing=LS)
    ly += line_h(BODY, len(down.split("\n")))
    t = max(top, ly) + 0.12
    # ------------------------------------------------------------------ c: downstream time windows
    cv.text(0.03, t, "c", fontsize=PANEL, fontweight="bold", va="top")
    cv.text(0.22, t, "Downstream time windows (days)", fontsize=TITLE, va="top")
    t += 0.24
    x0, x1 = 0.62, W - 0.14
    for k, (c, lo, hi, cut, end, origin, hv, tv, gap_d, ticks, endlab) in enumerate((
            ("HMP2", 0, 420, 56, 420, "day 0: study week 0", "4 (3–4)", "9 (8–14)", "133 (119–147)",
             (0, 56, 140, 280, 420), "end of the model time window"),
            ("MSK", -30, 84, 28, 84, "day 0: first transplant", "7 (4–14)", "2 (1–3)", "28 (14–40)",
             (-30, 0, 28, 56, 84), None))):
        sx = lambda d: x0 + (d - lo) / (hi - lo) * (x1 - x0)  # noqa: E731
        cv.text(x0, t, origin, fontsize=BODY, va="top", color=INK2)
        bar_t = t + line_h(BODY, 1) + 0.03
        bar_h = 0.17
        cv.text(0.05, bar_t + bar_h / 2, c, fontsize=HEAD, fontweight="bold", va="center")
        ax.add_patch(Rectangle((sx(lo), cv.y(bar_t + bar_h)), sx(cut) - sx(lo), bar_h, fc=LIGHT_BLUE, ec="none"))
        ax.add_patch(Rectangle((sx(cut), cv.y(bar_t + bar_h)), sx(end) - sx(cut), bar_h, fc=LIGHT_ORANGE, ec="none"))
        cv.text((sx(lo) + sx(cut)) / 2, bar_t + bar_h / 2, "history", fontsize=BODY, ha="center", va="center")
        cv.text((sx(cut) + sx(end)) / 2, bar_t + bar_h / 2, "targets", fontsize=BODY, ha="center", va="center")
        axis_t = bar_t + bar_h
        ax.plot([x0, x1], [cv.y(axis_t), cv.y(axis_t)], color=INK2, lw=0.7)
        for d in ticks:
            ax.plot([sx(d), sx(d)], [cv.y(axis_t + 0.04), cv.y(axis_t)], color=INK2, lw=0.7)
            cv.text(sx(d), axis_t + 0.06, f"{d}".replace("-", "−"), fontsize=BODY, ha="center", va="top", color=INK2)
        tl = axis_t + 0.06 + line_h(BODY, 1) + 0.03
        if endlab:
            cv.text(sx(hi), tl, endlab, fontsize=BODY, ha="right", va="top", color=INK2)
        side = f"History visits {hv}; target visits {tv}\ndays from last history visit to targets: {gap_d}"
        cv.text(x0, tl, side, fontsize=BODY, va="top", color=INK, linespacing=LS)
        t = tl + line_h(BODY, 2) + 0.10
    foot = cv.wrap("Visit numbers and days: median (interquartile range) across patients (Table 1).", W - 0.08, BODY)
    cv.text(0.03, t, foot, fontsize=BODY, color=INK2, va="top", linespacing=LS)
    t += line_h(BODY, len(foot.split("\n"))) + 0.16
    # ------------------------------------------------------------------ d: what pretraining passes on
    cv.text(0.03, t, "d", fontsize=PANEL, fontweight="bold", va="top")
    cv.text(0.22, t, "What pretraining passes to the downstream task", fontsize=TITLE, va="top")
    t += 0.24
    lx0, lw_, rx0, rw_ = 0.03, 1.80, 3.02, 2.10
    cv.text(lx0 + lw_ / 2, t, "Pretraining (one arm)", fontsize=BODY, ha="center", va="top", color=INK2)
    cv.text(rx0 + rw_ / 2, t, "Downstream model", fontsize=BODY, ha="center", va="top", color=INK2)
    t += line_h(BODY, 1) + 0.05
    bh = 0.36

    def two(x, tt, bold, plain):
        cv.text(x, tt + bh / 2 - 0.005, bold, fontsize=HEAD, fontweight="bold", ha="center", va="bottom")
        cv.text(x, tt + bh / 2 + 0.025, plain, fontsize=BODY, ha="center", va="top", color=INK)

    def rbox(x, tt, w_, fc, ec="none", hh=bh):
        ax.add_patch(FancyBboxPatch((x, cv.y(tt + hh)), w_, hh, boxstyle="round,pad=0,rounding_size=0.05", fc=fc,
                                    ec=ec, lw=0.8))

    rbox(lx0, t, lw_, LIGHT_BLUE)
    two(lx0 + lw_ / 2, t, "Pretrained encoder", "best eligible checkpoint of the arm")
    rbox(rx0, t, rw_, LIGHT_BLUE)
    two(rx0 + rw_ / 2, t, "Encoder, fine-tuned", "pretrained copy, or random (Scratch)")
    ax.annotate("", xy=(rx0 - 0.03, cv.y(t + bh / 2)), xytext=(lx0 + lw_ + 0.03, cv.y(t + bh / 2)),
                arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6, mutation_scale=9))
    cv.text((lx0 + lw_ + rx0) / 2, t + bh / 2 - 0.04, "copy weights", fontsize=HEAD, ha="center", va="bottom",
            fontweight="bold")
    t += bh + 0.06
    rbox(lx0, t, lw_, "#e4e4e4")
    two(lx0 + lw_ / 2, t, "Pretext head", "and optimizer state")
    ax.annotate("", xy=(lx0 + lw_ + 0.30, cv.y(t + bh / 2)), xytext=(lx0 + lw_ + 0.03, cv.y(t + bh / 2)),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.0, mutation_scale=8))
    cv.text(lx0 + lw_ + 0.35, t + bh / 2, "discarded", fontsize=BODY, va="center", color=INK2)
    rbox(rx0, t, rw_, LIGHT_ORANGE)
    two(rx0 + rw_ / 2, t, "New forecasting head", "matched initialization in all arms")
    t += bh + 0.06
    shared = cv.wrap("Shared by every arm, including Scratch: feature panel, pseudocount, $\\mu_j$ and $\\tau_j$ "
                     "(fitted on the pretraining-training participants), and the mapping of days to model time",
                     W - 0.30, BODY)
    sh = line_h(BODY, len(shared.split("\n"))) + 0.14
    rbox(0.03, t, W - 0.06, "#f3f3f3", ec="#bdbdbd", hh=sh)
    cv.text(W / 2, t + sh / 2, shared, fontsize=BODY, ha="center", va="center", linespacing=LS)
    return t + sh + 0.03


def check(cv):
    fig, r = cv.fig, cv.r
    texts = [tt for tt in cv.ax.texts if tt.get_text().strip()]
    small = [tt.get_text() for tt in texts if tt.get_fontsize() < MIN_PT and tt.get_text() != "?"]
    if small:
        raise SystemExit(f"type below {MIN_PT} pt: {small}")
    fb = fig.bbox
    boxes = []
    for tt in texts:
        bb = tt.get_window_extent(r)
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise SystemExit(f"text outside the figure: {tt.get_text()!r}")
        boxes.append((tt.get_text(), bb))
    clash = [(a[:30], b[:30]) for i, (a, ba) in enumerate(boxes) for b, bb in boxes[i + 1:] if ba.overlaps(bb)
             and a != "?" and b != "?"]
    if clash:
        raise SystemExit(f"overlapping texts: {clash}")
    print(f"  {len(texts)} texts; smallest type {min(tt.get_fontsize() for tt in texts)} pt ('?' only below "
          f"{MIN_PT}); none outside the figure; no overlaps")


def main():
    for p, h in ((MAIN, MAIN_SHA), (V17, V17_SHA)):
        if hashlib.sha256(p.read_bytes()).hexdigest() != h:
            raise SystemExit(f"input changed: {p}")
    main_text = MAIN.read_text(encoding="utf-8")
    need(main_text, "1,709 (1,536 / 173)", "932 (792 / 140)", "25 public studies in curatedMetagenomicData",
         "| Training patients per fold | 8, 16, 32, 48, 64 | 8, 16, 32, 64, 128 |",
         "| History window, days | 0 to 56 | −30 to 28 |",
         "| Target window, days | 57 onwards | 29 to 84 |", "| History visits per patient | 4 (3–4); 2–7 | 7 (4–14); 2–26 |",
         "| Target visits per patient | 9 (8–14); 1–20 | 2 (1–3); 1–26 |",
         "| Days from last history visit to targets¹ | 133.0 (119.0–147.0) | 28.0 (14.0–40.0) |",
         "| Time origin (day 0) | Study week 0³ | First transplant |",
         "three repetitions of five-fold cross-validation", "three *training seeds*",
         "a random 15% of the features of one target visit", "420 days, for HMP2 and 120 days for MSK)",
         "The encoder and the forecasting head were then trained together",
         "The encoder weights are the only weights carried from pretraining to the downstream task",
         "best eligible checkpoint", "matched initialization across all arms and Scratch")
    H.style()
    probe = Canvas(10.0)
    height = draw(probe)
    plt.close(probe.fig)
    cv = Canvas(height)
    draw(cv)
    check(cv)
    for ext in ("png", "pdf"):
        out = HERE / f"fig1_design.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        cv.fig.savefig(out, dpi=400 if ext == "png" else None)
    scale = min(1.0, HMAX / height)
    print(f"  figure {W} x {height:.2f} in; printed scale in the PDF {scale:.3f}; smallest type there "
          f"{MIN_PT * scale:.1f} pt ('?' {SMALL_Q * scale:.1f} pt)")


if __name__ == "__main__":
    sys.exit(main())
