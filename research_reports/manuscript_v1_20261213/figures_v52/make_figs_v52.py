"""Figures 1 and 7, redrawn so that both print at full size (no scaling in the PDF) and so that Figure 1 uses no
arm color. Researcher decision (2026-12-20), after a review of figure-design advice:
- Figure 1: neutral grays only (blue and orange mean arms in Figures 2-7); observed input mid gray, cells to be
  predicted and the downstream targets dark gray, no "?" glyph (it was the only type below 7 pt); workflow boxes
  white. Shorter wording in places so that the figure is at most 7.30 in tall (0.955 of the text height, the cap of
  the LaTeX converter): panel b title on one line, shorter row descriptions, shorter note under panel a. Content and
  numbers unchanged (checked against manuscript_v51 by the same need() phrases as figures_v51).
- Figure 7: the same drawing and values as figures_v51, with panel b and the four panels of c slightly lower, so that
  the figure is 7.28 in tall.
All other figures stay in figures_v51. Uses make_figs_v51.py (hash-checked) for the helpers, the inputs and the
checks. Never overwrites.
"""
import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
V51 = MS / "figures_v51" / "make_figs_v51.py"
V51_SHA = None  # recorded below
MAIN = MS / "manuscript_v51.md"
MAIN_SHA = "dc3cf105279ee5b0274f9e39c2d14d467d7bdbbd52e05f0fbad174d4ce6508f3"
HMAX = 7.30                                   # 0.955 x text height (7.645 in) of the sn-jnl layout
OBS, PRED, BOX = "#c6c6c6", "#4d4d4d", "#ffffff"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


V = load(V51, "figs_v51")
V.HERE = HERE                                 # save() writes here
plt = V.plt


def patch(src, pairs, what):
    for old, new in pairs:
        if src.count(old) != 1:
            raise SystemExit(f"{what}: {old[:60]!r} found {src.count(old)} times")
        src = src.replace(old, new)
    return src


def fig1(main_text):
    G = V.load(V.F1, "fig1_v42")
    src = inspect.getsource(G.draw)
    start = src.index("    # ------------------------------------------------------------------ d: what pretraining")
    end = src.index("    return t + sh + 0.03\n") + len("    return t + sh + 0.03\n")
    src = src[:start] + "    return t - 0.13\n" + src[end:]
    note_code = '''    t = ts + 0.20
    note_a = cv.wrap("Copied to the downstream model: encoder weights only, from the best eligible checkpoint of the "
                     "arm (pretext head and optimizer state discarded); the new forecasting head has the same "
                     "initialization in every arm. Shared by every arm, including Scratch: feature panel, "
                     "pseudocount, $\\\\mu_j$ and $\\\\tau_j$ (fitted on the pretraining-training participants) and the "
                     "mapping of days to model time.", W - 0.26, BODY)
    sh = line_h(BODY, len(note_a.split("\\n"))) + 0.12
    ax.add_patch(FancyBboxPatch((0.03, cv.y(t + sh)), W - 0.06, sh, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#f3f3f3", ec="#bdbdbd", lw=0.8))
    cv.text(0.13, t + sh / 2, note_a, fontsize=BODY, ha="left", va="center", linespacing=LS)
    t += sh + 0.14
'''
    src = patch(src, (
        ('("Pretraining data", "HMP2: 1,709', '("Pretraining corpus", "HMP2: 1,709'),
        ("    t = ts + 0.20\n", note_code),
        ('"MSK: 932 other participants of the same cohort", "#eef5fd"),', '"MSK: 932 other participants of the same cohort", BOX),'),
        ('"B, same history: P2 forecasting vs. P1 masked reconstruction", "#eef5fd"),',
         '"B, same history: P2 forecasting vs. P1 masked reconstruction", BOX),'),
        ('"Encoder + new forecasting head, fine-tuned jointly\\n\\n"', '"Encoder + new head, trained jointly\\n\\n"'),
        ('               "#fdf1ea"),', '               BOX),'),
        ('"References: History Mean, Last Observation, linear models", "#f3f3f3"))',
         '"References: History Mean, Last Observation, linear models", BOX))'),
        ('"Inputs and targets of one pretraining example (one person; columns are visits, cells are "\n'
         '                      "features)"', '"Inputs and targets of one pretraining example (columns: visits; cells: features)"'),
        ('"the target visit alone, 15% of its features hidden, at its original time"',
         '"the target visit alone (15% hidden), at its own time"'),
        ('"visits up to a cut-off + the target visit with 15% of its features hidden"',
         '"visits up to a cut-off + the target visit, 15% hidden"'),
        ('"visits up to a cut-off; all features of the target visit are predicted"',
         '"visits up to a cut-off; the whole target visit is predicted"'),
        ('                    ax.add_patch(Rectangle((x0, yy), cw, ch, fc=ORANGE, ec="white", lw=0.6))\n'
         '                    ax.text(x0 + cw / 2, yy + ch / 2, "?", fontsize=SMALL_Q, ha="center", va="center",\n'
         '                            color="white", fontweight="bold")\n',
         '                    ax.add_patch(Rectangle((x0, yy), cw, ch, fc=PRED, ec="white", lw=0.6))\n'),
        ('ax.add_patch(Rectangle((x0, yy), cw, ch, fc=LIGHT_BLUE, ec="white", lw=0.6))',
         'ax.add_patch(Rectangle((x0, yy), cw, ch, fc=OBS, ec="white", lw=0.6))'),
        ('(("#9dc8f7", "white", "-", "Observed input"),', '((OBS, "white", "-", "Observed input"),'),
        ('(ORANGE, "white", "-", "Hidden; predicted and supervised"),', '(PRED, "white", "-", "Hidden; predicted and supervised"),'),
        ('sx(cut) - sx(lo), bar_h, fc=LIGHT_BLUE, ec="none"))', 'sx(cut) - sx(lo), bar_h, fc=OBS, ec="none"))'),
        ('sx(end) - sx(cut), bar_h, fc=LIGHT_ORANGE, ec="none"))', 'sx(end) - sx(cut), bar_h, fc=PRED, ec="none"))'),
        ('"targets", fontsize=BODY, ha="center", va="center")', '"targets", fontsize=BODY, ha="center", va="center", color="white")'),
    ), "Figure 1 source")
    for bad in ("LIGHT_BLUE", "LIGHT_ORANGE", "ORANGE", "BLUE", "SMALL_Q", "#eef5fd", "#fdf1ea", "#9dc8f7"):
        if bad in src:
            raise SystemExit(f"Figure 1: {bad} still used")
    ns = dict(G.__dict__)
    ns.update(OBS=OBS, PRED=PRED, BOX=BOX)
    exec(compile(src, "fig1_v52", "exec"), ns)
    G.need(main_text, "1709 (1536 / 173)",
           "932 (792 / 140)", "25 public studies in curatedMetagenomicData",
           "| Training patients per fold | 8, 16, 32, 48, 64 | 8, 16, 32, 64, 128 |",
           "| History window, days | 0 to 56 | −30 to 28 |", "| Target window, days | 57 onwards | 29 to 84 |",
           "| History visits per patient | 4 (3–4); 2–7 | 7 (4–14); 2–26 |",
           "| Target visits per patient | 9 (8–14); 1–20 | 2 (1–3); 1–26 |",
           "| Days from last history visit to targets¹ | 133.0 (119.0–147.0) | 28.0 (14.0–40.0) |",
           "| Time origin (day 0) | Study week 0³ | First transplant |", "three *training seeds*",
           "a random 15% of the features of one target visit", "The encoder and the forecasting head were then trained together",
           "The encoder weights are the only weights carried from pretraining to the downstream task",
           "best eligible checkpoint", "Scratch and all pretrained arms used the same head initialization",
           "half the smallest strictly positive component across the pretraining-training profiles",
           "were applied unchanged to pretraining-validation and downstream data, for every arm including Scratch")
    probe = G.Canvas(10.0)
    height = ns["draw"](probe)
    plt.close(probe.fig)
    if height > HMAX:
        raise SystemExit(f"Figure 1 is {height:.3f} in tall; at most {HMAX} in prints at full size")
    cv = G.Canvas(height)
    ns["draw"](cv)
    G.check(cv)
    texts = [tt for tt in cv.ax.texts if tt.get_text().strip()]
    if min(tt.get_fontsize() for tt in texts) < 7.0:
        raise SystemExit("Figure 1: type below 7 pt")
    for ext in ("png", "pdf"):
        out = HERE / f"fig1_design.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        cv.fig.savefig(out, dpi=400 if ext == "png" else None)
        V.SAVED.append(out)
    plt.close(cv.fig)
    V.LOG.append(f"fig1: {V.W} x {height:.2f} in; printed at full size (cap {HMAX} in); smallest type 7.0 pt")


def fig7(supp):
    src = inspect.getsource(V.F.fig6)
    src = patch(src, (
        ('"per fold; the four classes add up to All cells. Bars: 95% patient-bootstrap intervals "\n'
         '                      "(Table S13).", C.W - 0.1, 7.0)',
         '"per fold; the four classes add up to All cells. Bars: 95% patient-bootstrap intervals.", C.W - 0.1, 7.0)'),
        ('("Single visit − Scratch", "A", v.AQUA, "^")', '("Single visit − Scratch", "A", PURPLE, "^")'),
        ('C.save(fig, "fig6_detection_status")', 'SAVE(fig, "fig7_detection_status")'),
        ("def fig6(supp, height=7.55):", "def fig6(supp, height=7.28):"),
        ("        ax = axes_at(top, 0.95)\n", "        ax = axes_at(top, 0.90)\n"),
        ("        top += 0.95 + 0.42 + 0.20\n", "        top += 0.90 + 0.42 + 0.20\n"),
        ("        ph, pg = 0.50, 0.24\n", "        ph, pg = 0.46, 0.22\n"),
    ), "Figure 7 source")
    ns = dict(V.F.__dict__)
    ns.update(SAVE=V.save, PURPLE=V.PURPLE)
    start = len(V.F.LOG)
    exec(compile(src, "fig7_detection_v52", "exec"), ns)
    ns["fig6"](supp)
    got = V.F.LOG[start:]
    old = set(V.LOGS["v19"].read_text(encoding="utf-8").splitlines())
    if len(got) != 20 or any(g not in old for g in got):
        raise SystemExit("Figure 7 values differ from values_log_v19.txt")
    V.LOG.extend(f"fig7 {g}" for g in got)
    V.LOG.append(f"fig7: {V.W} x 7.28 in; printed at full size (cap {HMAX} in)")


def main():
    if sha(MAIN) != MAIN_SHA:
        raise SystemExit("manuscript_v51.md changed")
    for p, h in V.HASH.items():
        V.HASH[p] = sha(p)
        if h is not None and V.HASH[p] != h:
            raise SystemExit(f"input changed: {p}")
    V.H.style()
    fig1(MAIN.read_text(encoding="utf-8"))
    fig7(V.SUPP.read_text(encoding="utf-8"))
    out = HERE / "values_log_figs_v52.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    lines = [f"{sha(V51)}  {rel(V51)}", f"{MAIN_SHA}  {rel(MAIN)}"]
    lines += [f"{h}  {rel(p)}" for p, h in V.HASH.items()]
    lines += [f"{sha(p)}  {rel(p)}" for p in V.SAVED + [out]]
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(V.SAVED)} files written; {len(V.LOG)} log lines")


if __name__ == "__main__":
    sys.exit(main())
