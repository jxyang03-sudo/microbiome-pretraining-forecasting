"""Main Figures 1-7 and Supplementary Figures S1 and S2 for manuscript v51 (PNG and PDF next to this script; never
overwritten).

Researcher decisions of 2026-12-20, after a review of the figures and the abstract and approval of drafts:
- New Figure 2: learning curves. Mean patient-level CLR MSE at every training size for Scratch, forecasting
  pretraining (P2), History Mean and the stronger linear reference in each cohort (Table S5 of supplement_v48), and
  panel e, P2 with 8 training patients minus Scratch with 16 (paired6b.json, the values of Table S3).
- Figures 3 and 4 (comparisons A and B, previously Figures 2 and 3): paired differences as a percentage of the
  Scratch error at the same training size (four13.json; mean differences and intervals checked against the
  checked_v2 inputs of the previous figures), the two arm - Scratch contrasts on top and the direct difference of the
  two arms in its own strip.
- Figure 5 (linear references, previously Figure 4): unchanged except panel letters.
- Figure 6 (strata, previously Figure 5): no lines between tertiles (different patients), tertile ranges and patient
  numbers once per column, "MSK, 8 training patients per fold. Groups reflect observed outcomes." on the figure, and
  the fixed arm colors.
- Figure 7 (detection status, previously Figure 6): the table reference inside the figure removed and the fixed arm
  colors.
- Figure 1: the first box is titled "Pretraining corpus"; panel d is replaced by a note below panel a (encoder
  weights only; shared preprocessing).
- Supplementary Figures S1 and S2: the fixed arm colors (data and layout unchanged).
Fixed encoding in every figure: Scratch gray diamond; A with history blue circle; A single visit purple triangle;
B P2 orange square; B P1 aqua inverted triangle; direct two-arm differences dark gray open circles. Panel letters run
left to right, top to bottom. The categorical colors pass the dataviz palette validator (all pairs, light mode).

Values drawn are logged and compared with the logs of the previous figures (v17, v19, v35) or with the inputs of
the previous figures. Checks after drawing: smallest type, every text inside the figure, no two texts overlapping.

Run: .venvs/figures-v1/Scripts/python.exe -B make_figs_v51.py
"""
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
MS = HERE.parent
WS = MS.parent / "unified_design_v1_20261129"
BM = MS.parents[1] / "benchmarks"
SUPP = MS / "supplement_v48.md"
MAIN = MS / "manuscript_v50.md"
FOUR = BM / "unified_abc_v1_posthoc13" / "four13.json"
P6B = BM / "unified_abc_v1_posthoc6b" / "paired6b.json"
F24 = MS / "figures_v42_data" / "make_figs2to4_v42.py"
F56 = MS / "figures_v42_data" / "make_figs5to6_v42.py"
F1 = MS / "figures_v42_fig1" / "make_fig1_v42.py"
V17 = MS / "figures_v17" / "make_figures_v17.py"
S2_OLD = MS / "figures_v35_figS2" / "make_figS2_v35.py"
STRATA2 = WS / "strata_figure_20261211" / "make_strata_figure_2x2.py"
HASH = {SUPP: "1530f71f34627dd60e395e29e3016e7a51da7b329bed62bc7436d43b7cdda752",
        MAIN: "b66f473f548fd3ed8a4231a577f137451127c0237531fdeea639d45469865c2f",
        F24: None, F56: None, F1: None, S2_OLD: None, STRATA2: None, FOUR: None, P6B: None,
        V17: "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"}
LOGS = {"v17": MS / "figures_v17" / "values_log_v17.txt", "v19": MS / "figures_v19" / "values_log_v19.txt",
        "s2": MS / "figures_v35_figS2" / "values_log_figS2_v35.txt"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = load(F24, "figs2to4_v42")          # W, wrap, check, rc and the v17 helpers (C.H)
F = load(F56, "figs5to6_v42")          # fig6 (detection) and the strata script (F.STRATA)
H = C.H
W, INK, INK2, GRID = C.W, H.INK, H.INK2, H.GRID
BLUE, ORANGE, AQUA, GRAY, PURPLE, DARK = "#257de0", "#f47230", "#00b894", "#7a7a7a", "#8e44ad", "#3b3b3b"
STY = {"Scratch": (GRAY, "D", "-", 1.6), "Ah15": (BLUE, "o", "-", 1.6), "As15": (PURPLE, "^", "--", 1.4),
       "P2p": (ORANGE, "s", "-", 2.0), "P1h15": (AQUA, "v", "-.", 1.4)}
MODELS = (("M2", "HyperIMTS"), ("TPG", "t-PatchGNN"))
COHORTS = ("HMP2", "MSK")
LEVELS = H.LEVELS
LOG = []
SAVED = []


def save(fig, name):
    C.check(fig, name)
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=400 if ext == "png" else None)
        SAVED.append(out)
    plt.close(fig)


def signed(v, _=None):
    return f"{v:+.0f}".replace("-", "−") if abs(v) > 1e-9 else "0"


def series(ax, x, est, lo, hi, key, dx=0.0, ms=4.2):
    col, mk, ls, lw = STY[key]
    x = np.asarray(x) + dx
    ax.plot(x, est, color=col, ls=ls, lw=lw, zorder=3)
    if lo is not None:
        ax.errorbar(x, est, yerr=[np.asarray(est) - lo, np.asarray(hi) - est], fmt="none", ecolor=col,
                    elinewidth=max(lw * 0.7, 0.9), capsize=0, zorder=2)
    ax.plot(x, est, ls="none", marker=mk, ms=ms, mfc=col, mec="white", mew=0.7, zorder=4)


def handle(key, label):
    col, mk, ls, lw = STY[key]
    return plt.Line2D([], [], color=col, ls=ls, lw=lw, marker=mk, ms=4.5, mfc=col, mec="white"), label


def legend(fig, hs, ncol, **kw):
    fig.legend([h for h, _ in hs], [lab for _, lab in hs], ncol=ncol, frameon=False, fontsize=7.5,
               handlelength=2.4, **kw)


def note(fig, text):
    fig.text(0.01, 0.004, C.wrap(fig, text, W - 0.1, 7.0), fontsize=7.0, color=INK2, va="bottom")


# ----------------------------------------------------------------------------------------------- data
def table_s5(supp):
    sec = H.section(supp, "### Supplementary Table S5.")
    out, cohort, block = {}, None, None
    for line in sec.splitlines():
        if line.strip() in ("**HMP2**", "**MSK**"):
            cohort = line.strip("* ")
        elif line.startswith("|") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0].startswith("**"):
                block = cells[0].strip("*")
            elif cells[0] and cells[1]:
                out[(cohort, block, cells[0])] = [float(v) for v in cells[1:6]]
    if len(out) != 2 * (2 * 5 + 5):
        raise SystemExit(f"S5: {len(out)} rows")
    return out


def four13():
    d = json.loads(FOUR.read_text(encoding="utf-8"))["settings"]

    def get(c, m, line, n, a, b):
        rec = d[f"{c}_{m}"]["lines"][line][str(n)]
        x, = [x for x in rec["contrasts"] if x["first"] == a and x["second"] == b]
        return x, rec
    return d, get


def check_four13(d, get, s5):
    """four13 against the checked_v2 inputs of the previous Figures 2 and 3, and its macro MSE against Table S5."""
    n = 0
    for which, line in (("a", "A"), ("b", "B")):
        for c in COHORTS:
            for m, _ in MODELS:
                view = json.loads((H.CHECKED_DIR / f"{which}_{c}_{m}.json").read_text(encoding="utf-8"))
                for lv, rec in view["levels"].items():
                    for x in rec["contrasts"]:
                        y, r4 = get(c, m, line, lv, x["first"], x["second"])
                        for k in ("mean_difference", "relative_pct_of_scratch"):
                            if abs(y[k] - x[k]) > 1e-9:
                                raise SystemExit(f"four13 differs from checked_v2: {which} {c} {m} {lv} {k}")
                        if max(abs(p - q) for p, q in zip(y["ci95"], x["ci95"])) > 1e-9:
                            raise SystemExit(f"four13 interval differs from checked_v2: {which} {c} {m} {lv}")
                        lo, hi = y["relative_pct_ci95"]
                        if (lo > 0) != (y["ci95"][0] > 0) or (hi < 0) != (y["ci95"][1] < 0):
                            raise SystemExit(f"percent and absolute intervals classify differently: {c} {m} {lv}")
                        if r4["n_test_patients"] != rec["n_test_patients"]:
                            raise SystemExit("test patients differ")
                        n += 1
    if n != 120:
        raise SystemExit(f"{n} contrasts checked")
    for c in COHORTS:
        for m, name in MODELS:
            for k, lv in enumerate(LEVELS[c]):
                mm = d[f"{c}_{m}"]["lines"]["B"][str(lv)]["macro_mse"]
                for arm, row in (("Scratch", "Scratch"), ("P2p", "B: P2")):
                    if round(mm[arm][0], 3) != s5[(c, name, row)][k]:
                        raise SystemExit(f"S5 {c} {name} {row} {lv} differs from four13")
    LOG.append("four13: 120 contrasts equal to checked_v2 (difference, interval, percentage); percent and absolute "
               "intervals classify alike; Scratch and P2 means equal Table S5 at every size")


def p2_8_vs_scratch_16(supp):
    d = json.loads(P6B.read_text(encoding="utf-8"))["equivalence"]
    t = H.rows(H.section(supp, "### Supplementary Table S3."))
    out = {}
    for c in COHORTS:
        for m, name in MODELS:
            r, = [r for r in d[c][m] if r["arm"] == "P2p" and r["arm_level"] == 8 and r["scratch_level"] == 16]
            v = (100 * r["relative_difference"], *(100 * x for x in r["relative_difference_ci95"]))
            row, = [r for r in t if r[:5] == [c, name, "B: P2", "8", "16"]]
            printed = H.ci(row[6])
            if any(abs(a - b) > 0.051 for a, b in zip(v, printed)):
                raise SystemExit(f"P2 8 vs Scratch 16 differs from Table S3: {c} {name} {v} {printed}")
            out[(c, m)] = v
    return out


# ------------------------------------------------------------------------------- Figure 2: learning curves
def fig2(s5, e):
    ref = {"HMP2": "Linear mixed-effects model", "MSK": "Pooled ridge regression"}
    height = 6.0
    with C.rc():
        fig = plt.figure(figsize=(W, height))
        gs = fig.add_gridspec(4, 2, height_ratios=[1, 1, 0.01, 0.62], hspace=0.62, wspace=0.28,
                              left=0.13, right=0.98, top=0.84, bottom=0.145)
        firsts = {}
        for i, (m, name) in enumerate(MODELS):
            for j, c in enumerate(COHORTS):
                ax = fig.add_subplot(gs[i, j], sharey=firsts.get(c))
                firsts.setdefault(c, ax)
                x = np.log2(LEVELS[c])
                hm = s5[(c, "References", "History Mean")]
                if len(set(hm)) != 1:
                    raise SystemExit("History Mean depends on the training size")
                ax.axhline(hm[0], color=DARK, ls=":", lw=1.3, zorder=2)
                ax.annotate(f"{hm[0]:.3f}", (x[-1], hm[0]), xytext=(0, -3), textcoords="offset points", ha="right",
                            va="top", fontsize=7.0, color=INK2)
                lin = s5[(c, "References", ref[c])]
                ax.plot(x, lin, color=DARK, ls="--", lw=1.2, zorder=2)
                ax.plot(x, lin, ls="none", marker="x", ms=4, mec=DARK, mew=1.0, zorder=3)
                series(ax, x, s5[(c, name, "Scratch")], None, None, "Scratch")
                series(ax, x, s5[(c, name, "B: P2")], None, None, "P2p")
                LOG.append(f"fig2 {c} {name}: Scratch {s5[(c, name, 'Scratch')]}; P2 {s5[(c, name, 'B: P2')]}; "
                           f"{ref[c]} {lin}; History Mean {hm[0]}")
                ax.set_xticks(x, [str(v) for v in LEVELS[c]])
                H.tidy(ax)
                ax.set_title(f"{'abcd'[2 * i + j]}   {c} · {name}", fontsize=7.5, loc="left")
                if i == 1:
                    ax.set_xlabel(H.XLABEL)
                if j == 0:
                    ax.set_ylabel("Mean patient-level\nCLR MSE")
        pos = gs[3, :].get_position(fig)
        left = 0.26
        ax = fig.add_axes((left, pos.y0, 0.98 - left, pos.height))
        rows = [(c, m, name) for c in COHORTS for m, name in MODELS]
        for k, (c, m, name) in enumerate(rows):
            est, lo, hi = e[(c, m)]
            y = len(rows) - 1 - k
            ax.errorbar([est], [y], xerr=[[est - lo], [hi - est]], fmt="none", ecolor=ORANGE, elinewidth=1.4,
                        capsize=0)
            ax.plot([est], [y], ls="none", marker="s", ms=4.6, mfc=ORANGE, mec="white", mew=0.7)
            LOG.append(f"fig2 e {c} {name}: {est:+.3f} ({lo:+.3f}, {hi:+.3f})")
        ax.axvline(0, color=INK2, lw=0.9)
        ax.set_yticks(range(len(rows)), [f"{c} · {name}" for c, _, name in rows][::-1])
        ax.set_xlim(-4.5, 2.5)
        ax.xaxis.set_major_formatter(FuncFormatter(signed))
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.set_xlabel("Difference, % of the Scratch error with 16 training patients")
        ax.set_title("e   P2 with 8 training patients minus Scratch with 16, paired by test patient", fontsize=7.5,
                     loc="left", x=-(left - 0.13) / (0.98 - left))
        legend(fig, [handle("P2p", "Forecasting pretraining (P2)"), handle("Scratch", "Scratch"),
                     (plt.Line2D([], [], color=DARK, ls="--", lw=1.2, marker="x", ms=4, mec=DARK),
                      "Stronger linear reference (HMP2: mixed-effects model; MSK: pooled ridge)"),
                     (plt.Line2D([], [], color=DARK, ls=":", lw=1.3), "History Mean (value printed at the right)")],
               1, loc="upper left", bbox_to_anchor=(0.10, 0.998))
        note(fig, "a–d: means over test patients of patient-level CLR MSE (descriptive; lower is better; vertical axes "
                  "differ between cohorts); lines connect the training sizes evaluated. e: 95% patient-bootstrap "
                  "intervals. Training counts exclude the validation patients of each fold.")
        save(fig, "fig2_learning_curves")


# ---------------------------------------------------------- Figures 3 and 4: comparisons A and B, % of Scratch
def fig_pct(get, which):
    if which == "A":
        line, a1, a2, name = "A", "Ah15", "As15", "fig3_comparison_A_pct"
        labels = ("A: with history − Scratch", "A: single visit − Scratch", "With history − single visit (direct)")
    else:
        line, a1, a2, name = "B", "P2p", "P1h15", "fig4_comparison_B_pct"
        labels = ("Forecasting (P2) − Scratch", "Masked reconstruction (P1) − Scratch", "P2 − P1 (direct)")
    height = 5.75
    with C.rc():
        fig = plt.figure(figsize=(W, height))
        gs = fig.add_gridspec(5, 2, height_ratios=[1.0, 0.55, 0.30, 1.0, 0.55], hspace=0.12, wspace=0.12,
                              left=0.12, right=0.985, top=0.865, bottom=0.18)
        tops, bots = [], []
        for i, (m, mname) in enumerate(MODELS):
            for j, c in enumerate(COHORTS):
                at = fig.add_subplot(gs[3 * i, j], sharey=tops[0] if tops else None)
                ab = fig.add_subplot(gs[3 * i + 1, j], sharex=at, sharey=bots[0] if bots else None)
                tops.append(at)
                bots.append(ab)
                x = np.log2(LEVELS[c])
                ns = set()
                for key, dx in ((a1, -0.06), (a2, 0.06)):
                    v = []
                    for n in LEVELS[c]:
                        y, rec = get(c, m, line, n, key, "Scratch")
                        v.append((y["relative_pct_of_scratch"], *y["relative_pct_ci95"]))
                        ns.add(rec["n_test_patients"])
                    v = np.array(v)
                    series(at, x, v[:, 0], v[:, 1], v[:, 2], key, dx=dx)
                    LOG.append(f"fig{3 if which == 'A' else 4} {c} {mname} {key}-Scratch %: "
                               + "; ".join(f"{a:+.3f} ({b:+.3f}, {cc:+.3f})" for a, b, cc in v))
                d = np.array([(y["relative_pct_of_scratch"], *y["relative_pct_ci95"])
                              for y, _ in (get(c, m, line, n, a1, a2) for n in LEVELS[c])])
                ab.errorbar(x, d[:, 0], yerr=[d[:, 0] - d[:, 1], d[:, 2] - d[:, 0]], fmt="none", ecolor=DARK,
                            elinewidth=1.0, capsize=1.8, capthick=1.0, zorder=3)
                ab.plot(x, d[:, 0], ls="none", marker="o", ms=2.8, mfc="white", mec=DARK, mew=0.9, zorder=4)
                LOG.append(f"fig{3 if which == 'A' else 4} {c} {mname} {a1}-{a2} %: "
                           + "; ".join(f"{a:+.3f} ({b:+.3f}, {cc:+.3f})" for a, b, cc in d))
                for ax in (at, ab):
                    ax.axhline(0, color=INK2, lw=0.9, zorder=1)
                    H.tidy(ax)
                    ax.yaxis.set_major_formatter(FuncFormatter(signed))
                plt.setp(at.get_xticklabels(), visible=False)
                at.tick_params(axis="x", length=0)
                ab.set_xticks(x, [str(v) for v in LEVELS[c]])
                at.set_title(f"{'abcd'[2 * i + j]}   {c} · {mname}  (test n = {'/'.join(map(str, sorted(ns)))})",
                             fontsize=7.5, loc="left")
                if i == 1:
                    ab.set_xlabel(H.XLABEL)
                if j == 0:
                    at.set_ylabel("% of Scratch")
                    ab.set_ylabel("Direct")
                else:
                    plt.setp(at.get_yticklabels(), visible=False)
                    plt.setp(ab.get_yticklabels(), visible=False)
        legend(fig, [handle(a1, labels[0]), handle(a2, labels[1]),
                     (plt.Line2D([], [], color=DARK, ls="none", marker="o", ms=3.6, mfc="white", mec=DARK, mew=0.9),
                      labels[2])], 2, loc="upper center", bbox_to_anchor=(0.5, 0.998), columnspacing=1.4)
        note(fig, "Paired differences in patient-level CLR MSE as a percentage of the Scratch error at the same "
                  "training size; the lower strip of each panel shows the direct difference of the two pretrained "
                  "arms on the same scale. Below zero: the first-named arm has the lower error. Bars: 95% "
                  "patient-bootstrap intervals. Exploratory comparison.")
        save(fig, name)


# --------------------------------------------------------------- Figure 5: linear references (letters added)
def fig5(supp):
    src = inspect.getsource(C.fig_linear)
    for old, new in (('ax.set_title(wrap(fig, f"{c} · {m} vs. {short}"',
                      'ax.set_title(wrap(fig, f"{\'abcd\'[2 * i + j]}   {c} · {m} vs. {short}"'),
                     ('save(fig, "fig4_linear_references")', 'SAVE(fig, "fig5_linear_references")')):
        if src.count(old) != 1:
            raise SystemExit(f"Figure 5 source: {old!r} not found once")
        src = src.replace(old, new)
    ns = dict(C.__dict__)
    ns["SAVE"] = save
    start = len(C.LOG)
    exec(compile(src, "fig5_linear", "exec"), ns)
    ns["fig_linear"](supp)
    got = C.LOG[start:]
    old = set(LOGS["v17"].read_text(encoding="utf-8").splitlines())
    if len(got) != 16 or any(g not in old for g in got):
        raise SystemExit("Figure 5 values differ from values_log_v17.txt")
    LOG.extend(f"fig5 {g}" for g in got)


# ---------------------------------------------------------------------------- Figure 6: strata, MSK, 8 patients
def fig6():
    S = load(F.STRATA, "strata_v3")
    if sha(F.STRATA) != F.HASH[F.STRATA]:
        raise SystemExit("strata script changed")
    S.SRC["v1"], S.SRC["v3"] = S.load(*S.V1), S.load(*S.V3)
    style = {"P2p - Scratch": ("P2 − Scratch", ORANGE, "s", ORANGE),
             "P2p - history_mean": ("P2 − History Mean", DARK, "D", DARK),
             "Ah15 - As15": ("With history − single visit (direct)", DARK, "o", "white"),
             "As15 - Scratch": ("Single visit − Scratch", PURPLE, "^", PURPLE)}
    height = 5.75
    with C.rc():
        fig = plt.figure(figsize=(W, height), layout="constrained")
        head, *rows = fig.subfigures(3, 1, height_ratios=(0.07, 1, 1.12))
        head.text(0.01, 0.5, "MSK, 8 training patients per fold. Groups reflect observed outcomes.", fontsize=7.5,
                  ha="left", va="center", color=INK)
        letters = iter("abcd")
        for r, ((row_title, series_), sub) in enumerate(zip(S.ROWS, rows)):
            axes = sub.subplots(1, 2, sharey=True)
            sub.suptitle(row_title, x=0.01, ha="left", fontsize=8.0, fontweight="bold")
            for ax, (model, title) in zip(axes, S.MODELS):
                ax.axhline(0, color=INK2, lw=0.9, zorder=1)
                bounds = None
                for (src, key, *_), dx in zip(series_, S.OFFSETS):
                    lab, col, mk, mfc = style[key]
                    vals, strata = S.values(src, model, key)
                    desc = [(g["min"], g["max"], g["patients"]) for g in strata]
                    if bounds is None:
                        bounds = desc
                    elif desc != bounds:
                        raise SystemExit("strata differ between sources")
                    x = np.arange(len(vals)) + dx
                    ax.vlines(x, vals[:, 1], vals[:, 2], colors=col, lw=1.2, zorder=2)
                    ax.plot(x, vals[:, 0], ls="none", marker=mk, ms=3.6, mfc=mfc, mec=col if mfc == "white" else "white",
                            mew=0.9 if mfc == "white" else 0.5, zorder=4)
                    LOG.append(f"fig5 {model} {key}: " + "; ".join(f"{a:+.4f} ({b:+.4f}, {c:+.4f})" for a, b, c in vals))
                names = ["Low", "Middle", "High"]
                ticks = (names if r == 0 else
                         [f"{names[i]}\n{lo:.3f}–{hi:.3f}\n(n = {n})" for i, (lo, hi, n) in enumerate(bounds)])
                ax.set_xticks(np.arange(len(bounds)), ticks)
                ax.set_xlim(-0.4, len(bounds) - 0.6)
                ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
                ax.set_axisbelow(True)
                for s_ in ("top", "right"):
                    ax.spines[s_].set_visible(False)
                ax.set_title(f"{next(letters)}   {title}", fontsize=7.5, loc="left", color=INK)
            axes[0].set_ylabel("Paired difference in CLR MSE")
            hs = []
            for _, key, *_ in series_:
                lab, col, mk, mfc = style[key]
                hs.append((plt.Line2D([], [], color=col, ls="none", marker=mk, ms=4.5, mfc=mfc,
                                      mec=col if mfc == "white" else "white"), lab))
            axes[0].legend([h for h, _ in hs], [lab for _, lab in hs], loc="lower left", frameon=False, fontsize=7.0)
        rows[-1].supxlabel(C.wrap(fig, "Compositional change from the last history visit to the target visits "
                                  "(Bray–Curtis tertile)",
                                  W - 0.2, 7.5), fontsize=7.5)
        save(fig, "fig6_strata_MSK_8")
    ref = F.fig5_reference(S)
    got = [g for g in LOG if g.startswith("fig5 ") and not g.startswith("fig5 linear")]
    if got != ref:
        raise SystemExit("Figure 6 values differ from the old loader")
    for k, g in enumerate(LOG):
        if g in got:
            LOG[k] = "fig6 " + g[5:]


# ------------------------------------------------------------------------ Figure 7: detection status (S13)
def fig7(supp):
    src = inspect.getsource(F.fig6)
    for old, new in (('"per fold; the four classes add up to All cells. Bars: 95% patient-bootstrap intervals "\n'
                      '                      "(Table S13).", C.W - 0.1, 7.0)',
                      '"per fold; the four classes add up to All cells. Bars: 95% patient-bootstrap intervals.", '
                      'C.W - 0.1, 7.0)'),
                     ('("Single visit − Scratch", "A", v.AQUA, "^")', '("Single visit − Scratch", "A", PURPLE, "^")'),
                     ('C.save(fig, "fig6_detection_status")', 'SAVE(fig, "fig7_detection_status")')):
        if src.count(old) != 1:
            raise SystemExit(f"Figure 7 source: {old[:50]!r} not found once")
        src = src.replace(old, new)
    ns = dict(F.__dict__)
    ns.update(SAVE=save, PURPLE=PURPLE)
    start = len(F.LOG)
    exec(compile(src, "fig7_detection", "exec"), ns)
    ns["fig6"](supp)
    got = F.LOG[start:]
    old = set(LOGS["v19"].read_text(encoding="utf-8").splitlines())
    if len(got) != 20 or any(g not in old for g in got):
        raise SystemExit("Figure 7 values differ from values_log_v19.txt")
    LOG.extend(f"fig7 {g}" for g in got)


# ------------------------------------------------------------------------------ Figure 1: study design
def fig1(main_text):
    G = load(F1, "fig1_v42")
    src = inspect.getsource(G.draw)
    start = src.index("    # ------------------------------------------------------------------ d: what pretraining")
    end = src.index("    return t + sh + 0.03\n") + len("    return t + sh + 0.03\n")
    src = src[:start] + "    return t - 0.13\n" + src[end:]
    note_code = '''    t = ts + 0.20
    note_a = cv.wrap("Only the encoder weights, from the best eligible checkpoint of an arm, are copied to the "
                     "downstream model; the pretext head and the optimizer state are discarded, and the new "
                     "forecasting head has matched initialization in all arms. Shared by every arm, including "
                     "Scratch: feature panel, pseudocount, $\\\\mu_j$ and $\\\\tau_j$ (fitted on the "
                     "pretraining-training participants), and the mapping of days to model time.", W - 0.26, BODY)
    sh = line_h(BODY, len(note_a.split("\\n"))) + 0.14
    ax.add_patch(FancyBboxPatch((0.03, cv.y(t + sh)), W - 0.06, sh, boxstyle="round,pad=0,rounding_size=0.05",
                                fc="#f3f3f3", ec="#bdbdbd", lw=0.8))
    cv.text(0.13, t + sh / 2, note_a, fontsize=BODY, ha="left", va="center", linespacing=LS)
    t += sh + 0.18
'''
    for old, new in (('("Pretraining data", "HMP2: 1,709', '("Pretraining corpus", "HMP2: 1,709'),
                     ("    t = ts + 0.20\n", note_code)):
        if src.count(old) != 1:
            raise SystemExit(f"Figure 1 source: {old[:40]!r} not found once")
        src = src.replace(old, new)
    ns = dict(G.__dict__)
    exec(compile(src, "fig1_v51", "exec"), ns)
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
    cv = G.Canvas(height)
    ns["draw"](cv)
    G.check(cv)
    for ext in ("png", "pdf"):
        out = HERE / f"fig1_design.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        cv.fig.savefig(out, dpi=400 if ext == "png" else None)
        SAVED.append(out)
    plt.close(cv.fig)
    LOG.append(f"fig1: {W} x {height:.2f} in; printed scale in the PDF {min(1.0, G.HMAX / height):.3f}")


# ------------------------------------------------------------------- Supplementary Figures S1 and S2: colors
def fig_s1():
    M = load(STRATA2, "strata_2x2_v4")
    M.HERE, M.NAME = HERE, "figS1_strata_absolute"
    M.STYLE = {"P2p": ("Forecasting pretraining (P2)", ORANGE, "s", "-", 2.0, False),
               "Ah15": ("Pretraining with history", BLUE, "o", "-", 2.0, False),
               "As15": ("Single-visit pretraining", PURPLE, "^", "--", 1.6, True),
               "Scratch": ("Scratch", GRAY, "D", "-", 1.6, False),
               "history_mean": ("History Mean", DARK, "P", ":", 1.3, False),
               "pooled_ridge": ("Pooled ridge regression (top row only)", "#9a9a9a", "x", "--", 1.3, False)}
    M.main()
    for ext in ("png", "svg", "pdf"):
        SAVED.append(HERE / f"{M.NAME}.{ext}")
    plt.close("all")
    LOG.append("figS1: make_strata_figure_2x2.py (strata7_v3.json, hash-checked by that script) with the fixed "
               "arm colors")


def fig_s2(supp):
    H2 = load(V17, "figures_v17_for_s2")
    old_src = S2_OLD.read_text(encoding="utf-8")
    for s in ('H.ARMS["A: single visit"] = ("A: single visit", H.GRAY, "^", ":")', '"### Supplementary Table S3."',
              'order = ("B: P2", "B: P1", "A: with history", "A: single visit")'):
        if s not in old_src:
            raise SystemExit(f"S2 source changed: {s}")
    H2.HERE = HERE
    H2.style()
    H2.ARMS["A: single visit"] = ("A: single visit", PURPLE, "^", "--")
    t = H2.rows(H2.section(supp, "### Supplementary Table S3."))
    if len(t) != 240:
        raise SystemExit(f"S3: {len(t)} rows")
    order = ("B: P2", "B: P1", "A: with history", "A: single visit")
    offs = (-0.15, -0.05, 0.05, 0.15)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
    for j, c in enumerate(H2.COHORTS):
        lv = H2.LEVELS[c]
        x = np.arange(len(lv) - 1, dtype=float)
        for i, m in enumerate(H2.MODELS):
            ax = axes[i, j]
            ax.axhline(0, color=H2.INK2, lw=0.9, zorder=1)
            for arm, dx in zip(order, offs):
                pts = []
                for a, b in zip(lv[:-1], lv[1:]):
                    r, = [r for r in t if r[:5] == [c, m, arm, str(a), str(b)]]
                    pts.append(H2.ci(r[6]))
                p = np.array(pts)
                lab, col, mk, ls = H2.ARMS[arm]
                H2.dodge_plot(ax, x + dx, p[:, 0], p[:, 1], p[:, 2], col, mk, ls)
                H2.LOG.append(f"next size {c} {m} {arm}: " + ", ".join(f"{v[0]:+.1f}" for v in pts))
            ax.set_xticks(x, [f"{a} vs. {b}" for a, b in zip(lv[:-1], lv[1:])])
            H2.tidy(ax)
            ax.set_title(f"{c} · {m}", fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel("Training patients per fold: pretrained arm vs. Scratch")
            if j == 0:
                ax.set_ylabel("Difference, % of Scratch error\nat the larger training size")
    hs = [plt.Line2D([], [], color=H2.ARMS[a][1], ls=H2.ARMS[a][3], marker=H2.ARMS[a][2], ms=5, mfc=H2.ARMS[a][1],
                     mec="white") for a in order]
    fig.legend(hs, [H2.ARMS[a][0] for a in order], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.995), fontsize=8)
    H2.note(fig, "Pretrained arm at one training size minus Scratch at the next larger training size, same test "
            "patients. Below zero: the pretrained arm has the lower error. Bars: 95% patient-bootstrap intervals.")
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    H2.save(fig, "figS2_next_training_size")
    SAVED.extend(HERE / f"figS2_next_training_size.{e}" for e in ("png", "pdf"))
    old = LOGS["s2"].read_text(encoding="utf-8").splitlines()
    got = [g for g in H2.LOG if g.startswith("next size")]
    if sorted(got) != sorted(g for g in old if g.startswith("next size")):
        raise SystemExit("Supplementary Figure S2 values differ from values_log_figS2_v35.txt")
    LOG.append(f"figS2: {len(got)} series equal to figures_v35_figS2/values_log_figS2_v35.txt")


def main():
    for p, h in HASH.items():
        HASH[p] = sha(p)
        if h is not None and HASH[p] != h:
            raise SystemExit(f"input changed: {p}")
    if sha(F.STRATA) != F.HASH[F.STRATA]:
        raise SystemExit("strata script changed")
    H.style()
    supp = SUPP.read_text(encoding="utf-8")
    s5 = table_s5(supp)
    d, get = four13()
    check_four13(d, get, s5)
    fig1(MAIN.read_text(encoding="utf-8"))
    fig2(s5, p2_8_vs_scratch_16(supp))
    fig_pct(get, "A")
    fig_pct(get, "B")
    fig5(supp)
    fig6()
    fig7(supp)
    fig_s1()
    fig_s2(supp)
    out = HERE / "values_log_figs_v51.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    out.write_text("\n".join(LOG) + "\n", encoding="utf-8", newline="\n")
    lines = [f"{h}  {p.relative_to(MS.parents[1]).as_posix()}" for p, h in HASH.items()]
    lines += [f"{sha(p)}  {p.relative_to(MS.parents[1]).as_posix()}" for p in SAVED + [out]]
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(SAVED)} files written; {len(LOG)} log lines")


if __name__ == "__main__":
    sys.exit(main())
