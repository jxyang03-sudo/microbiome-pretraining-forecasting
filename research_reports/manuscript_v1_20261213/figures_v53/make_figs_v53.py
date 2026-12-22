"""All main and supplementary figures in one muted (Morandi-style) palette. Researcher decision (2026-12-20): every
figure uses the same palette, muted colors, installed tools allowed. Drawings, layouts and values are those of
figures_v52 (Figures 1 and 7), figures_v51 (Figures 2-6, S1, S2) and the older scripts of S3-S8; only colors change,
plus two consistency edits: the "?" glyph is removed from the hidden cells of S8 (as in Figure 1 since figures_v52),
and every PDF embeds TrueType fonts (pdf.fonttype 42; S6-S8 used Type 3 before).

Palette (validated with the dataviz validate_palette.js, node v26.15.1, light mode, all pairs: chroma >= 0.10,
CVD Delta E >= 9.7, normal-vision Delta E >= 16.2, contrast >= 3:1 on white):
  A with history  #496eab (dusty blue)      B P2  #ab663e (terracotta)
  B P1            #32a188 (celadon)         A single visit  #7a3b67 (mauve)
  Scratch         #36322e (warm charcoal)
Neutrals are warm grays: references and direct differences #7d766f, pooled ridge #a39c94, models not carried
forward in S3 #8f877d, text #1f1c19, axes #66615b, grid #e8e4de. Detection classes (Figure 7): one sand hue, light to
dark #efe7db / #cfbea5 / #aa916b / #7b613a. Schematics (Figure 1, S5, S6, S7, S8) use two colors kept apart from the
arm colors: observed input, observed cells and history in light gray-blue #c1cfe2 (S5 history visits #6a82a1), cells
to be predicted and targets in ochre #9c7a42. Architecture diagrams (S6, S7) also use light tints of the blue and
terracotta.

How: every figure is drawn by its original function; just before saving, every artist color is mapped from the old
palette to the new one (RECOLOR), and the run fails if any chromatic color outside the new palette remains. The S4
color scale is rebuilt from the new blue and terracotta. S5 (sampling timelines; its patient-level input stays on the
cluster) is recolored by recolor_s5_v53.py in its vector PDF, rewriting the fill and stroke color operators; the geometry is unchanged
and checked. Never overwrites.
"""
import hashlib
import importlib.util
import inspect
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
V52 = MS / "figures_v52" / "make_figs_v52.py"
V17F = MS / "figures_v17" / "make_figures_v17.py"
V19F = MS / "figures_v19" / "make_figures_v19.py"
ARCH = MS / "figures_v29_architecture" / "make_architecture_figures.py"
S8F = MS / "figures_v36_arms" / "make_figS8_v36.py"
S5_PDF = MS / "figures_v20_timeline" / "figS5_sampling_timelines.pdf"
SUPP49 = MS / "supplement_v49.md"
MAIN51 = MS / "manuscript_v51.md"
HASH = {V52: None, V17F: "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4", V19F: None, ARCH: None,
        S8F: None, S5_PDF: None, SUPP49: "c7eef6a4c825265c554f2ec941e9e45396dff0470f5742422c7679b01eb055c3",
        MAIN51: "dc3cf105279ee5b0274f9e39c2d14d467d7bdbbd52e05f0fbad174d4ce6508f3"}

NEW = {"blue": "#496eab", "terra": "#ab663e", "celadon": "#32a188", "mauve": "#7a3b67", "charcoal": "#36322e",
       "ref": "#7d766f", "ridge": "#a39c94", "ink": "#1f1c19", "ink2": "#66615b", "grid": "#e8e4de",
       "line": "#c9c2b8", "rule": "#dcd6ce", "panel": "#f3f0eb", "obs": "#c1cfe2", "pred": "#9c7a42",
       "box": "#fbf9f6", "tint_b": "#eef1f6", "tint_t": "#f6ede6", "tint_t2": "#e9ddd3", "cls0": "#efe7db",
       "cls1": "#cfbea5", "cls2": "#aa916b", "cls3": "#7b613a", "muted": "#8f877d", "spine": "#b3aca4", "frame": "#d3ccc3", "mid": "#f4f1ec"}
CLASS = (NEW["cls0"], NEW["cls1"], NEW["cls2"], NEW["cls3"])
BASE_MAP = {"#257de0": NEW["blue"], "#f47230": NEW["terra"], "#00b894": NEW["celadon"], "#8e44ad": NEW["mauve"],
            "#7a7a7a": NEW["charcoal"], "#3b3b3b": NEW["ref"], "#9a9a9a": NEW["ridge"], "#191919": NEW["ink"],
            "#666666": NEW["ink2"], "#e6e6e6": NEW["grid"], "#bdbdbd": NEW["line"], "#d9d9d9": NEW["rule"],
            "#f3f3f3": NEW["panel"], "#9dc8f7": NEW["obs"], "#c6c6c6": NEW["obs"], "#4d4d4d": NEW["pred"],
            "#eef5fd": NEW["tint_b"], "#fdf1ea": NEW["tint_t"], "#fbd3bd": NEW["tint_t2"], "#b3b3b3": NEW["line"],
            "#b0b0b0": NEW["spine"], "#cccccc": NEW["frame"]}
OVERRIDE = {"figS3_screening": {"#7a7a7a": NEW["muted"]},          # models not carried forward: warm gray
            "figS8_arms": {"#f47230": NEW["pred"]}}               # hidden cells as in Figure 1
ALLOWED = set(NEW.values()) | {"#ffffff", "#000000"}
RECORD = {}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


for p, h in HASH.items():
    HASH[p] = sha(p)
    if h is not None and HASH[p] != h:
        raise SystemExit(f"input changed: {p}")
for k, v in BASE_MAP.items():
    if v in BASE_MAP:
        raise SystemExit(f"recolor map is not idempotent: {k} -> {v}")

P = load(V52, "figs_v52")          # Figures 1 and 7 (and, through P.V, figures_v51 for 2-6, S1, S2)
V = P.V
import matplotlib  # noqa: E402  (already set to Agg by the loaded scripts)
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib.collections import Collection  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.image import AxesImage  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.text import Text  # noqa: E402

matplotlib.rcParams["pdf.fonttype"] = 42
CURRENT = {"name": None}


def hexof(c):
    r, g, b, a = mcolors.to_rgba(c)
    return "#%02x%02x%02x" % tuple(int(round(x * 255)) for x in (r, g, b)), a


def chromatic(hx):
    r, g, b = (int(hx[i:i + 2], 16) for i in (1, 3, 5))
    return max(r, g, b) - min(r, g, b) > 10


def recolor(fig, name):
    cmap_ = dict(BASE_MAP, **OVERRIDE.get(name, {}))
    seen = {}

    def m(c, record=True):
        if c is None or (isinstance(c, str) and c.lower() == "none"):
            return c
        hx, a = hexof(c)
        if a == 0:
            return c
        new = cmap_.get(hx, hx)
        if record:
            seen[new] = seen.get(new, 0) + 1
        return mcolors.to_rgba(new, a)

    def marr(arr):
        if arr is None or len(arr) == 0:
            return arr
        return [m(tuple(x)) for x in arr]

    who = {}
    for o in fig.findobj():
        before = dict(seen)
        _visit(o, m, marr)
        for c in seen:
            if seen[c] != before.get(c, 0) and chromatic(c) and c not in ALLOWED:
                who.setdefault(c, set()).add(f"{type(o).__name__}:{o.get_label() if hasattr(o, 'get_label') else ''}")
    bad = sorted(c for c in seen if chromatic(c) and c not in ALLOWED)
    if bad:
        raise SystemExit(f"{name}: colors outside the palette remain: {bad} in {who}")
    RECORD[name] = seen


def _visit(o, m, marr):
    if True:
        if isinstance(o, Line2D):
            drawn = o.get_visible() and o.get_linestyle() not in ("None", "none", "", " ")
            o.set_color(m(o.get_color(), record=drawn))     # the line color is invisible without a line
            filled = o.get_marker() not in (None, "None", "none", "") and o._marker.is_filled()
            o.set_markerfacecolor(m(o.get_markerfacecolor(), record=filled))   # unfilled markers (x) have no face
            o.set_markeredgecolor(m(o.get_markeredgecolor()))
        elif isinstance(o, Patch):
            o.set_facecolor(m(o.get_facecolor()))
            o.set_edgecolor(m(o.get_edgecolor()))
        elif isinstance(o, Text):
            o.set_color(m(o.get_color()))
            bp = o.get_bbox_patch()
            if bp is not None:
                bp.set_facecolor(m(bp.get_facecolor()))
                bp.set_edgecolor(m(bp.get_edgecolor()))
        elif isinstance(o, Collection):
            if o.get_array() is not None:                          # colors from a color scale (S4 color bar)
                return
            fc, ec = o.get_facecolor(), o.get_edgecolor()
            if len(fc):
                o.set_facecolor(marr(fc))
            if len(ec):
                o.set_edgecolor(marr(ec))
        elif isinstance(o, AxesImage):
            pass                                                   # S4: color scale rebuilt from the new colors


_savefig = Figure.savefig


def savefig(self, fname, *a, **k):
    name = Path(str(fname)).stem
    if Path(str(fname)).parent.resolve() != HERE:
        raise SystemExit(f"refusing to save outside figures_v53: {fname}")
    recolor(self, name)
    return _savefig(self, fname, *a, **k)


Figure.savefig = savefig


def redirect(mod):
    mod.HERE = HERE


# --------------------------------------------------------------------------------- figures of figures_v51 / v52
def main_figures():
    redirect(P)
    redirect(V)
    P.OBS, P.PRED, P.BOX = NEW["obs"], NEW["pred"], NEW["box"]
    for mod in {id(x): x for x in (V.H, V.C.H, V.F.v, V.F.C.H)}.values():
        mod.CLASS_GRAY = CLASS
    for p_, h in V.HASH.items():
        V.HASH[p_] = sha(p_)
        if h is not None and V.HASH[p_] != h:
            raise SystemExit(f"input changed: {p_}")
    V.H.style()
    matplotlib.rcParams["pdf.fonttype"] = 42
    supp = V.SUPP.read_text(encoding="utf-8")
    s5 = V.table_s5(supp)
    d, get = V.four13()
    V.check_four13(d, get, s5)
    P.fig1(P.MAIN.read_text(encoding="utf-8"))
    V.fig2(s5, V.p2_8_vs_scratch_16(supp))
    V.fig_pct(get, "A")
    V.fig_pct(get, "B")
    V.fig5(supp)
    V.fig6()
    P.fig7(supp)
    V.fig_s1()
    V.fig_s2(supp)


# ------------------------------------------------------------------------------------ S3 (screening), S4 (share)
def figs_s3_s4():
    supp = SUPP49.read_text(encoding="utf-8")
    H17 = load(V17F, "figs_v17_s3")
    redirect(H17)
    H17.style()
    matplotlib.rcParams["pdf.fonttype"] = 42
    src = inspect.getsource(H17.fig_screening).replace('save(fig, "figS4_screening")', 'save(fig, "figS3_screening")')
    ns = dict(H17.__dict__)
    exec(compile(src, "figS3", "exec"), ns)
    ns["fig_screening"](supp)
    old = set((MS / "figures_v17" / "values_log_v17.txt").read_text(encoding="utf-8").splitlines())
    got = [x for x in H17.LOG if x.startswith("screening ")]
    if len(got) != 11 or any(g not in old for g in got):
        raise SystemExit("S3 values differ from values_log_v17.txt")
    V.LOG.extend(f"figS3 {g}" for g in got)
    M19 = load(V19F, "figs_v19_s4")
    redirect(M19)
    v = M19.load_v17()
    v.ORANGE, v.BLUE = NEW["terra"], NEW["blue"]
    lscm = M19.LinearSegmentedColormap

    class WarmMid:                                                 # warm neutral midpoint of the S4 color scale
        @staticmethod
        def from_list(name, cols, *a, **k):
            if list(cols) != [v.ORANGE, "#f2f2f2", v.BLUE]:
                raise SystemExit(f"S4 color scale changed: {cols}")
            return lscm.from_list(name, [v.ORANGE, NEW["mid"], v.BLUE], *a, **k)
    M19.LinearSegmentedColormap = WarmMid
    v.style()
    matplotlib.rcParams["pdf.fonttype"] = 42
    start = len(M19.LOG)
    M19.fig_patient_share(v, supp)
    got = M19.LOG[start:]
    old = set((MS / "figures_v19" / "values_log_v19.txt").read_text(encoding="utf-8").splitlines())
    if len(got) != 24 or any(g not in old for g in got):
        raise SystemExit(f"S4 values differ from values_log_v19.txt ({len(got)} lines)")
    V.LOG.extend(f"figS4 {g}" for g in got)


# ------------------------------------------------------------------------------- S6, S7 (architecture), S8 (arms)
def figs_s6_s8():
    A = load(ARCH, "arch_v29")
    redirect(A)
    A.style()
    matplotlib.rcParams["pdf.fonttype"] = 42
    A.fig_hyperimts()
    A.fig_tpatchgnn()
    S = load(S8F, "figS8_v36")
    redirect(S)
    S.MAIN, S.MAIN_SHA = MAIN51, HASH[MAIN51]
    src = inspect.getsource(S.visit)
    old = ('            ax.add_patch(Rectangle((x, yy), CW, CH, fc=ORANGE, ec="white", lw=0.5))\n'
           '            ax.text(x + CW / 2, yy + CH / 2, "?", fontsize=QMARK, ha="center", va="center", color="white",\n'
           '                    fontweight="bold")\n')
    if src.count(old) != 1:
        raise SystemExit("S8 visit(): hidden-cell code not found once")
    exec(compile(src.replace(old, '            ax.add_patch(Rectangle((x, yy), CW, CH, fc=ORANGE, ec="white", lw=0.5))\n'),
                 "figS8_visit", "exec"), S.__dict__)
    S.main()


def main():
    main_figures()
    figs_s3_s4()
    figs_s6_s8()
    out = HERE / "values_log_figs_v53.txt"
    if out.exists():
        raise SystemExit(f"{out} exists")
    V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in RECORD.items())
    out.write_text("\n".join(V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    lines = [f"{h}  {rel(p)}" for p, h in HASH.items()] + [f"{sha(Path(__file__))}  {rel(Path(__file__))}"]
    lines += [f"{sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf", ".svg")]
    lines.append(f"{sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(RECORD)} matplotlib figures recolored; log {len(V.LOG)} lines")


if __name__ == "__main__":
    sys.exit(main())
