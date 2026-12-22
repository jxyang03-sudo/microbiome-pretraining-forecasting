"""All figures of figures_v59 with the darker palette and marker scheme of the 2026-12-20 palette review (researcher
approval of the review recommendations), plus the redrawn architecture schematics and the new cohort flowchart.
Arm colors (figures_v59 -> figures_v60):
  B: P2, forecasting    #1a9850 -> #00855a  (green; solid line, filled square)
  B: P1, masked recon.  #d01c8b -> #a70070  (magenta; dash-dot line, open down-pointing triangle)
  A, with history       #e66100 -> #d35700  (orange; solid line, filled circle)
  A, single visit       #5e3c99 -> #490080  (purple; dashed line, open up-pointing triangle)
  Scratch               #1a1a1a -> #151515  (black; solid line, filled diamond)
  reference lines       #b9b9b9 -> #684000  (brown; linear references long-dashed with x markers, History Mean
                                             densely dotted without markers)
Other changes:
1. Every marker of P1 and of the single-visit arm is open (white face, colored edge); line styles are unchanged.
2. Figure 5: Scratch line 1.3 pt (was 1.6), so that the P2 line (2.0 pt) stays the heaviest.
3. Figure 6: the P2 - History Mean diamonds are open.
4. Figure 7a, b: the four detection classes in four grays (lightest to darkest: not detected in both visits,
   not detected -> detected, detected -> not detected, detected in both), the two transition classes with opposite
   hatching; numbers on a plain box of the class gray, white on the darkest class, near-black elsewhere (each at
   least 4.5:1). Figure 7c keeps the arm colors.
5. S1: the pooled ridge regression long-dashed with x markers of at least 4 pt, History Mean densely dotted (its
   plus markers removed), as in Figure 2.
6. S6 and S7: the redrawn schematics of architecture_v1 (copied unchanged); S9 (new): the cohort and feature
   flowchart of flowchart_v1 (copied unchanged). The old S6/S7 drawing code still runs (its patches are
   checked) but its output is not saved.
figures_v59/make_figs_v59.py (and through it figures_v55 and figures_v54) is loaded unchanged; outputs go here.
Never overwrites.
"""
import importlib.util
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v59" / "make_figs_v59.py"
spec = importlib.util.spec_from_file_location("make_figs_v59", SRC)
V59 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V59)
M = V59.M
M.HERE = HERE

from matplotlib.figure import Figure  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

P2, P1, AH, AS, SCRATCH, REF = "#00855a", "#a70070", "#d35700", "#490080", "#151515", "#684000"
OLD2NEW = {"#1a9850": P2, "#d01c8b": P1, "#e66100": AH, "#5e3c99": AS, "#1a1a1a": SCRATCH, "#b9b9b9": REF}
GRAYS = ("#f0f0f0", "#c4c4c4", "#8f8f8f", "#474747")
HATCH = {GRAYS[1]: ("////", "#6e6e6e"), GRAYS[2]: ("\\\\\\\\", "#ffffff")}
NEWCOLS = (P2, P1, AH, AS, SCRATCH, REF, *GRAYS, "#6e6e6e")
for c in NEWCOLS:
    if c in M.BASE_MAP:
        raise SystemExit(f"new color {c} is also a source color of the recolor map")
for d in (M.BASE_MAP, *M.OVERRIDE.values(), M.NEW):
    for k, v in list(d.items()):
        if v in OLD2NEW:
            d[k] = OLD2NEW[v]
for old, new in OLD2NEW.items():
    M.ALLOWED.discard(old)
    M.ALLOWED.add(new)
for k, g in zip(("cls0", "cls1", "cls2", "cls3"), GRAYS):
    M.ALLOWED.discard(M.NEW[k])
    M.NEW[k] = g
M.ALLOWED |= set(GRAYS)
M.CLASS = GRAYS
OPEN = {P1, AS}
SHAPES = {"o", "s", "D", "d", "^", "v", "<", ">", "p", "h", "H", "*", "P", "X", "8"}
DARKN = M.NEW["dark_neutral"]
LOG = []
SKIP = {"figS6_hyperimts", "figS7_tpatchgnn"}
SKIPPED = set()


def hx(c):
    if c is None or (isinstance(c, str) and c.lower() == "none"):
        return None
    h, a = M.hexof(c)
    return None if a == 0 else h


def restyle(fig, name):
    n = Counter()
    rec = M.RECORD[name]
    for o in fig.findobj(Line2D):
        if getattr(o, "_v60_done", False):        # each figure is saved as PNG and PDF (S1 also SVG)
            continue
        o._v60_done = True
        mk, col, ls = o.get_marker(), hx(o.get_color()), o.get_linestyle()
        shape = isinstance(mk, str) and mk in SHAPES
        face = hx(o.get_markerfacecolor()) if shape else None
        if shape and (face in OPEN or (name == "fig6_strata_MSK_8" and mk == "D" and face == DARKN)):
            o.set_markerfacecolor("#ffffff")
            o.set_markeredgecolor(face)
            o.set_markeredgewidth(max(1.0, o.get_markeredgewidth()))
            n["open markers"] += 1
        if col == REF and ls == ":":
            o.set_linestyle((0, (1, 1.3)))
            n["History Mean dense dots"] += 1
        if col == REF and ls == "--":
            o.set_linestyle((0, (6, 2.5)))
            n["linear reference long dashes"] += 1
        refobj = REF in (col, hx(o.get_markerfacecolor()), hx(o.get_markeredgecolor()))
        if name == "figS1_strata_absolute" and refobj:
            if mk in ("P", "+"):
                o.set_marker("None")
                n["S1 History Mean plus markers removed"] += 1
            if ls == "--" or mk == "x":
                o.set_marker("x")
                o.set_markersize(4.0)
                o.set_markeredgecolor(REF)
                o.set_markeredgewidth(1.0)
                n["S1 ridge x markers"] += 1
        if name == "fig5_linear_references" and col == SCRATCH and ls == "-" and abs(o.get_linewidth() - 1.6) < 1e-9:
            o.set_linewidth(1.3)
            n["Fig 5 Scratch line 1.3 pt"] += 1
    if name == "fig7_detection_status":
        for p in fig.findobj(Rectangle):
            f = hx(p.get_facecolor())
            if f in HATCH:
                h, c = HATCH[f]
                p.set_hatch(h)
                p.set_hatchcolor(c)
                p.set_hatch_linewidth(0.6)
                rec[c] = rec.get(c, 0) + 1          # RECORD is rebuilt at every save
                n[f"hatched {f}"] += 1
        for ax in fig.axes:
            bars = [p for p in ax.patches if isinstance(p, Rectangle) and hx(p.get_facecolor()) in GRAYS]
            if not bars:
                continue
            for t in ax.texts:
                x, y = t.get_position()
                hit = [p for p in bars if p.get_x() <= x <= p.get_x() + p.get_width()
                       and p.get_y() <= y <= p.get_y() + p.get_height()]
                if len(hit) != 1:
                    raise SystemExit(f"Figure 7: text {t.get_text()!r} lies on {len(hit)} bars")
                f = hx(hit[0].get_facecolor())
                ink = "#ffffff" if f == GRAYS[3] else M.NEW["ink_dark"]
                t.set_color(ink)
                t.set_bbox(dict(boxstyle="square,pad=0.22", fc=f, ec="none"))
                cr = M.contrast(f, ink)
                if cr < 4.5:
                    raise SystemExit(f"Figure 7: contrast {cr:.2f} on {f}")
                n["numbers boxed"] += 1
                n["lowest number contrast x100"] = min(n.get("lowest number contrast x100", 10 ** 6), int(cr * 100))
                rec[ink] = rec.get(ink, 0) + 1
    LOG.append(f"restyle {name}: " + "; ".join(f"{k} {v}" for k, v in sorted(n.items())))


_recolor = M.recolor


def recolor(fig, name):
    _recolor(fig, name)
    restyle(fig, name)


M.recolor = recolor
_msave = Figure.savefig


def savefig(self, fname, *a, **k):
    stem = Path(str(fname)).stem
    if stem in SKIP:
        SKIPPED.add(stem)
        return None
    return _msave(self, fname, *a, **k)


Figure.savefig = savefig
COPIES = {MS / "architecture_v1" / "figS6_hyperimts.pdf": "figS6_hyperimts.pdf",
          MS / "architecture_v1" / "figS6_hyperimts.png": "figS6_hyperimts.png",
          MS / "architecture_v1" / "figS7_tpatchgnn.pdf": "figS7_tpatchgnn.pdf",
          MS / "architecture_v1" / "figS7_tpatchgnn.png": "figS7_tpatchgnn.png",
          MS / "flowchart_v1" / "cohort_feature_flow.pdf": "figS9_cohort_feature_flow.pdf",
          MS / "flowchart_v1" / "cohort_feature_flow.png": "figS9_cohort_feature_flow.png"}


def main():
    outs = [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / v for v in COPIES.values()]
    for f in outs + [HERE / "values_log_figs_v60.txt", HERE / "SHA256SUMS.txt"]:
        if f.exists():
            raise SystemExit(f"{f} exists")
    M.main_figures()
    M.figs_s3_s4()
    M.figs_s6_s8()
    missing = (set(M.SRC_PATCHES) | {"fig1 targets", "strata v55"}) - M.USED
    if missing:
        raise SystemExit(f"patches not applied: {missing}")
    if SKIPPED != SKIP:
        raise SystemExit(f"old schematics not skipped: {SKIP - SKIPPED}")
    used = {c for v in M.RECORD.values() for c in v}
    for c in NEWCOLS:
        if c not in used:
            raise SystemExit(f"color {c} not used")
    old = set(OLD2NEW) | {"#ececec", "#ffc23d", "#f4a0a8", "#7fb0ee"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    for s, d in COPIES.items():
        shutil.copyfile(s, HERE / d)
    out = HERE / "values_log_figs_v60.txt"
    M.V.LOG.extend(LOG)
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    M.V.LOG.extend(f"copied {s.relative_to(MS).as_posix()} -> {d}" for s, d in COPIES.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    srcs = [SRC, MS / "figures_v55" / "make_figs_v55.py", MS / "figures_v54" / "make_figs_v54.py",
            MS / "architecture_v1" / "make_architecture.py", MS / "flowchart_v1" / "make_flowchart.py",
            *COPIES, Path(__file__)]
    lines = [f"{M.sha(p)}  {rel(p)}" for p in srcs]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored; {len(COPIES)} files copied")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
