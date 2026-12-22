"""All figures of figures_v62, with less overlap in Figure 5 and a thinner outline on yellow (researcher question of
2026-12-21 on overlapping lines in Figure 5):
1. Figure 5: P2 is drawn first, so the thinner P1, A-with-history and Scratch lines lie on top of it (was: drawn last,
   covering P1 where the two nearly coincide); P2 line 1.5 pt (was 2.0); horizontal offsets of the four arms
   -0.17, -0.057, +0.057, +0.17 on the log2 axis (was -0.13, -0.045, +0.045, +0.13), which keeps a gap between the
   groups at 48 and 64 training patients.
2. Every figure: the dark gold outline of yellow lines and intervals is 1.0 pt wider than the line (was 1.4).
Plotted values, colors and markers are unchanged. figures_v62/make_figs_v62.py (and through it v61, v60, v59, v55, v54)
is loaded unchanged; outputs go here. Never overwrites.
"""
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v62" / "make_figs_v62.py"
spec = importlib.util.spec_from_file_location("make_figs_v62", SRC)
V62 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V62)
V61, V60, M = V62.V61, V62.V60, V62.M
M.HERE = HERE

from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

WIDEN = 1.0
M.SRC_PATCHES[("make_figs2to4_v42.py", "fig_linear")] += [
    ('order = ("A: with history", "B: P1", "Scratch", "B: P2")          # emphasized series drawn last',
     'order = ("B: P2", "A: with history", "B: P1", "Scratch")          # P2 first: the thinner lines lie on top', 1),
    ('"B: P2": (2.0, 1.0, 5.0)', '"B: P2": (1.5, 1.0, 5.0)', 1),
    ('offs = {"Scratch": -0.13, "A: with history": -0.045, "B: P1": 0.045, "B: P2": 0.13}',
     'offs = {"Scratch": -0.17, "A: with history": -0.057, "B: P1": 0.057, "B: P2": 0.17}', 1)]
LOG = []


def outline(fig, name):
    """As in figures_v62, with a stroke WIDEN pt wider than the line. Idempotent (each figure is saved twice)."""
    n = {"lines": 0, "markers": 0, "intervals": 0}
    for o in fig.findobj(Line2D):
        col, face = V60.hx(o.get_color()), V60.hx(o.get_markerfacecolor())
        plain = o.get_marker() in (None, "None", "none", "", " ")
        if col == V62.YEL and plain and o.get_linestyle() not in ("None", "none", "", " "):
            o.set_path_effects([pe.Stroke(linewidth=o.get_linewidth() + WIDEN, foreground=V62.EDGE), pe.Normal()])
            n["lines"] += 1
        if face == V62.YEL:
            o.set_markeredgecolor(V62.EDGE)
            o.set_markeredgewidth(0.8)
            n["markers"] += 1
    for o in fig.findobj(LineCollection):
        if {V60.hx(tuple(c)) for c in o.get_colors()} == {V62.YEL}:
            o.set_path_effects([pe.Stroke(linewidth=max(o.get_linewidths()) + WIDEN, foreground=V62.EDGE), pe.Normal()])
            n["intervals"] += 1
    rec = M.RECORD[name]
    if any(n.values()):
        rec[V62.EDGE] = rec.get(V62.EDGE, 0) + sum(n.values())
    LOG.append(f"outline {name}: " + ", ".join(f"{k} {v}" for k, v in n.items()))


V62.outline = outline


def main():
    outs = [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / v for v in V60.COPIES.values()]
    for f in outs + [HERE / "values_log_figs_v63.txt", HERE / "SHA256SUMS.txt"]:
        if f.exists():
            raise SystemExit(f"{f} exists")
    M.main_figures()
    M.figs_s3_s4()
    M.figs_s6_s8()
    missing = (set(M.SRC_PATCHES) | {"fig1 targets", "strata v55"}) - M.USED
    if missing:
        raise SystemExit(f"patches not applied: {missing}")
    if V60.SKIPPED != V60.SKIP:
        raise SystemExit(f"old schematics not skipped: {V60.SKIP - V60.SKIPPED}")
    used = {c for v in M.RECORD.values() for c in v}
    for c in (V62.YEL, V62.BLU, V62.EDGE, V60.P1, V60.AH, V60.SCRATCH, V60.REF, *V61.CLS):
        if c not in used:
            raise SystemExit(f"color {c} not used")
    old = {V62.OLD_P2, V62.OLD_AS, V62.S3_OLD} | set(V60.OLD2NEW) | set(V61.OLD_GRAYS) | {"#6e6e6e"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    if len(V61.INK_CONTRAST) != 48 or min(V61.INK_CONTRAST) < 4.5:
        raise SystemExit(f"Figure 7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}")
    for s, d in V60.COPIES.items():
        shutil.copyfile(s, HERE / d)
    out = HERE / "values_log_figs_v63.txt"
    M.V.LOG.extend(V60.LOG + LOG)
    M.V.LOG.append(f"fig7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}:1")
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    M.V.LOG.extend(f"copied {s.relative_to(MS).as_posix()} -> {d}" for s, d in V60.COPIES.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    srcs = [SRC, MS / "figures_v61" / "make_figs_v61.py", MS / "figures_v60" / "make_figs_v60.py",
            MS / "figures_v59" / "make_figs_v59.py", MS / "figures_v55" / "make_figs_v55.py",
            MS / "figures_v54" / "make_figs_v54.py", *V60.COPIES, Path(__file__)]
    lines = [f"{M.sha(p)}  {rel(p)}" for p in srcs]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored")


if __name__ == "__main__":
    main()
