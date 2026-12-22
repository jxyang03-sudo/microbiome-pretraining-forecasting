"""All figures of figures_v61 with brighter colors for two arms and for the S3 highlight (researcher request of
2026-12-20: P2 bright yellow with black Scratch, single-visit arm bright blue, S3 blue markers bright yellow):
  B: P2, forecasting   #00855a -> #ffcc00 (bright yellow)
  A, single visit      #490080 -> #0a72ff (bright blue)
  S3 highlight         #1f5fbf -> #ffcc00 (the note inside S3 now says "yellow markers")
Bright yellow has only 1.5:1 contrast with white, so every yellow line, interval and marker gets a dark gold
outline #7a5c00 (lines without markers and intervals: a stroke 1.4 pt wider, drawn below the yellow; markers:
a 0.8 pt dark gold edge).
All other colors, markers and line styles are as in figures_v61 (P1 #a70070, A with history #d35700, Scratch
#151515, reference lines #684000; Figure 7 classes; S4 scale). Palette check over all pairs of the six colors: smallest
normal-vision difference 21.9, smallest color-vision-deficiency difference 12.9 (OKLab x100).
figures_v61/make_figs_v61.py (and through it v60, v59, v55, v54) is loaded unchanged; outputs go here.
Never overwrites.
"""
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v61" / "make_figs_v61.py"
spec = importlib.util.spec_from_file_location("make_figs_v61", SRC)
V61 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V61)
V60, M = V61.V60, V61.M
M.HERE = HERE

from matplotlib import patheffects as pe  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

YEL, BLU, EDGE = "#ffcc00", "#0a72ff", "#7a5c00"
REMAP = {V60.P2: YEL, V60.AS: BLU}
S3_OLD = "#1f5fbf"
for c in (YEL, BLU, EDGE):
    if c in M.BASE_MAP:
        raise SystemExit(f"new color {c} is also a source color of the recolor map")
for d in (M.BASE_MAP, *M.OVERRIDE.values(), M.NEW):
    for k, v in list(d.items()):
        if v in REMAP:
            d[k] = REMAP[v]
if M.OVERRIDE["figS3_screening"].get("#257de0") != S3_OLD:
    raise SystemExit("S3 highlight color not found")
M.OVERRIDE["figS3_screening"]["#257de0"] = YEL
for old, new in REMAP.items():
    M.ALLOWED.discard(old)
    M.ALLOWED.add(new)
M.ALLOWED.add(EDGE)                # marker edges of yellow markers (seen again at the second save)
OLD_P2, OLD_AS = V60.P2, V60.AS
V60.P2, V60.AS = YEL, BLU          # used by the checks in make_figs_v61.main
V60.OPEN = {V60.P1, BLU}           # open markers: P1 and the single-visit arm
key = ("make_figures_v17.py", "fig_screening")
pat = M.SRC_PATCHES[key]
i = [k for k, (a, b, n) in enumerate(pat) if "Bold labels and blue markers" in b]
if len(i) != 1:
    raise SystemExit("S3 note patch not found once")
a, b, n = pat[i[0]]
pat[i[0]] = (a, b.replace("blue markers", "yellow markers"), n)
LOG = []
_restyle = V61.restyle


def outline(fig, name):
    """Idempotent: each figure is saved more than once and RECORD is rebuilt at every save."""
    n = {"lines": 0, "markers": 0, "intervals": 0}
    for o in fig.findobj(Line2D):
        col, face = V60.hx(o.get_color()), V60.hx(o.get_markerfacecolor())
        plain = o.get_marker() in (None, "None", "none", "", " ")      # a path effect would also thicken markers
        if col == YEL and plain and o.get_linestyle() not in ("None", "none", "", " "):
            o.set_path_effects([pe.Stroke(linewidth=o.get_linewidth() + 1.4, foreground=EDGE), pe.Normal()])
            n["lines"] += 1
        if face == YEL:
            o.set_markeredgecolor(EDGE)
            o.set_markeredgewidth(0.8)
            n["markers"] += 1
    for o in fig.findobj(LineCollection):
        cols = {V60.hx(tuple(c)) for c in o.get_colors()}
        if cols == {YEL}:
            lw = max(o.get_linewidths())
            o.set_path_effects([pe.Stroke(linewidth=lw + 1.4, foreground=EDGE), pe.Normal()])
            n["intervals"] += 1
    rec = M.RECORD[name]
    if any(n.values()):
        rec[EDGE] = rec.get(EDGE, 0) + sum(n.values())
    LOG.append(f"outline {name}: " + ", ".join(f"{k} {v}" for k, v in n.items()))


def restyle(fig, name):
    _restyle(fig, name)
    outline(fig, name)


V60.restyle = restyle


def main():
    outs = [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / v for v in V60.COPIES.values()]
    for f in outs + [HERE / "values_log_figs_v62.txt", HERE / "SHA256SUMS.txt"]:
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
    for c in (YEL, BLU, EDGE, V60.P1, V60.AH, V60.SCRATCH, V60.REF, *V61.CLS):
        if c not in used:
            raise SystemExit(f"color {c} not used")
    if YEL not in M.RECORD["figS3_screening"]:
        raise SystemExit("S3 highlight not yellow")
    old = {OLD_P2, OLD_AS, S3_OLD} | set(V60.OLD2NEW) | set(V61.OLD_GRAYS) | {"#6e6e6e"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    if len(V61.INK_CONTRAST) != 48 or min(V61.INK_CONTRAST) < 4.5:
        raise SystemExit(f"Figure 7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}")
    for s, d in V60.COPIES.items():
        shutil.copyfile(s, HERE / d)
    out = HERE / "values_log_figs_v62.txt"
    M.V.LOG.extend(V60.LOG + LOG)
    M.V.LOG.append(f"fig7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}:1")
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    M.V.LOG.extend(f"copied {s.relative_to(MS).as_posix()} -> {d}" for s, d in V60.COPIES.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    srcs = [SRC, MS / "figures_v60" / "make_figs_v60.py", MS / "figures_v59" / "make_figs_v59.py",
            MS / "figures_v55" / "make_figs_v55.py", MS / "figures_v54" / "make_figs_v54.py", *V60.COPIES,
            Path(__file__)]
    lines = [f"{M.sha(p)}  {rel(p)}" for p in srcs]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored")
    print("\n".join(sorted(set(LOG))))


if __name__ == "__main__":
    main()
