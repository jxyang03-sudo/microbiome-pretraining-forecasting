"""All main and supplementary figures of figures_v54 with stronger color separation (researcher request of
2026-12-20: "the colors in each figure must be clearly distinguishable"). Plotted values and geometry are those of
figures_v54, except:
1. Figures 3, 4 and 6: direct differences and P2 - History Mean drawn in dark neutral #4a443f (was #7d766f; against
   terracotta the normal-vision OKLab difference rises from 9.2 to 21).
2. Figure 6: markers 5.2 pt (was 3.6), interval lines 1.5 pt (was 1.2).
3. Figure 7a, b: the four detection classes in four hues instead of one sand ramp (oat #eee7d9, sage #afceaf,
   rose #ce9d98, slate #788fa7; smallest CVD difference 7.7, with labels and legend as second encoding); all numbers
   in ink (smallest contrast 5.08).
4. Figure 7c: arm offsets 0.24 (was 0.2), markers 5.0 pt, interval lines 1.3 pt drawn above the markers so that
   short intervals stay visible.
S5 is unchanged and stays in figures_v53. figures_v54/make_figs_v54.py is loaded unchanged; this script redirects its
outputs here and adds its patches in memory. Never overwrites.
"""
import importlib.util
import inspect
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v54" / "make_figs_v54.py"
SRC_SHA = None
spec = importlib.util.spec_from_file_location("make_figs_v54", SRC)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
M.HERE = HERE

DARKN = "#4a443f"
CLS = ("#eee7d9", "#afceaf", "#ce9d98", "#788fa7")
for k in ("cls0", "cls1", "cls2", "cls3"):
    M.ALLOWED.discard(M.NEW[k])
M.NEW.update(dark_neutral=DARKN, cls0=CLS[0], cls1=CLS[1], cls2=CLS[2], cls3=CLS[3])
M.ALLOWED |= {DARKN, *CLS}
M.CLASS = CLS
for name in ("fig3_comparison_A_pct", "fig4_comparison_B_pct", "fig6_strata_MSK_8"):
    M.OVERRIDE[name] = dict(M.OVERRIDE.get(name, {}), **{"#3b3b3b": DARKN})
M.SRC_PATCHES[("make_figs5to6_v42.py", "fig6")] = [   # the detection-status figure (Figure 7)
    ('color=v.INK if q < 2 else "white")', 'color=v.INK)', 2),
    ('xx = np.arange(5) + (k - 1) * 0.2', 'xx = np.arange(5) + (k - 1) * 0.24', 1),
    ('marker=mk, ms=3.6, mfc=col, mec="white", mew=0.5, zorder=3)', 'marker=mk, ms=5.0, mfc=col, mec="white", mew=0.6, zorder=5)', 1),
    ('ecolor=col, elinewidth=1.0, capsize=1.6, capthick=1.0, zorder=4)', 'ecolor=col, elinewidth=1.3, capsize=2.0, capthick=1.3, zorder=6)', 1)]

_orig_main_figures = M.main_figures


def main_figures():
    """As in v54, with the strata figure (V.fig6) re-executed from patched source."""
    V = M.V
    src = inspect.getsource(V.fig6)
    for a, b in (("ms=3.6", "ms=5.2"), ("colors=col, lw=1.2, zorder=2)", "colors=col, lw=1.5, zorder=2)")):
        if src.count(a) != 1:
            raise SystemExit(f"strata figure: {a!r} not found once")
        src = src.replace(a, b)
    exec(compile(src, "fig6_strata_v55", "exec"), V.__dict__)
    M.USED.add("strata v55")
    _orig_main_figures()


M.main_figures = main_figures


def main():
    for f in [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / "values_log_figs_v55.txt",
                                                                               HERE / "SHA256SUMS.txt"]:
        if f.exists():
            raise SystemExit(f"{f} exists")
    M.main_figures()
    M.figs_s3_s4()
    M.figs_s6_s8()
    missing = (set(M.SRC_PATCHES) | {"fig1 targets", "strata v55"}) - M.USED
    if missing:
        raise SystemExit(f"patches not applied: {missing}")
    out = HERE / "values_log_figs_v55.txt"
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    lines = [f"{h}  {rel(p)}" for p, h in M.HASH.items()] + [f"{M.sha(SRC)}  {rel(SRC)}",
                                                              f"{M.sha(Path(__file__))}  {rel(Path(__file__))}"]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} matplotlib figures recolored; log {len(M.V.LOG)} lines")


if __name__ == "__main__":
    sys.exit(main())
