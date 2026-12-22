"""All figures of figures_v63, with the A-with-history arm in bright green (researcher request of 2026-12-21):
  A, with history   #d35700 -> #00b140 (bright green; solid line, filled circle as before)
Orange was used only for this arm (Figures 3, 5 and 7, Supplementary Figures S1 and S2); the S4 scale is separate and
unchanged. All other colors, markers and line styles are as in figures_v63 (P2 #ffcc00 with dark gold outline, P1
#a70070, single visit #0a72ff, Scratch #151515, reference lines #684000; Figure 7 classes). Palette check over all pairs
of the six arm and reference colors: smallest normal-vision difference 22.0, smallest color-vision-deficiency
difference 12.9 (OKLab x100); green against white 2.85:1, separated by marker shape and line style.
figures_v63/make_figs_v63.py (and through it v62, v61, v60, v59, v55, v54) is loaded unchanged; outputs go here.
Never overwrites.
"""
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v63" / "make_figs_v63.py"
spec = importlib.util.spec_from_file_location("make_figs_v63", SRC)
V63 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V63)
V62, V61, V60, M = V63.V62, V63.V61, V63.V60, V63.M
M.HERE = HERE

GRN = "#00b140"
OLD_AH = V60.AH
if OLD_AH != "#d35700":
    raise SystemExit(f"unexpected A-with-history color {OLD_AH}")
if GRN in M.BASE_MAP:
    raise SystemExit(f"new color {GRN} is also a source color of the recolor map")
n_remap = 0
for d in (M.BASE_MAP, *M.OVERRIDE.values(), M.NEW):
    for k, v in list(d.items()):
        if v == OLD_AH:
            d[k] = GRN
            n_remap += 1
if n_remap == 0:
    raise SystemExit("A-with-history color not found in the recolor maps")
M.ALLOWED.discard(OLD_AH)
M.ALLOWED.add(GRN)
V60.AH = GRN


def main():
    outs = [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / v for v in V60.COPIES.values()]
    for f in outs + [HERE / "values_log_figs_v64.txt", HERE / "SHA256SUMS.txt"]:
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
    for c in (V62.YEL, V62.BLU, V62.EDGE, V60.P1, GRN, V60.SCRATCH, V60.REF, *V61.CLS):
        if c not in used:
            raise SystemExit(f"color {c} not used")
    green = sorted(n for n, v in M.RECORD.items() if GRN in v)
    expect = ["fig3_comparison_A_pct", "fig5_linear_references", "fig7_detection_status", "figS1_strata_absolute",
              "figS2_next_training_size"]
    if green != expect:
        raise SystemExit(f"green used in {green}, expected {expect}")
    old = {OLD_AH, V62.OLD_P2, V62.OLD_AS, V62.S3_OLD} | set(V60.OLD2NEW) | set(V61.OLD_GRAYS) | {"#6e6e6e"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    if len(V61.INK_CONTRAST) != 48 or min(V61.INK_CONTRAST) < 4.5:
        raise SystemExit(f"Figure 7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}")
    for s, d in V60.COPIES.items():
        shutil.copyfile(s, HERE / d)
    out = HERE / "values_log_figs_v64.txt"
    M.V.LOG.extend(V60.LOG + V63.LOG)
    M.V.LOG.append(f"A with history {OLD_AH} -> {GRN}: {n_remap} recolor-map entries")
    M.V.LOG.append(f"fig7 numbers: lowest contrast {min(V61.INK_CONTRAST):.2f}:1")
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    M.V.LOG.extend(f"copied {s.relative_to(MS).as_posix()} -> {d}" for s, d in V60.COPIES.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    srcs = [SRC, MS / "figures_v62" / "make_figs_v62.py", MS / "figures_v61" / "make_figs_v61.py",
            MS / "figures_v60" / "make_figs_v60.py", MS / "figures_v59" / "make_figs_v59.py",
            MS / "figures_v55" / "make_figs_v55.py", MS / "figures_v54" / "make_figs_v54.py", *V60.COPIES,
            Path(__file__)]
    lines = [f"{M.sha(p)}  {rel(p)}" for p in srcs]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored; green in {', '.join(green)}")


if __name__ == "__main__":
    main()
