"""All figures of figures_v60, except that Figure 7a, b go back to the colored detection classes of figures_v59
(researcher request of 2026-12-20: keep the colored version, not grayscale; the colors only need to be clearly
distinct): light gray #ececec (not detected at either visit), amber #ffc23d (not detected -> detected), pink
#f4a0a8 (detected -> not detected) and light blue #7fb0ee (detected at both visits); no hatching and no boxes behind
the numbers, which are near-black on every class (lowest contrast logged). Everything else is as in figures_v60:
arm colors, open markers, reference-line styles, S6/S7 schematics and S9 flowchart.
figures_v60/make_figs_v60.py (and through it figures_v59, v55, v54) is loaded unchanged; outputs go here.
Never overwrites.
"""
import importlib.util
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v60" / "make_figs_v60.py"
spec = importlib.util.spec_from_file_location("make_figs_v60", SRC)
V60 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V60)
M = V60.M
M.HERE = HERE

CLS = ("#ececec", "#ffc23d", "#f4a0a8", "#7fb0ee")
for c in CLS:
    if c in M.BASE_MAP:
        raise SystemExit(f"class color {c} is also a source color of the recolor map")
for k, c in zip(("cls0", "cls1", "cls2", "cls3"), CLS):
    M.ALLOWED.discard(M.NEW[k])
    M.NEW[k] = c
M.ALLOWED |= set(CLS)
M.CLASS = CLS
OLD_GRAYS = V60.GRAYS
V60.HATCH.clear()            # no hatching
V60.GRAYS = ()               # restyle() finds no gray bars, so the numbers keep their ink and get no box
INK_CONTRAST = []
_restyle = V60.restyle


def restyle(fig, name):
    _restyle(fig, name)
    if name != "fig7_detection_status":
        return
    for ax in fig.axes:
        bars = [p for p in ax.patches if V60.hx(p.get_facecolor()) in CLS]
        for t in ax.texts:
            x, y = t.get_position()
            hit = [p for p in bars if p.get_x() <= x <= p.get_x() + p.get_width()
                   and p.get_y() <= y <= p.get_y() + p.get_height()]
            if bars and len(hit) != 1:
                raise SystemExit(f"Figure 7: text {t.get_text()!r} lies on {len(hit)} bars")
            if hit:
                INK_CONTRAST.append(M.contrast(V60.hx(hit[0].get_facecolor()), V60.hx(t.get_color())))


V60.restyle = restyle


def main():
    outs = [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / v for v in V60.COPIES.values()]
    for f in outs + [HERE / "values_log_figs_v61.txt", HERE / "SHA256SUMS.txt"]:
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
    for c in (V60.P2, V60.P1, V60.AH, V60.AS, V60.SCRATCH, V60.REF, *CLS):
        if c not in used:
            raise SystemExit(f"color {c} not used")
    old = set(V60.OLD2NEW) | set(OLD_GRAYS) | {"#6e6e6e"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    if len(INK_CONTRAST) != 48 or min(INK_CONTRAST) < 4.5:     # 24 numbers, saved as PNG and PDF
        raise SystemExit(f"Figure 7 numbers: {len(INK_CONTRAST)} checked, lowest contrast {min(INK_CONTRAST):.2f}")
    for s, d in V60.COPIES.items():
        shutil.copyfile(s, HERE / d)
    out = HERE / "values_log_figs_v61.txt"
    M.V.LOG.extend(V60.LOG)
    M.V.LOG.append(f"fig7 numbers: {len(INK_CONTRAST) // 2} in ink, lowest contrast {min(INK_CONTRAST):.2f}:1")
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    M.V.LOG.extend(f"copied {s.relative_to(MS).as_posix()} -> {d}" for s, d in V60.COPIES.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    srcs = [SRC, MS / "figures_v59" / "make_figs_v59.py", MS / "figures_v55" / "make_figs_v55.py",
            MS / "figures_v54" / "make_figs_v54.py", *V60.COPIES, Path(__file__)]
    lines = [f"{M.sha(p)}  {rel(p)}" for p in srcs]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored; Figure 7 lowest number contrast {min(INK_CONTRAST):.2f}:1")


if __name__ == "__main__":
    main()
