"""All figures of figures_v55 with a high-contrast palette in which every arm and Scratch has its own color
(researcher requests of 2026-12-20: no muted palette; blue must not share a legend with green or purple, pink must not
share one with red, black and red are hard to tell apart, pale colors are hard to see, and gray and black lines in
one legend are hard to tell apart).
Arm colors (figures_v55 -> figures_v59); the arms no longer use blue:
  B: P2, forecasting    #ab663e -> #1a9850  (green)
  B: P1, masked recon.  #32a188 -> #d01c8b  (magenta)
  A, with history       #496eab -> #e66100  (orange)
  A, single visit       #7a3b67 -> #5e3c99  (purple)
  Scratch               #36322e -> #1a1a1a  (black)
  reference lines (linear references, History Mean) #7d766f / #958e86 -> #b9b9b9 (light gray, dashed or dotted)
Comparison B is green versus magenta and comparison A orange versus purple (complementary pairs). Validated with the
dataviz palette script over all pairs of the six colors: smallest normal-vision difference 21.0 (OKLab x100); the
smallest color-vision-deficiency difference, 7.1 (protanopia), is purple versus magenta, the two arms that appear
together only in Supplementary Fig. S2, where they also differ in marker and line style. All arm colors have at least
3:1 contrast with white.
Unchanged from figures_v58: Figure 7 detection classes (light gray, amber, salmon, light blue); S3 highlight blue
#1f5fbf (its legend says "blue markers"); S6/S7 schematics blue #1f5fbf and orange #d96800; S4 scale from orange
#f0903c to blue #5b8fd8. These figures show no arm colors.
figures_v55/make_figs_v55.py (and through it figures_v54/make_figs_v54.py) is loaded unchanged; outputs go here.
Never overwrites.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
SRC = MS / "figures_v55" / "make_figs_v55.py"
spec = importlib.util.spec_from_file_location("make_figs_v55", SRC)
V55 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V55)
M = V55.M
M.HERE = HERE
ARMS = {"blue": "#e66100", "mauve": "#5e3c99", "terra": "#1a9850", "celadon": "#d01c8b"}
SCRATCH = "#1a1a1a"
M.ALLOWED.discard(M.NEW["charcoal"])
for d in (M.BASE_MAP, *M.OVERRIDE.values()):
    for a, b in list(d.items()):
        if b == M.NEW["charcoal"]:
            d[a] = SCRATCH
M.NEW["charcoal"] = SCRATCH
M.ALLOWED.add(SCRATCH)
REFLINE = "#b9b9b9"        # linear references and History Mean lines: light gray, set apart from the black Scratch
if REFLINE in M.BASE_MAP or SCRATCH in M.BASE_MAP or any(c in M.BASE_MAP for c in ARMS.values()):
    raise SystemExit("new color is also a source color of the recolor map")
for key in ("ref", "ridge"):
    M.ALLOWED.discard(M.NEW[key])
    for d in (M.BASE_MAP, *M.OVERRIDE.values()):
        for x, y in list(d.items()):
            if y == M.NEW[key]:
                d[x] = REFLINE
    M.NEW[key] = REFLINE
M.ALLOWED.add(REFLINE)
SRC_OF = {"blue": "#257de0", "terra": "#f47230", "celadon": "#00b894", "mauve": "#8e44ad"}
for k, new in ARMS.items():
    M.ALLOWED.discard(M.NEW[k])
    for d in (M.BASE_MAP, *M.OVERRIDE.values()):
        for a, b in list(d.items()):
            if b == M.NEW[k]:
                d[a] = new
    M.NEW[k] = new
    M.BASE_MAP[SRC_OF[k]] = new
    M.ALLOWED.add(new)

SCHEM_BLUE, SCHEM_ORANGE = "#1f5fbf", "#d96800"   # schematics (S6, S7) and S3 highlight: blue and orange
for name in ("figS6_hyperimts", "figS7_tpatchgnn"):
    M.OVERRIDE[name] = dict(M.OVERRIDE.get(name, {}), **{"#f47230": SCHEM_ORANGE, "#257de0": SCHEM_BLUE})
M.OVERRIDE["figS3_screening"] = dict(M.OVERRIDE.get("figS3_screening", {}), **{"#257de0": SCHEM_BLUE})
M.ALLOWED |= {SCHEM_BLUE, SCHEM_ORANGE}

CLS = ("#ececec", "#ffc23d", "#f4a0a8", "#7fb0ee")
for k in ("cls0", "cls1", "cls2", "cls3"):
    M.ALLOWED.discard(M.NEW[k])
M.NEW.update(cls0=CLS[0], cls1=CLS[1], cls2=CLS[2], cls3=CLS[3])
M.ALLOWED |= set(CLS)
M.CLASS = CLS

S4_ENDS = {"blue": "#5b8fd8", "terra": "#f0903c"}   # S4 diverging scale: blue to orange (legend says blue / orange)
_orig_s3_s4 = M.figs_s3_s4


def figs_s3_s4():
    saved = {k: M.NEW[k] for k in S4_ENDS}
    M.NEW.update(S4_ENDS)
    M.ALLOWED.update(S4_ENDS.values())
    try:
        _orig_s3_s4()
    finally:
        M.NEW.update(saved)


M.figs_s3_s4 = figs_s3_s4


def main():
    for f in [HERE / f"{n}.{e}" for n in M.OUTPUTS for e in ("png", "pdf")] + [HERE / "values_log_figs_v59.txt",
                                                                               HERE / "SHA256SUMS.txt"]:
        if f.exists():
            raise SystemExit(f"{f} exists")
    M.main_figures()
    M.figs_s3_s4()
    M.figs_s6_s8()
    missing = (set(M.SRC_PATCHES) | {"fig1 targets", "strata v55"}) - M.USED
    if missing:
        raise SystemExit(f"patches not applied: {missing}")
    used = {c for v in M.RECORD.values() for c in v}
    for c in (*ARMS.values(), SCRATCH, *CLS):
        if c not in used:
            raise SystemExit(f"color {c} not used")
    old = {"#2f63b0", "#b5562b", "#cf72a8", "#d9a520", "#32a188", "#7a3b67", "#afceaf", "#788fa7", "#ce9d98", "#eee7d9", "#f07800", "#c2237e", "#dcc400",
           "#36322e", "#496eab", "#ab663e", "#b5177a", "#999999", "#333333", "#7d766f",
           "#958e86"}
    bad = {n: sorted(old & set(v)) for n, v in M.RECORD.items() if old & set(v)}
    if bad:
        raise SystemExit(f"old colors left: {bad}")
    out = HERE / "values_log_figs_v59.txt"
    M.V.LOG.extend(f"colors {k}: " + " ".join(f"{c}x{n}" for c, n in sorted(v.items())) for k, v in M.RECORD.items())
    out.write_text("\n".join(M.V.LOG) + "\n", encoding="utf-8", newline="\n")
    rel = lambda p: p.relative_to(MS.parents[1]).as_posix()  # noqa: E731
    lines = [f"{M.sha(p)}  {rel(p)}" for p in (SRC, MS / "figures_v54" / "make_figs_v54.py", Path(__file__))]
    lines += [f"{M.sha(p)}  {rel(p)}" for p in sorted(HERE.glob("*.p*")) if p.suffix in (".png", ".pdf")]
    lines.append(f"{M.sha(out)}  {rel(out)}")
    (HERE / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"  {len(M.RECORD)} figures recolored")


if __name__ == "__main__":
    main()
