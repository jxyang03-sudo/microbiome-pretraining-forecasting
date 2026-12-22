"""Supplementary Figure S5 (sampling timelines) in the palette of make_figs_v53.py. Its patient-level input stays on
the cluster, so the vector PDF of figures_v20_timeline is recolored by rewriting its fill and stroke color operators;
the geometry is unchanged and checked. History visits in gray-blue, target visits in ochre, windows in light tints
of the same two colors (as history and targets in Figure 1c). Run with the pdf-render environment (PyMuPDF). Never overwrites.
"""
import hashlib
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MS = HERE.parent
S5_PDF = MS / "figures_v20_timeline" / "figS5_sampling_timelines.pdf"
S5_SHA = None
NEW = {"ink": "#1f1c19", "ink2": "#66615b", "grid": "#e8e4de", "line": "#c9c2b8", "pred": "#9c7a42",
       "win_h": "#eef1f6", "win_t": "#f9f3e9", "dot_h": "#6a82a1"}
ALLOWED = set(NEW.values()) | {"#ffffff", "#000000"}
LOG = []


def chromatic(hx):
    r, g, b = (int(hx[i:i + 2], 16) for i in (1, 3, 5))
    return max(r, g, b) - min(r, g, b) > 10


def fig_s5():
    import fitz
    print('input', hashlib.sha256(S5_PDF.read_bytes()).hexdigest())
    m5 = {"#257de0": NEW["dot_h"], "#f47230": NEW["pred"], "#e3eefb": NEW["win_h"], "#fdeadf": NEW["win_t"],
          "#b3b3b3": NEW["line"], "#191919": NEW["ink"], "#666666": NEW["ink2"], "#e6e6e6": NEW["grid"]}
    doc = fitz.open(S5_PDF)
    if len(doc) != 1:
        raise SystemExit("S5: one page expected")
    page = doc[0]
    xrefs = page.get_contents()
    num = r"(\d*\.?\d+)"
    op = re.compile(rf"(?<![\d.]){num}\s+{num}\s+{num}\s+(rg|RG)\b")
    gop = re.compile(rf"(?<![\d.\w]){num}\s+(g|G)\b")             # gray operators
    counts, unknown = {}, set()

    def to_hex(r, g, b):
        return "#%02x%02x%02x" % tuple(int(round(float(x) * 255)) for x in (r, g, b))

    def sub(mt):
        hx = to_hex(*mt.groups()[:3])
        if hx in m5:
            counts[hx] = counts.get(hx, 0) + 1
            r, g, b = (int(m5[hx][i:i + 2], 16) / 255 for i in (1, 3, 5))
            return f"{r:.6f} {g:.6f} {b:.6f} {mt.group(4)}"
        if chromatic(hx):
            unknown.add(hx)
        return mt.group(0)

    def gsub(mt):
        hx = to_hex(mt.group(1), mt.group(1), mt.group(1))
        if hx in m5:
            counts[hx] = counts.get(hx, 0) + 1
            r, g, b = (int(m5[hx][i:i + 2], 16) / 255 for i in (1, 3, 5))
            return f"{r:.6f} {g:.6f} {b:.6f} {'rg' if mt.group(2) == 'g' else 'RG'}"
        return mt.group(0)

    before = page.get_drawings()
    for x in xrefs:
        s = doc.xref_stream(x).decode("latin-1")
        doc.update_stream(x, gop.sub(gsub, op.sub(sub, s)).encode("latin-1"))
    # nested form XObjects (matplotlib draws markers as XObjects)
    for xo in page.get_xobjects():
        s = doc.xref_stream(xo[0]).decode("latin-1")
        doc.update_stream(xo[0], gop.sub(gsub, op.sub(sub, s)).encode("latin-1"))
    if unknown:
        raise SystemExit(f"S5: unmapped colors {sorted(unknown)}")
    if not counts.get("#257de0") or not counts.get("#f47230"):
        raise SystemExit(f"S5: color operators not found {counts}")
    after = fitz.open("pdf", doc.tobytes())[0].get_drawings()
    if len(before) != len(after) or any(a["rect"] != b["rect"] for a, b in zip(before, after)):
        raise SystemExit("S5: geometry changed")
    out = HERE / "figS5_sampling_timelines.pdf"
    if out.exists():
        raise SystemExit(f"{out} exists")
    doc.save(out, garbage=3, deflate=True)
    left = {to_hex(*c["fill"]) for c in after if c.get("fill")} | {to_hex(*c["color"]) for c in after if c.get("color")}
    bad = sorted(c for c in left if chromatic(c) and c not in ALLOWED)
    if bad:
        raise SystemExit(f"S5: colors outside the palette remain: {bad}")
    LOG.append(f"figS5: color operators rewritten {counts}; {len(after)} drawings, geometry unchanged")
    fitz.open(out)[0].get_pixmap(dpi=300).save(HERE / "figS5_sampling_timelines.png")




if __name__ == "__main__":
    fig_s5()
    print("\n".join(LOG))
    for f in ("figS5_sampling_timelines.pdf", "figS5_sampling_timelines.png"):
        print(hashlib.sha256((HERE / f).read_bytes()).hexdigest(), f)
