"""Figure 4 for manuscript v33 (written next to this script as PNG and PDF; never overwritten).

Drawn by fig_linear of figures_v17/make_figures_v17.py (hash-checked, loaded via importlib; its main() is not run) from
Table S4 of supplement_v33.md (hash-checked; supplement_v16.md, the input of v17, is no longer in the folder, and the
Table S4 values are unchanged since then; the new image is compared pixel by pixel with the v17 image, and only the note
row may differ), with one change: the note under the panels says "neural network model" instead of
"neural model", following the advisor's comment on the wording. No number or mark changes.

Run: python -B make_fig4_v33.py
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")

HERE = Path(__file__).resolve().parent
V17 = HERE.parent / "figures_v17" / "make_figures_v17.py"
V17_SHA = "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"
SUPP = HERE.parent / "supplement_v33.md"
SUPP_SHA = "3bbab1ee21319eb87a1daf446bc9780c2f92290cb8cb1289308d320ffb533a26"
OLD = "Below zero: the neural model has the lower error."
NEW = "Below zero: the neural network model has the lower error."


def main():
    if hashlib.sha256(V17.read_bytes()).hexdigest() != V17_SHA:
        raise SystemExit("figures_v17 script changed")
    spec = importlib.util.spec_from_file_location("figures_v17_helpers", V17)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    if hashlib.sha256(SUPP.read_bytes()).hexdigest() != SUPP_SHA:
        raise SystemExit("supplement_v33.md changed")
    note, seen = H.note, []

    def note_v33(fig, text, *a, **k):
        if not text.startswith(OLD):
            raise SystemExit("unexpected note text")
        seen.append(1)
        return note(fig, NEW + text[len(OLD):], *a, **k)

    H.note, H.HERE = note_v33, HERE
    H.style()
    H.fig_linear(SUPP.read_text(encoding="utf-8"))
    if seen != [1]:
        raise SystemExit("note not replaced")


if __name__ == "__main__":
    sys.exit(main())
