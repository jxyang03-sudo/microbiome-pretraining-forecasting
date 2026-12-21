"""Supplementary Figure S2 for manuscript v35 (PNG and PDF next to this script; never overwritten).

As fig_next_size of figures_v17/make_figures_v17.py (helpers hash-checked and loaded via importlib; its main() is not
run), with the single-visit arm of comparison A added from Table S3 of supplement_v35.md (hash-checked, 240 rows).
The single-visit arm, which did not have lower error than Scratch in any combination, is drawn in gray with a dotted
line so that it is set apart from the three arms pretrained with each person's earlier visits; the other three
series are unchanged.

Run: python -B make_figS2_v35.py
"""
import hashlib
import importlib.util
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
V17 = HERE.parent / "figures_v17" / "make_figures_v17.py"
V17_SHA = "7821e902cb94714efdb3b127943e548f8ad65ed66f33e3d6cfcfff60a28064b4"
SUPP = HERE.parent / "supplement_v35.md"
SUPP_SHA = "9e58120d006ada4f6b0d6fcb4af12a71181b7e3c0dc1aaba1ae7884dca4bbbac"


def main():
    if hashlib.sha256(V17.read_bytes()).hexdigest() != V17_SHA:
        raise SystemExit("figures_v17 script changed")
    if hashlib.sha256(SUPP.read_bytes()).hexdigest() != SUPP_SHA:
        raise SystemExit("supplement_v35.md changed")
    spec = importlib.util.spec_from_file_location("figures_v17_helpers", V17)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    H.HERE = HERE
    H.style()
    H.ARMS["A: single visit"] = ("A: single visit", H.GRAY, "^", ":")
    t = H.rows(H.section(SUPP.read_text(encoding="utf-8"), "### Supplementary Table S3."))
    if len(t) != 240:
        raise SystemExit(f"S3: {len(t)} rows")
    order = ("B: P2", "B: P1", "A: with history", "A: single visit")
    offs = (-0.15, -0.05, 0.05, 0.15)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6), sharey=True)
    for j, c in enumerate(H.COHORTS):
        lv = H.LEVELS[c]
        x = np.arange(len(lv) - 1, dtype=float)
        for i, m in enumerate(H.MODELS):
            ax = axes[i, j]
            ax.axhline(0, color=H.INK2, lw=0.9, zorder=1)
            for arm, dx in zip(order, offs):
                pts = []
                for a, b in zip(lv[:-1], lv[1:]):
                    r, = [r for r in t if r[:5] == [c, m, arm, str(a), str(b)]]
                    pts.append(H.ci(r[6]))
                p = np.array(pts)
                lab, col, mk, ls = H.ARMS[arm]
                H.dodge_plot(ax, x + dx, p[:, 0], p[:, 1], p[:, 2], col, mk, ls)
                H.LOG.append(f"next size {c} {m} {arm}: " + ", ".join(f"{v[0]:+.1f}" for v in pts))
            ax.set_xticks(x, [f"{a} vs. {b}" for a, b in zip(lv[:-1], lv[1:])])
            H.tidy(ax)
            ax.set_title(f"{c} · {m}", fontsize=9, loc="left")
            if i == 1:
                ax.set_xlabel("Training patients per fold: pretrained arm vs. Scratch")
            if j == 0:
                ax.set_ylabel("Difference, % of Scratch error\nat the larger training size")
    hs = [plt.Line2D([], [], color=H.ARMS[a][1], ls=H.ARMS[a][3], marker=H.ARMS[a][2], ms=5, mfc=H.ARMS[a][1],
                     mec="white") for a in order]
    fig.legend(hs, [H.ARMS[a][0] for a in order], loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.995), fontsize=8)
    H.note(fig, "Pretrained arm at one training size minus Scratch at the next larger training size, same test patients. "
           "Below zero: the pretrained arm has the lower error. Bars: 95% patient-bootstrap intervals.")
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    H.save(fig, "figS2_next_training_size")
    (HERE / "values_log_figS2_v35.txt").write_text("\n".join(H.LOG) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    sys.exit(main())
