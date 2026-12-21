"""Schematic architecture diagrams for Additional file 1: Figure S6 (HyperIMTS) and Figure S7 (t-PatchGNN).

Version for manuscript v29, copied from figures_v25_architecture. Changes: in the first layer of HyperIMTS, query
nodes take part in the hyperedge updates (their mask entry is 1e-8, and only zero entries are masked out); the
forecasting heads output the standardized prediction z-hat, which is transformed back to the CLR scale.

Schematics only: no data are plotted. The steps follow the implementations used in the study
(benchmarks/hmp2_pretrain_v1/hyperimts_port.py and models.py; benchmarks/unified_abc_v1/models.py with
benchmarks/tpatchgnn_pilot_v1/models.py). Palette as in figures_v17 (blue, orange, grays).
Outputs are written next to this script as PNG and PDF and are never overwritten.
Run: python -B make_architecture_figures.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

HERE = Path(__file__).resolve().parent
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE = "#257de0", "#f47230"
CELL, LIGHTB, LIGHTO, LIGHTG = "#9dc8f7", "#eef5fd", "#fdf1ea", "#f3f3f3"


def style():
    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "text.color": INK,
                         "mathtext.fontset": "dejavusans"})


def save(fig, name):
    for ext in ("png", "pdf"):
        out = HERE / f"{name}.{ext}"
        if out.exists():
            raise SystemExit(f"{out} exists")
        fig.savefig(out, dpi=300)
    plt.close(fig)


def canvas(w, h):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def step(ax, x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec=INK2, lw=0.9))
    ax.text(x + 0.12, y + h - 0.12, title, ha="left", va="top", fontsize=8.5, fontweight="bold")
    ax.text(x + 0.12, y + h - 0.36, body, ha="left", va="top", fontsize=7.8, linespacing=1.35)


def arrow(ax, x0, y0, x1, y1, ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, color=INK2, lw=1.0,
                                 linestyle=ls, connectionstyle=f"arc3,rad={rad}"))


def bracket(ax, x, y0, y1, label):
    ax.plot([x, x + 0.08, x + 0.08, x], [y0, y0, y1, y1], color=INK2, lw=0.9)
    ax.text(x + 0.16, (y0 + y1) / 2, label, ha="left", va="center", fontsize=7.8, color=INK2, rotation=90)


def panel(ax, x, y, letter, title):
    ax.text(x, y, letter, fontsize=11, fontweight="bold", va="baseline")
    ax.text(x + 0.25, y, title, fontsize=10, va="baseline")


# ---------------------------------------------------------------- Figure S6: HyperIMTS
def fig_hyperimts():
    W, H = 7.2, 8.9
    fig, ax = canvas(W, H)
    panel(ax, 0.1, H - 0.35, "a", "Hypergraph of one patient")
    # grid of nodes: 4 feature rows x (3 history visits + 1 query time)
    xs, ys = [1.7, 2.6, 3.5, 4.9], [7.85, 7.3, 6.75, 5.95]
    rows = ["feature 1", "feature 2", "feature 3", "feature p"]
    ax.add_patch(FancyBboxPatch((1.35, ys[1] - 0.2), 3.9, 0.4, boxstyle="round,pad=0,rounding_size=0.18",
                                fc=LIGHTO, ec=ORANGE, lw=0.9, zorder=0))
    for x in xs:
        ax.add_patch(FancyBboxPatch((x - 0.22, ys[-1] - 0.3), 0.44, ys[0] - ys[-1] + 0.6,
                                    boxstyle="round,pad=0,rounding_size=0.18", fc="none", ec=BLUE, lw=0.9,
                                    ls="-" if x != xs[-1] else (0, (3, 2))))
    for r, (y, lab) in enumerate(zip(ys, rows)):
        ax.text(1.1, y, lab, ha="right", va="center", fontsize=8)
        for c, x in enumerate(xs):
            query = c == len(xs) - 1
            ax.add_patch(Circle((x, y), 0.12, fc="white" if query else CELL, ec=ORANGE if query else INK2, lw=0.9,
                                zorder=3))
            if query:
                ax.text(x, y, "?", ha="center", va="center", fontsize=7, color=ORANGE, zorder=4)
    ax.text(1.1, (ys[2] + ys[3]) / 2 + 0.02, "⋮", ha="right", va="center", fontsize=10)
    for c, x in enumerate(xs):
        ax.text(x, ys[-1] - 0.5, ["$t_{i1}$", "$t_{i2}$", "$t_{i3}$", "$t$"][c], ha="center", va="top", fontsize=8.5)
    ax.text(2.6, ys[-1] - 0.85, "history visits", ha="center", va="top", fontsize=8, color=INK2)
    ax.text(4.9, ys[-1] - 0.85, "query time", ha="center", va="top", fontsize=8, color=INK2)
    # legend
    lx = 5.55
    ax.add_patch(Circle((lx, 7.85), 0.1, fc=CELL, ec=INK2, lw=0.9))
    ax.text(lx + 0.22, 7.85, "observed cell (node)", va="center", fontsize=7.8)
    ax.add_patch(Circle((lx, 7.45), 0.1, fc="white", ec=ORANGE, lw=0.9))
    ax.text(lx + 0.22, 7.45, "query node: one per\nfeature at the query time", va="center", fontsize=7.8)
    ax.add_patch(Rectangle((lx - 0.1, 6.8), 0.2, 0.3, fc="none", ec=BLUE, lw=0.9))
    ax.text(lx + 0.22, 6.95, "temporal hyperedge:\nall cells of one visit", va="center", fontsize=7.8)
    ax.add_patch(Rectangle((lx - 0.14, 6.27), 0.28, 0.2, fc=LIGHTO, ec=ORANGE, lw=0.9))
    ax.text(lx + 0.22, 6.37, "variable hyperedge:\nall cells of one feature", va="center", fontsize=7.8)

    panel(ax, 0.1, 4.55, "b", "Computation")
    x0, w = 0.35, 5.0
    boxes = [
        (3.55, "Initialization",
         "node: (standardized value, query indicator) → linear layer;\n"
         "temporal hyperedge: embedding of the visit or query time;\n"
         "variable hyperedge: learned embedding of the feature", LIGHTB),
        (2.6, "Hyperedge update",
         "each temporal and variable hyperedge attends to its member\n"
         "nodes, query nodes included", LIGHTB),
        (1.65, "Node update",
         "each node attends to all nodes of the patient, using the\n"
         "representations of its temporal and variable hyperedges;\n"
         "in the last layer, variable hyperedges also attend to one another", LIGHTB),
        (0.35, "Forecasting head",
         r"$\hat z_{ij}(t)$ = linear layer applied to [query node of feature $j$" "\n"
         r"at time $t$; temporal hyperedge of $t$; variable hyperedge of $j$]", LIGHTO),
    ]
    hb = 0.85
    for y, title, body, fc in boxes:
        step(ax, x0, y, w, hb, title, body, fc)
    for ya, yb in ((3.55, 2.6 + hb), (2.6, 1.65 + hb), (1.65, 0.35 + hb)):
        arrow(ax, x0 + w / 2, ya, x0 + w / 2, yb)
    ax.add_patch(FancyArrowPatch((x0 + w + 0.03, 2.07), (x0 + w + 0.03, 3.02), arrowstyle="-|>", mutation_scale=9,
                                 color=INK2, lw=1.0, connectionstyle="arc3,rad=0.7"))
    ax.text(x0 + w + 0.5, 2.55, "2 layers", ha="left", va="center", fontsize=7.8, color=INK2)
    bracket(ax, 6.65, 1.65, 4.4, "encoder (pretrained or random)")
    bracket(ax, 6.65, 0.35, 1.2, "new head")
    save(fig, "figS6_hyperimts")


# ---------------------------------------------------------------- Figure S7: t-PatchGNN
def fig_tpatchgnn():
    W, H = 7.2, 9.45
    fig, ax = canvas(W, H)
    panel(ax, 0.1, H - 0.35, "a", "Patches of one patient")
    x_lo, x_hi, n_patch, n_hist = 1.3, 6.5, 8, 4
    pw = (x_hi - x_lo) / n_patch
    ys = [8.2, 7.75, 7.3, 6.65]
    labels = ["feature 1", "feature 2", "feature 3", "feature p"]
    visits = [x_lo + 0.25 * pw, x_lo + 0.8 * pw, x_lo + 1.55 * pw, x_lo + 2.3 * pw, x_lo + 3.7 * pw]
    for k in range(n_patch):
        x = x_lo + k * pw
        empty = k >= n_hist
        ax.add_patch(Rectangle((x, ys[-1] - 0.25), pw, ys[0] - ys[-1] + 0.5, fc=LIGHTG if empty else "white",
                               ec=INK2, lw=0.7))
        ax.text(x + pw / 2, ys[0] + 0.33, f"patch {k + 1}" if k < 3 or k == n_patch - 1 else ("…" if k == 3 else ""),
                ha="center", va="bottom", fontsize=7.2, color=INK2)
    for y, lab in zip(ys, labels):
        ax.text(x_lo - 0.15, y, lab, ha="right", va="center", fontsize=8)
        for x in visits:
            ax.add_patch(Circle((x, y), 0.075, fc=CELL, ec=INK2, lw=0.8, zorder=3))
    ax.text(x_lo - 0.15, (ys[2] + ys[3]) / 2 + 0.02, "⋮", ha="right", va="center", fontsize=10)
    ya = ys[-1] - 0.45
    ax.annotate("", xy=(x_hi + 0.25, ya), xytext=(x_lo, ya), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.9))
    ax.text(x_hi + 0.3, ya, "time", va="center", fontsize=7.8, color=INK2)
    xq = x_lo + 6.4 * pw
    ax.plot([xq, xq], [ys[-1] - 0.25, ys[0] + 0.25], color=ORANGE, lw=1.2, ls=(0, (3, 2)))
    ax.text(xq, ya - 0.12, "query time $t$", ha="center", va="top", fontsize=7.8, color=ORANGE)
    ax.text(x_lo + n_hist * pw / 2, ya - 0.12, "history window", ha="center", va="top", fontsize=7.8)
    ax.text(x_lo + 0.05, ya - 0.5,
            "Patches are fixed time windows (4 weeks in HMP2, 15 patches; 15 days in MSK, 8 patches) that can hold\n"
            "different numbers of visits. They cover the whole downstream window, so the patches after the history\n"
            "window (gray) are empty in downstream inputs.", ha="left", va="top", fontsize=7.6, color=INK2,
            linespacing=1.35)

    panel(ax, 0.1, 4.75, "b", "Computation")
    x0, w, hb = 0.35, 5.6, 0.72
    boxes = [
        (3.75, "Within each patch, for each feature",
         "each observation (standardized value, learnable embedding of its time) receives weights\n"
         "generated from the observations themselves; their weighted sum gives the patch vector", LIGHTB),
        (2.85, "Across patches, for each feature",
         "one Transformer layer over the patch vectors of the feature", LIGHTB),
        (1.95, "Across features, within each patch",
         "graph convolution on a feature graph whose edge weights come from learned feature\n"
         "embeddings adjusted by the patch vectors (time-adaptive graph)", LIGHTB),
        (1.05, "For each feature",
         r"concatenate the patch vectors → linear layer → feature representation $h_{ij}$", LIGHTB),
        (0.15, "Forecasting head",
         r"$\hat z_{ij}(t)$ = MLP([$h_{ij}$; embedding of the query time $t$])", LIGHTO),
    ]
    for y, title, body, fc in boxes:
        step(ax, x0, y, w, hb, title, body, fc)
    for (ya, *_), (yb, *_) in zip(boxes, boxes[1:]):
        arrow(ax, x0 + w / 2, ya, x0 + w / 2, yb + hb)
    bracket(ax, 6.65, 1.05, 4.47, "encoder (pretrained or random)")
    bracket(ax, 6.65, 0.15, 0.87, "new head")
    save(fig, "figS7_tpatchgnn")


if __name__ == "__main__":
    style()
    fig_hyperimts()
    fig_tpatchgnn()
