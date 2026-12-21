"""Step 2 of the sampling-timeline figure (runs on the cluster; only the figure and an aggregate log leave the cluster).

Supplementary Figure S5: one row per forecasting patient, one point per sampling day; history visits (model input)
and target visits in the colors of Figure 1c; patients sorted by the day of their last visit, then by the day of
their first visit (an ordering that uses visit times only). The aggregate log repeats the Table 1 visit statistics
so that the extracted days can be checked against the manuscript.

Run with the cluster's Anaconda module (matplotlib), from the folder that holds timeline_days.json:
    module load Anaconda3/2023.07-2; python -B <this file> <folder>
"""
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
SHADE_H, SHADE_T = "#e3eefb", "#fdeadf"
XLIM = {"HMP2": (-8, 428), "MSK": (-33, 87)}
XTICKS = {"HMP2": (0, 56, 140, 280, 420), "MSK": (-30, 0, 28, 56, 84)}
XLABEL = {"HMP2": "Day (0 = study week 0)", "MSK": "Day (0 = first transplant)"}


def q(v):
    a = np.percentile(v, [25, 50, 75])
    return f"{a[1]:.1f} ({a[0]:.1f}-{a[2]:.1f}); range {min(v)}-{max(v)}"


def summary(name, rows):
    nh = [len(r["history"]) for r in rows]
    nt = [len(r["target"]) for r in rows]
    gap_h = [float(np.median(np.diff(r["history"]))) for r in rows]
    to_t = [float(np.median(np.array(r["target"]) - max(r["history"]))) for r in rows]
    return [f"{name}: patients {len(rows)}; history visits {sum(nh)}, target visits {sum(nt)}",
            f"{name}: history visits per patient {q(nh)}",
            f"{name}: target visits per patient {q(nt)}",
            f"{name}: days between consecutive history visits (within-patient median) {q(gap_h)}",
            f"{name}: days from last history visit to targets (within-patient median) {q(to_t)}"]


def main():
    folder = Path(sys.argv[1])
    data = json.loads((folder / "timeline_days.json").read_text(encoding="utf-8"))
    for name in ("png", "pdf"):
        if (folder / f"figS5_sampling_timelines.{name}").exists():
            sys.exit("output exists")
    log = [f"input timeline_days.json sha256 {hashlib.sha256((folder / 'timeline_days.json').read_bytes()).hexdigest()}"]
    plt.rcParams.update({"font.size": 8.5, "font.family": "DejaVu Sans", "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 7.4))
    for ax, name, tag in zip(axes, ("HMP2", "MSK"), ("a", "b")):
        d = data[name]
        rows = sorted(d["rows"], key=lambda r: ((r["target"][-1]), r["history"][0], len(r["history"]) + len(r["target"])))
        log += summary(name, rows) + [f"{name}: visits outside both windows (not used): {d['unused_visits']}",
                                      f"{name}: content digest {d['content_digest']}"]
        n = len(rows)
        h_lo, h_hi = d["history_window"]
        t_lo = d["target_window"][0]
        t_hi = min(d["target_window"][1], XLIM[name][1])
        ax.axvspan(h_lo, h_hi, color=SHADE_H, zorder=0, lw=0)
        ax.axvspan(t_lo - 0.5, t_hi, color=SHADE_T, zorder=0, lw=0)
        ms = 7 if n < 150 else 4.5
        for i, r in enumerate(rows):
            y = i
            allv = r["history"] + r["target"]
            ax.plot([allv[0], allv[-1]], [y, y], color="#b3b3b3", lw=0.5, zorder=1)
            ax.scatter(r["history"], [y] * len(r["history"]), s=ms, color=BLUE, lw=0, zorder=3)
            ax.scatter(r["target"], [y] * len(r["target"]), s=ms, color=ORANGE, lw=0, zorder=3)
        ax.set_ylim(-1, n)
        ax.set_yticks([])
        ax.set_xlim(*XLIM[name])
        ax.set_xticks(XTICKS[name])
        ax.set_xlabel(XLABEL[name])
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.set_title(f"{tag}   {name} (n = {n})", fontsize=9, loc="left")
        ax.axvline(0, color=INK2, lw=0.6, ls=":", zorder=2)
    axes[0].set_ylabel("Forecasting patients, sorted by the day of the last visit")
    hs = [plt.Line2D([], [], ls="none", marker="o", ms=5, color=BLUE),
          plt.Line2D([], [], ls="none", marker="o", ms=5, color=ORANGE),
          plt.Rectangle((0, 0), 1, 1, color=SHADE_H), plt.Rectangle((0, 0), 1, 1, color=SHADE_T)]
    fig.legend(hs, ["History visit (model input)", "Target visit (forecast)", "History window", "Target window"],
               loc="lower center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.005))
    fig.subplots_adjust(left=0.07, right=0.98, top=0.95, bottom=0.11, wspace=0.12)
    for ext in ("png", "pdf"):
        fig.savefig(folder / f"figS5_sampling_timelines.{ext}", dpi=300)
    out = folder / "values_log_timeline.txt"
    with open(out, "x", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(log) + "\n")
    print("\n".join(log))


if __name__ == "__main__":
    main()
