"""Supplementary Table S12: pretraining stopping and checkpoints of every reported arm, and downstream set sizes.

Input: benchmarks/unified_abc_v1_posthoc12/stop12.json (audit fields only, read on the cluster by
submission/unified_abc_v1_posthoc12/stop12.py), SHA-256 checked. Writes table_s_stop.md next to this script (never
overwritten) and prints the counts used in the text.
Run from the project root: python -B research_reports/unified_design_v1_20261129/table_s_stop_20261213/build_table_stop.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
STOP = (ROOT / "benchmarks/unified_abc_v1_posthoc12/stop12.json",
        "eb7fbadbf51bc065602c55a990d59476fe3cc1efc16c4a5502f342b1f800bb35")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
ARM = {("A", "Ah15"): "With history", ("A", "As15"): "Single visit", ("A", "Af15"): "Whole sequence",
       ("B", "P2p"): "P2", ("B", "P1h15"): "P1", ("B", "P2f"): "P2, whole sequence", ("B", "P1f15"): "P1, whole sequence",
       ("B", "P1h05"): "P1 (5%)", ("B", "P1h50"): "P1 (50%)", ("C", "linked"): "Linked", ("C", "single"): "Single visit"}
OUT = HERE / "table_s_stop.md"


def p(x):
    return f"{x:.0f}" if abs(x - round(x)) < 0.05 else f"{x:.1f}"


LOSS = lambda r: "%.3f" % r["best_normalised_loss"]  # noqa: E731
GAP = lambda r: "%.4f" % r["common_minus_own_best"]  # noqa: E731


def seeds(g, fmt):
    return " / ".join(fmt(r) for r in g)


def main():
    path, want = STOP
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit("stop12.json changed")
    d = json.loads(path.read_text(encoding="utf-8"))
    rows = d["rows"]
    if len(rows) != 132 or any(r["status"] != "stopped" for r in rows):
        raise SystemExit("expected 132 stopped runs")
    groups = {}
    for r in rows:
        groups.setdefault((r["cohort"], r["model"], r["comparison"], r["arm"]), []).append(r)
    a_lines = ["| Cohort | Architecture | Comparison | Arm | S | Selected checkpoint, passes | Updates at stop, passes "
               "| Continued beyond 150 S | Validation loss at the checkpoint, relative to the untrained model |",
               "|---|---|---|---|---:|---|---|---:|---|"]
    c_lines = ["| Cohort | Architecture | Arm | S | Common checkpoint, passes | Arm's own best checkpoint, passes "
               "| Updates at stop, passes | Loss gap, common minus own best | Still improving at stop |",
               "|---|---|---|---:|---|---|---|---|---:|"]
    continued = []
    for (c, m, comp, arm), g in groups.items():
        g = sorted(g, key=lambda r: r["seed"])
        if [r["seed"] for r in g] != [0, 1, 2] or len({r["S"] for r in g}) != 1:
            raise SystemExit(f"{c} {m} {arm}: seeds or S")
        S = g[0]["S"]
        if comp != "C":
            cont = [r["seed"] + 1 for r in g if r["continued"]]
            continued += [(c, m, ARM[comp, arm], s) for s in cont]
            a_lines.append(f"| {c} | {MODEL[m]} | {comp} | {ARM[comp, arm]} | {S} "
                           f"| {seeds(g, lambda r: p(r['best_passes']))} | {seeds(g, lambda r: p(r['updates_passes']))} "
                           f"| {len(cont)} | {seeds(g, LOSS)} |")
        else:
            if any(r["extended"] or r["still_improving"] for r in g):
                raise SystemExit("C pair extended or still improving: revise the text")
            c_lines.append(f"| {c} | {MODEL[m]} | {ARM[comp, arm]} | {S} | {seeds(g, lambda r: p(r['common_passes']))} "
                           f"| {seeds(g, lambda r: p(r['own_best_step'] / r['S']))} | {seeds(g, lambda r: p(r['updates_passes']))} "
                           f"| {seeds(g, GAP)} | 0 |")
    size_lines = ["| Cohort | Test patients per fold | Validation patients | Training patients available | Label sizes |",
                  "|---|---|---:|---|---|"]
    for c, levels in (("HMP2", "8, 16, 32, 48, 64"), ("MSK", "8, 16, 32, 64, 128")):
        v = d["downstream_sizes"][f"{c}_M2"]
        if v != d["downstream_sizes"][f"{c}_TPG"]:
            raise SystemExit("fold sizes differ between architectures")
        t = [x["test"] for x in v.values()]
        tr = [x["training_available"] for x in v.values()]
        va = {x["validation"] for x in v.values()}
        if len(va) != 1 or min(tr) < int(levels.split(", ")[-1]):
            raise SystemExit("validation size or largest label size")
        rng = lambda x: str(min(x)) if min(x) == max(x) else f"{min(x)}–{max(x)}"  # noqa: E731
        size_lines.append(f"| {c} | {rng(t)} | {va.pop()} | {rng(tr)} | {levels} |")
    lines = ["# Supplementary Table S12. Pretraining checkpoints and downstream set sizes", "",
             "Part a. Comparisons A and B: each arm trained and selected separately", "", *a_lines, "",
             "Part b. Comparison C: the two arms trained together and selected at a common checkpoint", "", *c_lines, "",
             "Part c. Downstream sets per fold (15 folds: three repetitions of five-fold cross-validation)", "", *size_lines, "",
             "Values for the three training seeds are separated by slashes. A pass is one sweep through the scheduled "
             "pretraining targets and S is the number of updates in a pass (comparison A: every visit of the pretraining "
             "people is a target; B: one target per eligible person; C: 716 targets per arm). Every run stopped under the "
             "patience rule; none reached the limit of 300 S updates. Continued beyond 150 S: number of seeds whose run was "
             "continued past 150 S updates. Validation loss: mean squared error on the fixed validation panel divided by "
             "that of the untrained model. Loss gap: difference of the arm's validation loss, relative to its untrained "
             "model, between the common checkpoint and its own best checkpoint. Still improving: number of seeds in which "
             "the arm's lowest relative loss after the start of the last patience window was at least 0.01 below the lowest "
             "before it. Training patients available: eligible outer-training patients after removal of the validation "
             "patients; the label sizes are nested prefixes of these patients. Every pretraining run of comparisons A and B "
             "reached all its targets within the first pass. With history and single visit: comparison A, "
             "masked-reconstruction pretraining with or without each person's earlier visits; whole sequence: with every "
             "other visit of the person. P2 and P1: forecasting and masked-reconstruction pretraining with the same history "
             "(comparison B); whole sequence: with every visit of the person; P1 (5%) and P1 (50%): 5% or 50% of target "
             "features masked. Linked and single visit: comparison C."]
    if any(r["comparison"] != "C" and r["covered_at"] != r["S"] for r in rows):
        raise SystemExit("coverage within the first pass does not hold: revise the note")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT.name, hashlib.sha256(text.encode("utf-8")).hexdigest())
    print("continued (cohort, model, arm, seed):", continued)
    ab = [r for r in rows if r["comparison"] != "C"]
    print("A/B runs", len(ab), "max updates passes %.1f" % max(r["updates_passes"] for r in rows))


if __name__ == "__main__":
    sys.exit(main())
