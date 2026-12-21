"""Supplementary table of the 120 main-line contrasts (lines A and B) with intervals, p and BH q.

Reads benchmarks/unified_abc_v1_posthoc8/bh8.json (SHA-256 checked) and writes one Markdown table next to this script;
refuses to overwrite. Run from the project root: python -B research_reports/.../build_table_s_main.py
"""
import hashlib
import json
from pathlib import Path
import sys

SRC = Path("benchmarks/unified_abc_v1_posthoc8/bh8.json")
SRC_SHA256 = "315d3ad99ae0e69faab907f4f9b4c6887a80ecfab442021347b1633c81668a3a"
OUT = Path(__file__).with_name("table_s_main_contrasts.md")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
ARM = {"Ah15": "With history", "As15": "Single visit", "P2p": "P2", "P1h15": "P1", "Scratch": "Scratch"}
SECOND = {"As15": "single visit"}                  # lower case after the minus sign
LINE = {"A": "A: with history vs. single visit", "B": "B: P2 vs. P1"}


def fmt_p(v):
    return "<0.001" if v < 0.001 else f"{v:.3f}"


def signed(v, nd=3):
    s = f"{v:.{nd}f}"
    if s.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"                        # rounds to zero: no sign
    return s.replace("-", "−") if s.startswith("-") else ("+" + s if v > 0 else s)


def main():
    raw = SRC.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_SHA256:
        raise SystemExit(f"{SRC} changed")
    d = json.loads(raw)
    rows = d["rows"]
    if d["family_size"] != 120 or len(rows) != 120:
        raise SystemExit("Expected 120 rows")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    lines = ["# Supplementary Table S[y]. Paired comparisons of the main analysis (comparisons A and B)", "",
             "| Cohort | Comparison | Architecture | Labeled patients | Contrast | Difference (95% CI) | % of Scratch "
             "| Patients with lower error, % | p | q |",
             "|---|---|---|---:|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lo, hi = r["ci95"]
        lines.append(
            f"| {r['cohort']} | {LINE[r['line']]} | {MODEL[r['model']]} | {r['level']} "
            f"| {ARM[r['first']]} − {SECOND.get(r['second'], ARM[r['second']])} "
            f"| {signed(r['mean_difference'])} ({signed(lo)} to {signed(hi)}) "
            f"| {signed(r['relative_pct_of_scratch'], 1)} | {round(100 * r['share_first_better'])} "
            f"| {fmt_p(r['p'])} | {fmt_p(r['q_bh'])} |")
    lines += ["",
              "Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the paired difference in patient-level "
              "CLR mean squared error, first arm minus second arm; negative values indicate lower error for the first arm. "
              "Each patient's error was averaged over three training seeds within each of three outer repetitions and then "
              "over repetitions. 95% CI: percentile interval from 2,000 patient-bootstrap resamples. % of Scratch: the "
              "difference as a percentage of the Scratch error at the same cohort, architecture and label size. Patients "
              "with lower error: share of test patients for whom the first arm had lower error. p: two-sided sign-flip test "
              "of the patient-level differences with 20,000 random sign vectors; the smallest attainable value is "
              "1/20,001. q: Benjamini–Hochberg adjustment applied once to all 120 contrasts in this table. With history and "
              "single visit: masked-reconstruction pretraining (15% of features masked) with or without the patient's "
              "earlier visits as context. P2: forecasting pretraining. P1: masked-reconstruction pretraining with the same "
              "earlier visits. Scratch: no pretraining. Labeled patients: labeled training patients per fold. The cohorts "
              "use different feature panels, so differences are not comparable between cohorts. Exploratory analysis."]
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT, hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    sys.exit(main())
