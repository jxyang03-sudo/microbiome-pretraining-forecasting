"""Supplementary table of the context sensitivity of comparison B (whole-sequence context, P2f and P1f15).

Reads benchmarks/unified_abc_v1_posthoc9/b_context.json (SHA-256 checked) and writes one Markdown table next to this script;
refuses to overwrite. Run from the project root.
"""
import hashlib
import json
from pathlib import Path
import sys

SRC = Path("benchmarks/unified_abc_v1_posthoc9/b_context.json")
SRC_SHA256 = "27c16df08ca9ee8e770c5d1c017db2d6a5f1a91cdcffac21743aef59d0978011"
OUT = Path(__file__).with_name("table_s_context_b.md")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
NAMES = {("P2f", "P1f15"): "P2 − P1, whole sequence", ("P2f", "Scratch"): "P2, whole sequence − Scratch",
         ("P1f15", "Scratch"): "P1, whole sequence − Scratch", ("P2f", "P2p"): "P2: whole sequence − history only",
         ("P1f15", "P1h15"): "P1: whole sequence − history only",
         ("P2f - P1f15", "P2p - P1h15"): "(P2 − P1, whole sequence) − (P2 − P1, history only)"}


def signed(v, nd):
    s = f"{v:.{nd}f}"
    if s.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"
    return s.replace("-", "−") if s.startswith("-") else "+" + s


def main():
    raw = SRC.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SRC_SHA256:
        raise SystemExit(f"{SRC} changed")
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    d = json.loads(raw)
    lines = ["# Supplementary Table S[z2]. Pretraining context in comparison B", "",
             "| Cohort | Architecture | Labeled patients | Contrast | Difference (95% CI) | % of Scratch (95% CI) "
             "| Patients with lower error, % |",
             "|---|---|---:|---|---|---|---:|"]
    n = 0
    for key in ("HMP2_M2", "HMP2_TPG", "MSK_M2", "MSK_TPG"):
        s = d["settings"][key]
        for lv in sorted(s["levels"], key=int):
            for c in s["levels"][lv]["contrasts"]:
                name = NAMES.get((c["first"], c["second"]))
                if name is None:
                    continue
                lo, hi = c["ci95"]
                rlo, rhi = c["relative_pct_ci95"]
                lines.append(f"| {s['cohort']} | {MODEL[s['model']]} | {lv} | {name} "
                             f"| {signed(c['mean_difference'], 3)} ({signed(lo, 3)} to {signed(hi, 3)}) "
                             f"| {signed(c['relative_pct_of_scratch'], 1)} ({signed(rlo, 1)} to {signed(rhi, 1)}) "
                             f"| {round(100 * c['share_first_better'])} |")
                n += 1
    if n != 120:
        raise SystemExit(f"Expected 120 rows, built {n}")
    lines += ["",
              "P2: forecasting pretraining. P1: masked-reconstruction pretraining (15% of target features masked). History "
              "only: the context comprised the visits up to the cut point of each pretraining example and, for P1, the "
              "unmasked features of the target visit (main analysis). "
              "Whole sequence: the context also included the visits between the cut point and the target visit and the "
              "visits after the target visit. Scratch: no pretraining. In every arm, the downstream models received only "
              "each patient's history visits. Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the "
              "paired difference in patient-level CLR mean squared error, first term minus second term; negative values "
              "indicate lower error for the first term. Each patient's error was averaged over three training seeds within "
              "each of three outer repetitions and then over repetitions. "
              "Intervals: percentiles of 2,000 patient-bootstrap resamples, shared with the main analysis at each cohort, "
              "architecture and label size; the percentage is recomputed in every resample. Labeled patients: labeled "
              "training patients per fold. Sensitivity analysis, exploratory; not adjusted for multiplicity and not tested. "
              "The cohorts use different feature panels, so differences are not comparable between cohorts."]
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT, hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    sys.exit(main())
