"""Supplementary table of the context sensitivity of comparison A (whole-sequence context, Af15).

Reads benchmarks/unified_abc_v1_posthoc9/af15.json (SHA-256 checked) and writes one Markdown table next to this script;
refuses to overwrite. Run from the project root.
"""
import hashlib
import json
from pathlib import Path
import sys

SRC = Path("benchmarks/unified_abc_v1_posthoc9/af15.json")
SRC_SHA256 = "b6a5e2238210f3a5d36b3057ba5ff1c8ec82ab8c0d2fb1352f03a4f94d9a4d8f"
OUT = Path(__file__).with_name("table_s_context_a.md")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
NAMES = {("Af15", "As15"): "Whole sequence − single visit", ("Af15", "Scratch"): "Whole sequence − Scratch",
         ("Ah15", "Af15"): "With history − whole sequence"}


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
    lines = ["# Supplementary Table S[z]. Pretraining context in comparison A", "",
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
    if n != 60:
        raise SystemExit(f"Expected 60 rows, built {n}")
    lines += ["",
              "Whole sequence: masked-reconstruction pretraining (15% of features masked) with all other visits of the "
              "person as context, including visits after the reconstructed visit. With history: the same objective with "
              "only the earlier visits as context (main analysis). Single visit: the visit alone. Scratch: no pretraining. "
              "In every arm, the downstream models received only each patient's history visits. Difference: mean over test "
              "patients (HMP2, n = 107; MSK, n = 210) of the paired difference in patient-level CLR mean squared error, "
              "first arm minus second arm; negative values indicate lower error for the first arm. Each patient's error was "
              "averaged over three training seeds within each of three outer repetitions and then over repetitions. "
              "Intervals: percentiles of 2,000 patient-bootstrap resamples, shared with the main analysis at each cohort, "
              "architecture and label size; the percentage is recomputed in every resample. Labeled patients: labeled "
              "training patients per fold. Sensitivity analysis, exploratory; not adjusted for multiplicity and not tested. "
              "The cohorts use different feature panels, so differences are not comparable between cohorts."]
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT, hashlib.sha256(text.encode("utf-8")).hexdigest())


if __name__ == "__main__":
    sys.exit(main())
