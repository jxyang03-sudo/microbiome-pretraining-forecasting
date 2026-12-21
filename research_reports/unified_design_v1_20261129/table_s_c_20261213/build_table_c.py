"""Supplementary table of comparison C (fixed pretraining visit budget), from posthoc11/c_frozen.json.

Gates: c_frozen.json and the frozen learning curves (report.curves, frozen stats.load_all) have their recorded SHA-256;
the macro MSE of Scratch, linked and single at every cohort, model and level, and the change of each arm relative to
Scratch, equal the frozen learning curves to a relative 1e-9 (independent read of the same archives). Writes
table_s_c.md next to this script (never overwritten) and prints, for the text, every contrast with its interval.
Run from the project root: python -B research_reports/unified_design_v1_20261129/table_s_c_20261213/build_table_c.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
U = HERE.parent
ROOT = U.parents[1]
C_JSON = (ROOT / "benchmarks/unified_abc_v1_posthoc11/c_frozen.json",
          "099e54fc9d0d4b2f0d3165114c8df8f63fdfb0b60c612b4fe76f4fca2607da85")
CURVES = (U / "learning_curves_20261208/curves_frozen.json",
          "a23d3f55e941c4a3a5a3126d6e8e1ba5830ec93e97bcb7dac0347bbc67a13e58")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
NAME = {"linked": "Linked", "single": "Single visit", "Scratch": "Scratch", "linked_own": "Linked",
        "single_own": "Single visit"}
MAIN = (("linked", "single"), ("linked", "Scratch"), ("single", "Scratch"))
OWN = (("linked_own", "single_own"), ("linked_own", "Scratch"), ("single_own", "Scratch"))
OUT = HERE / "table_s_c.md"


def load(path, want):
    if hashlib.sha256(path.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{path.name} changed")
    return json.loads(path.read_text(encoding="utf-8"))


def s(v, nd=3):
    t = f"{v:.{nd}f}"
    if t.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"
    return t.replace("-", "−") if t.startswith("-") else "+" + t


def ci(v, lo, hi, nd=3):
    return f"{s(v, nd)} ({s(lo, nd)} to {s(hi, nd)})"


def same(a, b):
    return abs(a - b) <= 1e-9 * max(1.0, abs(b))


def main():
    cf, curves = load(*C_JSON), load(*CURVES)
    ref = {(r["cohort"], r["model"], r["level"], r["arm"]): r for r in curves["rows"] if r["comparison"] == "C"}
    if len(ref) != 60:
        raise SystemExit("expected 60 C rows in the learning curves")
    part_a, part_b, printed = [], [], []
    for key in ("HMP2_M2", "HMP2_TPG", "MSK_M2", "MSK_TPG"):
        st = cf["settings"][key]
        c, m = st["cohort"], st["model"]
        for lv, row in st["levels"].items():
            mm = row["macro_mse"]
            for arm in ("Scratch", "linked", "single"):
                r = ref[c, m, int(lv), arm]
                if r["n_patients"] != row["n_test_patients"] or not same(mm[arm][0], r["mean_mse"]) \
                        or not same(mm[arm][0] / mm["Scratch"][0] - 1, r["relative"]):
                    raise SystemExit(f"{key} {lv} {arm}: differs from the frozen learning curves")
            by = {(x["first"], x["second"]): x for x in row["contrasts"]}
            for pairs, part in ((MAIN, part_a), (OWN if (("linked_own", "single_own") in by) else (), part_b)):
                for a, b in pairs:
                    x = by[a, b]
                    part.append(f"| {c} | {MODEL[m]} | {lv} | {NAME[a]} − {NAME[b]} "
                                f"| {mm[a][0]:.3f} | {mm[b][0]:.3f} | {ci(x['mean_difference'], *x['ci95'])} "
                                f"| {ci(x['relative_pct_of_scratch'], *x['relative_pct_ci95'], nd=1)} "
                                f"| {round(100 * x['share_first_better'])} |")
                    lo, hi = x["ci95"]
                    printed.append((key, lv, f"{a} - {b}", "below" if hi < 0 else "above" if lo > 0 else "crosses",
                                    round(x["relative_pct_of_scratch"], 2), [round(v, 2) for v in x["relative_pct_ci95"]],
                                    round(100 * x["share_first_better"])))
    if (len(part_a), len(part_b)) != (60, 24):
        raise SystemExit(f"rows {len(part_a)}, {len(part_b)}")
    head = ["| Cohort | Architecture | Labeled patients | Contrast | Error, first | Error, second | Difference (95% CI) "
            "| % of Scratch (95% CI) | Patients with lower error for the first, % |",
            "|---|---|---:|---|---:|---:|---|---|---:|"]
    lines = ["# Supplementary Table S11. Pretraining corpora with a fixed number of visits (comparison C)", "",
             "Part a. Both arms at the common best checkpoint", "", *head, *part_a, "",
             "Part b. Each arm at its own best checkpoint", "", *head, *part_b, "",
             "Linked: masked-reconstruction pretraining on 179 people with four visits each, each target visit seeing the "
             "person's other three sampled visits. Single visit: the same task on 716 people with one visit each, each target "
             "seeing only its own unmasked features. Both corpora contain 716 target visits with the same composition by "
             "source and week. Error: patient-level CLR mean squared error averaged over test patients (HMP2, n = 107; MSK, "
             "n = 210). Difference: mean of the paired patient-level difference, first minus second; negative values "
             "indicate lower error for the first. The percentage is relative to the Scratch error at the same label size. "
             "Each patient's error was averaged over three training seeds within each of three outer repetitions and then "
             "over repetitions. Intervals: percentiles of 2,000 patient-bootstrap resamples, the same resamples as in the "
             "main analysis. Labeled patients: labeled training patients per fold. Exploratory analysis, not adjusted for "
             "multiplicity and not tested. The cohorts use different feature panels, so values are not comparable between "
             "cohorts."]
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT.name, hashlib.sha256(text.encode("utf-8")).hexdigest())
    for p in printed:
        print(*p, sep="\t")


if __name__ == "__main__":
    sys.exit(main())
