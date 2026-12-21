"""Supplementary Table S10, version 2: mask rate, from the pairing-checked recomputation (posthoc10/mask10.json).

Gates: mask10.json has its recorded SHA-256; every point estimate (macro MSE of each arm, mean difference, percentage of
Scratch, share of patients) equals the earlier quick view (view_20261210/mask_*.json) to a relative 1e-9, so only the
intervals changed. Writes table_s10_mask_rate_v2.md next to this script (never overwritten) and prints, for the text,
which intervals exclude zero.
Run from the project root: python -B research_reports/unified_design_v1_20261129/table_s10_v2_20261213/build_s10_v2.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
U = HERE.parent
ROOT = U.parents[1]
MASK10 = (ROOT / "benchmarks/unified_abc_v1_posthoc10/mask10.json",
          "8922f6383e66a20685cbe44d3cd1b5ecc6f20c39a25536bbe2792ea85abbe4aa")      # synced once, 2026-12-13
VIEW = U / "view_20261210"
VIEW_SHA = {"HMP2_M2": "f97725e137febe4bbe2ae5c98f735f1ef18b34181d1b98bb0016637596ec535f",
            "HMP2_TPG": "37a0f167189def74d9d9977b2e874ab6caec319039ac5cdef69bcad9ec780aa5",
            "MSK_M2": "4b29b1a83d5abf017409a47b295ae66ea0f129ddb129094e8bf7c67966bb5ea9",
            "MSK_TPG": "4c18d1b760cf864fe6cb21aeedc4dab1e8706fbf583b9dbf4d3e2334a11d1883"}
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
SHORT = {"Scratch": "Scratch", "P2p": "P2", "P1h15": "P1", "P1h05": "P1 (5%)", "P1h50": "P1 (50%)"}
ROWS = (("P2p", "P1h15"), ("P2p", "P1h05"), ("P2p", "P1h50"), ("P1h05", "P1h15"), ("P1h50", "P1h15"),
        ("P1h05", "Scratch"), ("P1h50", "Scratch"))
OUT = HERE / "table_s10_mask_rate_v2.md"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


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
    path, want = MASK10
    if want is None or sha(path) != want:
        raise SystemExit("mask10.json: hash not recorded or changed")
    new = json.loads(path.read_text(encoding="utf-8"))
    lines = ["# Supplementary Table S10. Masking rate of masked-reconstruction pretraining (comparison B)", "",
             "| Cohort | Architecture | Labeled patients | Contrast | Difference (95% CI) | % of Scratch (95% CI) "
             "| Patients with lower error for the first arm, % |",
             "|---|---|---:|---|---|---|---:|"]
    hits = []
    for key, vsha in VIEW_SHA.items():
        if sha(VIEW / f"mask_{key}.json") != vsha:
            raise SystemExit(f"mask_{key}.json changed")
        view = json.loads((VIEW / f"mask_{key}.json").read_text(encoding="utf-8"))
        st = new["settings"][key]
        c, m = st["cohort"], st["model"]
        for lv in ("8", "64"):
            row, old = st["levels"][lv], view["levels"][lv]
            if row["n_test_patients"] != old["n_patients"]:
                raise SystemExit("patient count differs from the quick view")
            for arm in ("Scratch", "P2p", "P1h15", "P1h05", "P1h50"):
                if not same(row["macro_mse"][arm][0], old["macro_mse"][arm]):
                    raise SystemExit(f"{key} {lv} {arm}: macro MSE differs from the quick view")
            got = {(x["first"], x["second"]): x for x in row["contrasts"]}
            for x in old["contrasts"]:
                y = got[x["first"], x["second"]]
                for a, b in (("mean_difference", "mean_difference"), ("relative_pct_of_scratch", "relative_pct"),
                             ("share_first_better", "share_first_better")):
                    if not same(y[a], x[b]):
                        raise SystemExit(f"{key} {lv} {x['first']} - {x['second']}: {a} differs from the quick view")
            for a, b in ROWS:
                y = got[a, b]
                lines.append(f"| {c} | {MODEL[m]} | {lv} | {SHORT[a]} − {SHORT[b]} | {ci(y['mean_difference'], *y['ci95'])} "
                             f"| {ci(y['relative_pct_of_scratch'], *y['relative_pct_ci95'], nd=1)} "
                             f"| {round(100 * y['share_first_better'])} |")
                lo, hi = y["ci95"]
                rlo, rhi = y["relative_pct_ci95"]
                side = "below" if hi < 0 else "above" if lo > 0 else "crosses"
                if (rhi < 0) != (hi < 0) or (rlo > 0) != (lo > 0):
                    print("NOTE: absolute and relative intervals disagree on zero:", key, lv, a, b)
                hits.append((key, lv, f"{a} - {b}", side, round(y["relative_pct_of_scratch"], 2), round(rlo, 2),
                             round(rhi, 2)))
    if len(lines) != 4 + 56:
        raise SystemExit("S10: expected 56 rows")
    lines += ["", "P1 (5%), P1 and P1 (50%): masked-reconstruction pretraining with each person's history up to the cut-off "
              "and the target visit with 5%, 15% or 50% of its features masked; the masked sets are nested. P2: forecasting "
              "pretraining with the same history. Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the "
              "paired difference in patient-level CLR mean squared error, first arm minus second; negative values indicate "
              "lower error for the first arm. The percentage is relative to the Scratch error at the same label size. Each "
              "patient's error was averaged over three training seeds within each of three outer repetitions and then over "
              "repetitions. Intervals: percentiles of 2,000 patient-bootstrap resamples, the same resamples as in the main "
              "analysis, so the P2 − P1 rows equal Supplementary Table S2. Labeled patients: labeled training patients per "
              "fold. Exploratory analysis, not adjusted for multiplicity and not tested. The cohorts use different feature "
              "panels, so values are not comparable between cohorts."]
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT.name, hashlib.sha256(text.encode("utf-8")).hexdigest())
    for h in hits:
        print(*h, sep="\t")


if __name__ == "__main__":
    sys.exit(main())
