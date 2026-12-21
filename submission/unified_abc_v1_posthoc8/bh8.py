"""Sign-flip p values and one Benjamini-Hochberg pass over the 120 main-line contrasts (lines A and B).

Family (multiplicity plan of 2026-12-12, written before any p value):
cohort (HMP2, MSK) x line (A, B) x level x model (M2, TPG) x three contrasts per line,
  A: Ah15 - As15, Ah15 - Scratch, As15 - Scratch;  B: P2p - P1h15, P2p - Scratch, P1h15 - Scratch.
Exploratory. Read-only on every run folder; one aggregate JSON written exclusively; no per-patient value.

Per patient: seed mean within repeat, then the mean over the 3 repeats (posthoc6.patient_mean, the fig_data and frozen
convention); paired difference first arm minus second arm. Test: the frozen two-sided sign flip (20,000 draws,
p = (1 + hits) / (1 + draws), zero differences kept), rng = default_rng([SEED, row number]). BH: the helper the frozen
stats module uses. Intervals and relative effects are copied from the pairing-checked figure data (checked_v2), not
recomputed.
Gates (any failure stops the run before writing): every posthoc6.read_setting pairing check; each checked_v2 file has its
recorded SHA-256; for every row the patient count, mean difference and share of patients with lower error of the first
arm equal the checked_v2 values; the family has 120 distinct rows.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path("benchmarks/unified_abc_v1_posthoc8/bh8.json")
CHECKED = Path("benchmarks/unified_abc_v1_posthoc8/checked_v2")
CHECKED_SHA256 = {
    "a_HMP2_M2.json": "99f6941e89832f5c5f55c38877ead77cc00fc9652948ab5e27f6a886c699d36a",
    "a_HMP2_TPG.json": "bcbfdba86ec4966acbc6004c3a36633f0ebb5656ee3bca5d76350c5bcbfed2db",
    "a_MSK_M2.json": "24d4a2a4bcfec2aef4785423658bb45180529f50285287e370bcb178a973adf5",
    "a_MSK_TPG.json": "387113d8f845406d9b44c873dd740928383c7c27f963055cbcf90fe4b453f7f9",
    "b_HMP2_M2.json": "cf6f0a0b720d4935a03dd00e13cadd69eb47c64905080c86f23192dbb9b3f9fb",
    "b_HMP2_TPG.json": "c5527f1e6cc23f1cbb13641feb126d211bba1ee52303cd6daa87301c8d58532c",
    "b_MSK_M2.json": "e49fe7511be6f3ff43edcb3504222f0bd177b3fa4ee4fd6cf661abe09b76151c",
    "b_MSK_TPG.json": "540d6931f9c7215f0937f76ea4d85b04f4f14a251a9b0dc28484a2b52afd71c0",
}
SEED = 2026121201
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
LINES = {"A": (("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch")),
         "B": (("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch"))}
TOL = 1e-9
NOTE = ("Exploratory. One BH family of the 120 main-line patient-level contrasts (lines A and B, both cohorts and models, "
        "all levels), defined before any p value was computed and after the point estimates and intervals were seen. "
        "The test is conditional on the trained models and does not include training variability.")


def family():
    """The 120 rows in numbering order: (cohort, line, level, model, first, second)."""
    rows = [(c, line, lv, m, a, b) for c in COHORTS for line in LINES for lv in LEVELS[c] for m in MODELS
            for a, b in LINES[line]]
    if len(rows) != 120 or len(set(rows)) != 120:
        raise ValueError("The main-line family holds 120 distinct rows")
    return rows


def read_checked(folder=CHECKED, sums=CHECKED_SHA256):
    out = {}
    for name, want in sums.items():
        raw = (Path(folder) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != want:
            raise ValueError(f"{name} changed")
        d = json.loads(raw)
        mode, cohort, model = name[:-5].split("_")
        if (d["mode"], d["cohort"], d["model"]) != (mode, cohort, model):
            raise ValueError(f"{name}: identity differs from its name")
        out[mode.upper(), cohort, model] = d
    return out


def checked_row(checked, cohort, line, level, model, a, b):
    lv = checked[line, cohort, model]["levels"][str(level)]
    hits = [r for r in lv["contrasts"] if (r["first"], r["second"]) == (a, b)]
    if len(hits) != 1:
        raise ValueError(f"{cohort} {line} {level} {model}: contrast {a} - {b} not found once in checked_v2")
    return lv["n_test_patients"], hits[0]


def differences(data, level, a, b, patient_mean):
    ids = sorted(data["Scratch", level])
    for arm in (a, b):
        if sorted(data[arm, level]) != ids:
            raise ValueError(f"{arm} {level}: patients differ from Scratch")
    return np.array([patient_mean(data[a, level][p]) - patient_mean(data[b, level][p]) for p in ids])


def same(x, y, tol=TOL):
    return abs(x - y) <= tol * max(1.0, abs(y))


def build(read, checked, sign_flip, bh, patient_mean):
    """read(cohort, model) -> posthoc6 data layout; returns the 120 rows with p and q."""
    data = {(c, m): read(c, m) for c in COHORTS for m in MODELS}
    rows = []
    for number, (c, line, lv, m, a, b) in enumerate(family()):
        d = differences(data[c, m], lv, a, b, patient_mean)
        n, ref = checked_row(checked, c, line, lv, m, a, b)
        if len(d) != n or not same(float(d.mean()), ref["mean_difference"]) \
                or not same(float(np.mean(d < 0)), ref["share_first_better"]):
            raise ValueError(f"{c} {line} {lv} {m} {a} - {b}: differs from checked_v2")
        p = sign_flip(d, np.random.default_rng([SEED, number]))
        rows.append({"row": number, "cohort": c, "line": line, "level": lv, "model": m, "first": a, "second": b,
                     "n_patients": int(n), "mean_difference": float(d.mean()), "ci95": ref["ci95"],
                     "relative_pct_of_scratch": ref["relative_pct_of_scratch"],
                     "share_first_better": float(np.mean(d < 0)), "zero_differences": int(np.sum(d == 0)), "p": float(p)})
    for r, q in zip(rows, bh([r["p"] for r in rows]), strict=True):
        r["q_bh"] = float(q)
    return rows


def run(out):
    from submission.unified_abc_v1 import common as C
    from submission.unified_abc_v1_detection.decompose import publish
    from submission.unified_abc_v1_posthoc6 import paired6 as P6
    from submission.unified_abc_v1_posthoc7 import strata7 as S7
    from benchmarks.paper1_results_v1.build import bh
    stats = C.module("stats")
    if stats.PERMUTATIONS != 20000:
        raise ValueError("Unexpected frozen permutation count")
    out = Path(out)
    for r in (C.ROOT, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    rows = build(lambda c, m: P6.read_setting(c, m, arms=S7.ARMS7), read_checked(), stats.sign_flip, bh, P6.patient_mean)
    result = {"note": NOTE, "family_size": len(rows), "test": {"sign_flip_draws": stats.PERMUTATIONS, "seed": SEED},
              "checked_v2_sha256": CHECKED_SHA256, "rows": rows}
    blob = json.dumps(json.loads(json.dumps(result, allow_nan=False)), indent=1).encode("utf-8")
    publish(out, blob)
    print(out, hashlib.sha256(blob).hexdigest())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    run(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
