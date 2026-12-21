"""Context sensitivity of comparison A: masked-reconstruction pretraining with all other visits of the person (Af15).

Af15 sees every other visit of the person as context, including visits after the reconstructed visit; Ah15 sees only the
earlier visits; As15 sees the visit alone. Sensitivity analysis, exploratory; estimates and 95% intervals only, no p or q
(multiplicity plan of 2026-12-12, section 3). Read-only on every run folder; one aggregate JSON written exclusively;
no per-patient value.

Per setting (cohort x model): Scratch (frozen run) and Ah15, As15, Af15 (A context runs), 45 tasks each, read through
posthoc6.read_setting (all v2 pairing checks against the frozen Scratch task of the same repeat, fold and seed).
Per patient: seed mean within repeat, then the mean over repeats. Bootstrap exactly as figure_data_20261210/fig_data.py:
one generator per setting with seed 2026121001, one draw matrix of 2,000 x n patients per level in increasing level
order, shared by every arm and contrast of that level. New contrasts: Af15 - As15, Af15 - Scratch, Ah15 - Af15.
Gates (any failure stops the run before writing): every read_setting check; the checked_v2 files have their recorded
SHA-256; the three main-line A contrasts (Ah15 - As15, Ah15 - Scratch, As15 - Scratch) and the macro MSE of Ah15, As15
and Scratch, with their intervals, equal the checked_v2 values of the same setting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path("benchmarks/unified_abc_v1_posthoc9/af15.json")
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
ARM_TAGS = {"Ah15": "A.P1.Ah15", "As15": "A.P1.As15", "Af15": "A.P1.Af15"}
ARMS = ("Ah15", "As15", "Af15", "Scratch")
MAIN = (("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch"))
NEW = (("Af15", "As15"), ("Af15", "Scratch"), ("Ah15", "Af15"))
BOOT, SEED = 2000, 2026121001                                            # fig_data.py
TOL = 1e-12
NOTE = ("Sensitivity analysis of comparison A, exploratory. Af15: masked reconstruction (15% of features) with all other "
        "visits of the person as context, including later visits. Point estimates and 95% patient-bootstrap intervals "
        "only; not part of the main BH family.")


def q(m):
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def summarise(data, levels, patient_mean, boot=BOOT, seed=SEED):
    """data {(arm, level): {pid: {(r, s): mse}}} -> {level: row}; draws as fig_data.py."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        for arm in ARMS:
            if sorted(data[arm, lv]) != ids:
                raise ValueError(f"{arm} {lv}: patients differ from Scratch")
        pm = {arm: np.array([patient_mean(data[arm, lv][p]) for p in ids]) for arm in ARMS}
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        sc = pm["Scratch"][idx].mean(1)
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for arm in ARMS:
            m = pm[arm][idx].mean(1)
            row["macro_mse"][arm] = [float(pm[arm].mean()), *q(m)]
        for a, b in (*MAIN, *NEW):
            d = pm[a] - pm[b]
            m = d[idx].mean(1)
            row["contrasts"].append({"first": a, "second": b, "mean_difference": float(d.mean()), "ci95": q(m),
                                     "relative_pct_of_scratch": float(d.mean() / pm["Scratch"].mean() * 100),
                                     "relative_pct_ci95": q(m / sc * 100),
                                     "share_first_better": float(np.mean(d < 0))})
        out[str(lv)] = row
    return out


def close(x, y, tol=TOL):
    return abs(x - y) <= tol * max(1.0, abs(y))


def check_main(rows, checked):
    """Main-line A contrasts and macro MSE must equal checked_v2 (same draws)."""
    for lv, row in rows.items():
        ref = checked["levels"][lv]
        if row["n_test_patients"] != ref["n_test_patients"]:
            raise ValueError(f"{lv}: patient count differs from checked_v2")
        for arm in ("Ah15", "As15", "Scratch"):
            if not all(close(a, b) for a, b in zip(row["macro_mse"][arm], ref["macro_mse"][arm], strict=True)):
                raise ValueError(f"{lv} {arm}: macro MSE differs from checked_v2")
        want = {(c["first"], c["second"]): c for c in ref["contrasts"]}
        if set(want) != set(MAIN):
            raise ValueError("checked_v2 holds unexpected contrasts")
        for c in row["contrasts"]:
            key = (c["first"], c["second"])
            if key not in want:
                continue
            w = want[key]
            pairs = [(c["mean_difference"], w["mean_difference"]), *zip(c["ci95"], w["ci95"], strict=True),
                     (c["relative_pct_of_scratch"], w["relative_pct_of_scratch"]),
                     (c["share_first_better"], w["share_first_better"])]
            if not all(close(a, b) for a, b in pairs):
                raise ValueError(f"{lv} {key}: differs from checked_v2")


def run(out):
    from submission.unified_abc_v1 import common as C
    from submission.unified_abc_v1_detection.decompose import publish
    from submission.unified_abc_v1_posthoc6 import paired6 as P6
    from submission.unified_abc_v1_posthoc8 import bh8 as B8
    out = Path(out)
    for r in (C.ROOT, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    checked = B8.read_checked()
    arms = {a: (P6.A_ROOT, t) for a, t in ARM_TAGS.items()}
    settings = {}
    for c in COHORTS:
        for m in MODELS:
            data = P6.read_setting(c, m, arms=arms)
            rows = summarise(data, LEVELS[c], P6.patient_mean)
            check_main(rows, checked["A", c, m])
            settings[f"{c}_{m}"] = {"cohort": c, "model": m, "supplement_tasks_read": 45 * len(arms), "levels": rows}
    result = {"note": NOTE, "bootstrap": {"draws": BOOT, "seed": SEED, "scheme": "fig_data.py"},
              "checked_v2_sha256": {k: v for k, v in B8.CHECKED_SHA256.items() if k.startswith("a_")},
              "settings": settings}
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
