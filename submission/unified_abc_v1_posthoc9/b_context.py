"""Context sensitivity of comparison B: both pretraining objectives with whole-sequence context (P2f, P1f15).

P2p and P1h15 (main line) see the visits up to the cut point (P1h15 also the unmasked 85% of the target visit); P2f and
P1f15 additionally see every other visit of the person, between the cut point and the target and after the target.
Differences between the context levels are the effect of whole-sequence context and cannot be attributed to the visits
after the target alone. Sensitivity analysis, exploratory; estimates and 95% intervals only, no p or q
(multiplicity plan of 2026-12-12, section 3). Read-only on every run folder; one aggregate JSON written exclusively;
no per-patient value.

Per setting (cohort x model): Scratch (frozen run) and P2p, P1h15, P2f, P1f15 (B grid runs), 45 tasks each, read through
posthoc6.read_setting (all v2 pairing checks against the frozen Scratch task of the same repeat, fold and seed).
Per patient: seed mean within repeat, then the mean over repeats. Bootstrap exactly as figure_data_20261210/fig_data.py:
one generator per setting with seed 2026121001, one draw matrix of 2,000 x n patients per level in increasing level
order, shared by every arm and contrast of that level.
New contrasts: P2f - P1f15, P2f - Scratch, P1f15 - Scratch, P2f - P2p, P1f15 - P1h15, and the difference in differences
(P2f - P1f15) - (P2p - P1h15).
Gates (any failure stops the run before writing): every read_setting check; the checked_v2 files have their recorded
SHA-256; the three main-line B contrasts and the macro MSE of P2p, P1h15 and Scratch, with their intervals, equal the
checked_v2 values of the same setting.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path("benchmarks/unified_abc_v1_posthoc9/b_context.json")
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
ARM_TAGS = {"P2p": "B.P2.P2p", "P1h15": "B.P1.P1h15", "P2f": "B.P2.P2f", "P1f15": "B.P1.P1f15"}
ARMS = ("P2p", "P1h15", "P2f", "P1f15", "Scratch")
MAIN = (("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch"))
NEW = (("P2f", "P1f15"), ("P2f", "Scratch"), ("P1f15", "Scratch"), ("P2f", "P2p"), ("P1f15", "P1h15"))
DID = (("P2f", "P1f15"), ("P2p", "P1h15"))                               # (first pair) - (second pair)
BOOT, SEED = 2000, 2026121001                                            # fig_data.py
TOL = 1e-12
NOTE = ("Sensitivity analysis of comparison B, exploratory. P2f and P1f15: forecasting and masked-reconstruction "
        "pretraining (15% of target features masked) with whole-sequence context, i.e. also the visits between the cut "
        "point and the target and after the target. Point estimates and 95% patient-bootstrap intervals only; not part "
        "of the main BH family.")


def q(m):
    return [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def contrast(name_first, name_second, d, idx, sc):
    m = d[idx].mean(1)
    return {"first": name_first, "second": name_second, "mean_difference": float(d.mean()), "ci95": q(m),
            "relative_pct_of_scratch": float(d.mean() / sc[0] * 100), "relative_pct_ci95": q(m / sc[1] * 100),
            "share_first_better": float(np.mean(d < 0))}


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
        sc = (pm["Scratch"].mean(), pm["Scratch"][idx].mean(1))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for arm in ARMS:
            row["macro_mse"][arm] = [float(pm[arm].mean()), *q(pm[arm][idx].mean(1))]
        for a, b in (*MAIN, *NEW):
            row["contrasts"].append(contrast(a, b, pm[a] - pm[b], idx, sc))
        (a1, b1), (a2, b2) = DID
        row["contrasts"].append(contrast(f"{a1} - {b1}", f"{a2} - {b2}", (pm[a1] - pm[b1]) - (pm[a2] - pm[b2]), idx, sc))
        out[str(lv)] = row
    return out


def close(x, y, tol=TOL):
    return abs(x - y) <= tol * max(1.0, abs(y))


def check_main(rows, checked):
    """Main-line B contrasts and macro MSE must equal checked_v2 (same draws)."""
    for lv, row in rows.items():
        ref = checked["levels"][lv]
        if row["n_test_patients"] != ref["n_test_patients"]:
            raise ValueError(f"{lv}: patient count differs from checked_v2")
        for arm in ("P2p", "P1h15", "Scratch"):
            if not all(close(a, b) for a, b in zip(row["macro_mse"][arm], ref["macro_mse"][arm], strict=True)):
                raise ValueError(f"{lv} {arm}: macro MSE differs from checked_v2")
        want = {(c["first"], c["second"]): c for c in ref["contrasts"]}
        if set(want) != set(MAIN):
            raise ValueError("checked_v2 holds unexpected contrasts")
        got = {(c["first"], c["second"]): c for c in row["contrasts"]}
        for key, w in want.items():
            c = got[key]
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
    arms = {a: (P6.B_ROOT, t) for a, t in ARM_TAGS.items()}
    settings = {}
    for c in COHORTS:
        for m in MODELS:
            data = P6.read_setting(c, m, arms=arms)
            rows = summarise(data, LEVELS[c], P6.patient_mean)
            check_main(rows, checked["B", c, m])
            settings[f"{c}_{m}"] = {"cohort": c, "model": m, "supplement_tasks_read": 45 * len(arms), "levels": rows}
    result = {"note": NOTE, "bootstrap": {"draws": BOOT, "seed": SEED, "scheme": "fig_data.py"},
              "checked_v2_sha256": {k: v for k, v in B8.CHECKED_SHA256.items() if k.startswith("b_")},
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
