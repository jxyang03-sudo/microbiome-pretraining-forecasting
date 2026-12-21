"""Mask-rate sensitivity of comparison B, recomputed with the main-analysis method (Supplementary Table S10).

P1h05, P1h15 and P1h50: masked-reconstruction pretraining with the visits up to the cut point and the target visit with
5%, 15% or 50% of its features masked (nested masks); P2p: forecasting pretraining with the same history. P1h05 and P1h50
exist at 8 and 64 labeled patients only. Sensitivity analysis, exploratory; estimates and 95% intervals only, no p or q
(multiplicity plan of 2026-12-12, section 3). Read-only on every run folder; one aggregate JSON written exclusively;
no per-patient value.

This replaces an earlier quick view (mask mode),
which matched patients and (repeat, seed) keys only. Here every arm task goes through the v2 pairing checks of
posthoc6 (posthoc6.check_pair against the frozen Scratch task of the same repeat, fold and seed: audit fields, task
identity, identical archive rows, truth, features and transform, level set). posthoc6.read_setting itself requires all
five levels of every arm, so the reader below repeats its loop with a level set per arm and reuses posthoc6.read and
posthoc6.check_pair unchanged.
Per patient: seed mean within repeat, then the mean over repeats. Bootstrap exactly as figure_data_20261210/fig_data.py:
one generator per setting with seed 2026121001, one draw matrix of 2,000 x n patients per level in increasing level
order over all five levels, shared by every arm and contrast of that level; only levels 8 and 64 are summarised.
Contrasts: the three main-line B contrasts, P2p - P1h05, P2p - P1h50, P1h05 - P1h15, P1h50 - P1h15, P1h05 - Scratch and
P1h50 - Scratch.
Gates (any failure stops the run before writing): every pairing check; complete patients and (repeat, seed) records per
arm on its own levels; the checked_v2 files have their recorded SHA-256; the three main-line B contrasts and the macro
MSE of P2p, P1h15 and Scratch, with their intervals, equal the checked_v2 values at 8 and 64 (posthoc9.check_main).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path("benchmarks/unified_abc_v1_posthoc10/mask10.json")
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
SUMMARY_LEVELS = (8, 64)
ARM_TAGS = {"P2p": "B.P2.P2p", "P1h15": "B.P1.P1h15", "P1h05": "B.P1.P1h05", "P1h50": "B.P1.P1h50"}
MASK_ONLY = ("P1h05", "P1h50")                                           # levels 8 and 64 only
ARMS = ("P2p", "P1h15", "P1h05", "P1h50", "Scratch")
MAIN = (("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch"))
NEW = (("P2p", "P1h05"), ("P2p", "P1h50"), ("P1h05", "P1h15"), ("P1h50", "P1h15"), ("P1h05", "Scratch"),
       ("P1h50", "Scratch"))
BOOT, SEED = 2000, 2026121001                                            # fig_data.py
NOTE = ("Sensitivity analysis of comparison B, exploratory. P1h05, P1h15, P1h50: masked-reconstruction pretraining with "
        "the history up to the cut point and the target visit with 5%, 15% or 50% of its features masked (nested); P2p: "
        "forecasting pretraining with the same history. Point estimates and 95% patient-bootstrap intervals only (draws "
        "shared with the main analysis); not part of the main BH family.")


def arm_levels(cohort):
    full = [str(v) for v in LEVELS[cohort]]
    return {a: ([str(v) for v in SUMMARY_LEVELS] if a in MASK_ONLY else full) for a in ARM_TAGS}


def read_setting(cohort, model, frozen, root, read, check_pair):
    """{(arm, level int): {pid: {(r, s): mse}}}; 45 Scratch tasks and 45 tasks per arm, each pairing-checked."""
    levels, per_arm = [str(v) for v in LEVELS[cohort]], arm_levels(cohort)
    data, n = {}, 0

    def put(arm, level, errs, r, s):
        for p, v in errs.items():
            if not np.isfinite(v) or v < 0:
                raise ValueError("Invalid patient error")
            cell = data.setdefault((arm, int(level)), {}).setdefault(p, {})
            if (r, s) in cell:
                raise ValueError("duplicate")
            cell[r, s] = v

    for r in range(3):
        for f in range(5):
            for s in range(3):
                sc, s_audit, s_fixed = read(Path(frozen) / f"{cohort}_{model}_r{r}_f{f}_scratch_{s}")
                if (s_audit["cohort"], s_audit["model"], s_audit["r"], s_audit["f"]) != (cohort, model, r, f) \
                        or set(sc) != {"Scratch"} or sorted(sc["Scratch"], key=int) != levels:
                    raise ValueError("Scratch task identity or level set differs from the expected folder")
                for level, errs in sc["Scratch"].items():
                    put("Scratch", level, errs, r, s)
                for arm, tag in ARM_TAGS.items():
                    res, audit, fixed = read(Path(root) / f"{cohort}_{model}_r{r}_f{f}_{arm}_{s}")
                    if set(res) != {tag}:
                        raise ValueError(f"unexpected tags {sorted(res)}")
                    check_pair(arm, tag, res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), per_arm[arm])
                    n += 1
                    for level, errs in res[tag].items():
                        put(arm, level, errs, r, s)
    if n != 45 * len(ARM_TAGS):
        raise ValueError(f"expected {45 * len(ARM_TAGS)} supplement tasks, read {n}")
    need = {(r, s) for r in range(3) for s in range(3)}
    ids = sorted(data["Scratch", LEVELS[cohort][0]])
    for arm, lvs in (("Scratch", levels), *per_arm.items()):
        for lv in lvs:
            cell = data.get((arm, int(lv)), {})
            if sorted(cell) != ids or any(set(cell[p]) != need for p in ids):
                raise ValueError(f"{arm} {lv}: patients or (repeat, seed) records incomplete")
    return data


def summarise(data, levels, patient_mean, contrast, q, boot=BOOT, seed=SEED, keep=SUMMARY_LEVELS):
    """Draw at every level in increasing order (fig_data.py); summarise only the levels in `keep`."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        if lv not in keep:
            continue
        for arm in ARMS:
            if sorted(data[arm, lv]) != ids:
                raise ValueError(f"{arm} {lv}: patients differ from Scratch")
        pm = {arm: np.array([patient_mean(data[arm, lv][p]) for p in ids]) for arm in ARMS}
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        sc = (pm["Scratch"].mean(), pm["Scratch"][idx].mean(1))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for arm in ARMS:
            row["macro_mse"][arm] = [float(pm[arm].mean()), *q(pm[arm][idx].mean(1))]
        for a, b in (*MAIN, *NEW):
            row["contrasts"].append(contrast(a, b, pm[a] - pm[b], idx, sc))
        out[str(lv)] = row
    if sorted(out, key=int) != [str(v) for v in keep]:
        raise ValueError("summary levels missing")
    return out


def run(out):
    from submission.unified_abc_v1 import common as C
    from submission.unified_abc_v1_detection.decompose import publish
    from submission.unified_abc_v1_posthoc6 import paired6 as P6
    from submission.unified_abc_v1_posthoc8 import bh8 as B8
    from submission.unified_abc_v1_posthoc9 import b_context as BC
    out = Path(out)
    for r in (C.ROOT, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    checked = B8.read_checked()
    settings = {}
    for c in COHORTS:
        for m in MODELS:
            data = read_setting(c, m, P6.FROZEN, P6.B_ROOT, P6.read, P6.check_pair)
            rows = summarise(data, LEVELS[c], P6.patient_mean, BC.contrast, BC.q)
            BC.check_main(rows, checked["B", c, m])
            settings[f"{c}_{m}"] = {"cohort": c, "model": m, "supplement_tasks_read": 45 * len(ARM_TAGS), "levels": rows}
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
