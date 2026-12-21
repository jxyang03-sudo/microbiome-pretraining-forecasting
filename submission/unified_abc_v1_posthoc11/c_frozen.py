"""Comparison C of the frozen design (fixed pretraining visit budget), paired with the main-analysis method.

C.linked: masked-reconstruction pretraining on 179 people x 4 sampled visits, each target seeing the person's other
sampled visits; C.single: the same task on 716 people x 1 visit, each target seeing only its own unmasked cells. Both arms
have 716 target visits, the same source x week composition, mask counts, updates and initialisation; downstream patients,
folds, levels and evaluation are those of every other arm. Main rows use the common best step of the pair (frozen design);
C.linked.own and C.single.own (levels 8 and 64) use each arm's own best step. Exploratory; estimates and 95% intervals
only, no p or q (the frozen 210-row family is not reported). Read-only on every run folder; one aggregate JSON written
exclusively; no per-patient value.

Reading: the frozen task main_C_{s} of each (cohort, model, repeat, fold, seed) is paired with the frozen Scratch task of
the same key: equal audit fields (posthoc6.SAME_AUDIT), task kinds main_C_{s} and scratch_{s}, identical archive rows,
truth, features and transform, finite truth, every test patient with target rows, the four C tags with their level sets.
Patient error recomputed from the archive (posthoc6.read). Per patient: seed mean within repeat, then the mean over repeats.
Bootstrap exactly as figure_data_20261210/fig_data.py: one generator per setting with seed 2026121001, one draw matrix of
2,000 x n patients per level in increasing level order, shared by every arm and contrast of that level.
Gates (any failure stops the run before writing): every pairing check; complete patients and (repeat, seed) records; the
checked_v2 files have their recorded SHA-256; the Scratch macro MSE and its interval at every level equal checked_v2
(same patients, same errors, same draws).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

OUT = Path("benchmarks/unified_abc_v1_posthoc11/c_frozen.json")
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
OWN_LEVELS = (8, 64)
TAGS = {"C.linked": "linked", "C.single": "single", "C.linked.own": "linked_own", "C.single.own": "single_own"}
ARMS = ("linked", "single", "linked_own", "single_own", "Scratch")
MAIN = (("linked", "single"), ("linked", "Scratch"), ("single", "Scratch"))
OWN = (("linked_own", "single_own"), ("linked_own", "Scratch"), ("single_own", "Scratch"))
BOOT, SEED = 2000, 2026121001                                            # fig_data.py
TOL = 1e-12
NOTE = ("Comparison C of the frozen design, exploratory: masked-reconstruction pretraining on 179 people x 4 visits "
        "(linked, each target sees the person's other sampled visits) or 716 people x 1 visit (single), 716 target visits "
        "each. Main rows: common best step; *_own rows: each arm's own best step (levels 8 and 64). Point estimates and 95% "
        "patient-bootstrap intervals (draws shared with the main analysis) only.")


def tag_levels(cohort):
    full = [str(v) for v in LEVELS[cohort]]
    return {t: ([str(v) for v in OWN_LEVELS] if t.endswith(".own") else full) for t in TAGS}


def check_pair(res, audit, fixed, s_audit, s_fixed, expect, seed, levels, same_audit):
    """The frozen C task and the frozen Scratch task of the same (repeat, fold, seed) describe the same evaluation."""
    for k in same_audit:
        if audit.get(k) != s_audit.get(k):
            raise ValueError(f"C: audit field {k} differs from Scratch")
    if (audit["cohort"], audit["model"], audit["r"], audit["f"]) != expect or audit.get("kind") != f"main_C_{seed}" \
            or s_audit.get("kind") != f"scratch_{seed}":
        raise ValueError("C or Scratch: task identity differs from the expected folder")
    if set(fixed) != set(s_fixed) or any(not np.array_equal(fixed[k], s_fixed[k]) for k in fixed):
        raise ValueError("C: archive rows, truth, features or transform differ from Scratch")
    truth, owner = s_fixed["truth_clr"], s_fixed["row_person"]
    if not np.all(np.isfinite(truth)) or set(np.unique(owner).tolist()) != set(range(len(s_fixed["people"]))):
        raise ValueError("C: non-finite truth or a test patient without target rows")
    if set(res) != set(TAGS):
        raise ValueError(f"C: unexpected tags {sorted(res)}")
    for t, lv in levels.items():
        if sorted(res[t], key=int) != lv:
            raise ValueError(f"{t}: level set {sorted(res[t], key=int)} differs from {lv}")


def read_setting(cohort, model, frozen, read, same_audit):
    """{(arm, level int): {pid: {(r, s): mse}}}; 45 Scratch and 45 C tasks, each pairing-checked."""
    levels, per_tag = [str(v) for v in LEVELS[cohort]], tag_levels(cohort)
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
                res, audit, fixed = read(Path(frozen) / f"{cohort}_{model}_r{r}_f{f}_main_C_{s}")
                check_pair(res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), s, per_tag, same_audit)
                n += 1
                for t, arm in TAGS.items():
                    for level, errs in res[t].items():
                        put(arm, level, errs, r, s)
    if n != 45:
        raise ValueError(f"expected 45 C tasks, read {n}")
    need = {(r, s) for r in range(3) for s in range(3)}
    ids = sorted(data["Scratch", LEVELS[cohort][0]])
    for arm, lvs in (("Scratch", levels), *((TAGS[t], v) for t, v in per_tag.items())):
        for lv in lvs:
            cell = data.get((arm, int(lv)), {})
            if sorted(cell) != ids or any(set(cell[p]) != need for p in ids):
                raise ValueError(f"{arm} {lv}: patients or (repeat, seed) records incomplete")
    return data


def summarise(data, levels, patient_mean, contrast, q, boot=BOOT, seed=SEED):
    """Draws as fig_data.py (every level, increasing order); own-step rows only at OWN_LEVELS."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        arms = ARMS if lv in OWN_LEVELS else ("linked", "single", "Scratch")
        for arm in arms:
            if sorted(data[arm, lv]) != ids:
                raise ValueError(f"{arm} {lv}: patients differ from Scratch")
        pm = {arm: np.array([patient_mean(data[arm, lv][p]) for p in ids]) for arm in arms}
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        sc = (pm["Scratch"].mean(), pm["Scratch"][idx].mean(1))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for arm in arms:
            row["macro_mse"][arm] = [float(pm[arm].mean()), *q(pm[arm][idx].mean(1))]
        for a, b in (MAIN + OWN if lv in OWN_LEVELS else MAIN):
            row["contrasts"].append(contrast(a, b, pm[a] - pm[b], idx, sc))
        out[str(lv)] = row
    return out


def close(x, y, tol=TOL):
    return abs(x - y) <= tol * max(1.0, abs(y))


def check_scratch(rows, checked):
    """Scratch macro MSE and interval at every level must equal checked_v2 (same patients, errors and draws)."""
    if sorted(rows, key=int) != sorted(checked["levels"], key=int):
        raise ValueError("levels differ from checked_v2")
    for lv, row in rows.items():
        ref = checked["levels"][lv]
        if row["n_test_patients"] != ref["n_test_patients"]:
            raise ValueError(f"{lv}: patient count differs from checked_v2")
        if not all(close(a, b) for a, b in zip(row["macro_mse"]["Scratch"], ref["macro_mse"]["Scratch"], strict=True)):
            raise ValueError(f"{lv}: Scratch macro MSE or interval differs from checked_v2")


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
            data = read_setting(c, m, P6.FROZEN, P6.read, P6.SAME_AUDIT)
            rows = summarise(data, LEVELS[c], P6.patient_mean, BC.contrast, BC.q)
            check_scratch(rows, checked["B", c, m])
            check_scratch(rows, checked["A", c, m])
            settings[f"{c}_{m}"] = {"cohort": c, "model": m, "c_tasks_read": 45, "levels": rows}
    result = {"note": NOTE, "bootstrap": {"draws": BOOT, "seed": SEED, "scheme": "fig_data.py"},
              "checked_v2_sha256": B8.CHECKED_SHA256, "settings": settings}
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
