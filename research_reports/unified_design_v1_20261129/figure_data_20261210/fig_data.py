"""Figure data for main figures 1 (A) and 2 (B): paired differences in patient-macro CLR MSE on the absolute scale.

Exploratory and post hoc; no p or q values. Read-only: reads audits and prediction archives, writes nothing, prints
aggregates only. Run from the project root through standard input:  python -B - MODE COHORT MODEL < fig_data.py
  MODE b: P2p and P1h15 (B time-context runs);  MODE a: Ah15 and As15 (A context runs).

Per patient and level: per-patient CLR MSE recomputed from the archive, paired within (repeat, training seed),
averaged over seeds within a repeat, then over repeats (frozen convention). For each contrast the point estimate is
the mean over patients of the paired difference; the interval is the 2.5-97.5% percentile of 2000 patient-bootstrap
means of the same differences. Absolute macro MSE of each arm is reported with its own interval.
Level = number of labelled downstream training patients per fold (each fold trains on the first `level` patients of
its frozen training list; the package refuses a fold with fewer).

Pairing checks (v2, after review): for every (repeat, fold, seed) the arm task and the Scratch task must agree on the
audit identity (cohort, model, repeat, fold, data fingerprint, transform, target digest, test/train/validation sizes),
and every non-prediction array of the two archives (people, features, target rows and days, history rows, observed
cells, truth, transform) must be identical; truth must be finite, every test patient must have target rows, each task
must hold exactly the cohort's level set, and Scratch patient MSE must be positive.
"""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

FROZEN = Path("benchmarks/unified_abc_v1_frozen/runs/formal/downstream")
MODES = {
    "b": {"root": Path("benchmarks/unified_abc_v1_p1ctx_own/runs/downstream"),
          "arms": {"P2p": "B.P2.P2p", "P1h15": "B.P1.P1h15"},
          "contrasts": [("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch")]},
    "a": {"root": Path("benchmarks/unified_abc_v1_p1ctx_a/runs/downstream"),
          "arms": {"Ah15": "A.P1.Ah15", "As15": "A.P1.As15"},
          "contrasts": [("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch")]},
}
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
BOOT, SEED = 2000, 2026121001


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recompute(path):
    a = np.load(path)
    people, owner, truth = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
    if len(set(people)) != len(people) or not np.all(a["observed"]):
        raise ValueError("Unexpected archive content")
    out = {}
    for name in a.files:
        if name.startswith("pred|"):
            _, tag, level = name.split("|")
            pred = a[name].astype(float)
            if not np.all(np.isfinite(pred)):
                raise ValueError(f"Non-finite prediction: {path} {name}")
            row = ((pred - truth) ** 2).mean(1)
            out.setdefault(tag, {})[level] = {p: float(row[owner == i].mean()) for i, p in enumerate(people)}
    return out


def read(folder):
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if not audit.get("evaluated") or audit["archive_sha256"] != sha(folder / "predictions.npz"):
        raise ValueError(f"Unevaluated task or changed archive: {folder}")
    a = np.load(folder / "predictions.npz")
    fixed = {k: a[k] for k in a.files if not k.startswith("pred|")}
    return recompute(folder / "predictions.npz"), audit, fixed


SAME_AUDIT = ("cohort", "model", "r", "f", "fingerprint", "transform", "targets", "n_test", "n_train", "n_val")


def check_pair(arm, tag, res, audit, fixed, s_audit, s_fixed, expect, levels):
    """The arm task and the Scratch task of the same (repeat, fold, seed) must describe the same evaluation."""
    for k in SAME_AUDIT:
        if audit.get(k) != s_audit.get(k):
            raise ValueError(f"{arm}: audit field {k} differs from Scratch")
    if (audit["cohort"], audit["model"], audit["r"], audit["f"]) != expect or audit.get("arm") != arm or audit.get("tag") != tag:
        raise ValueError(f"{arm}: task identity differs from the expected folder")
    if set(fixed) != set(s_fixed) or any(not np.array_equal(fixed[k], s_fixed[k]) for k in fixed):
        raise ValueError(f"{arm}: archive rows, truth, features or transform differ from Scratch")
    truth, owner = s_fixed["truth_clr"], s_fixed["row_person"]
    if not np.all(np.isfinite(truth)) or set(np.unique(owner).tolist()) != set(range(len(s_fixed["people"]))):
        raise ValueError(f"{arm}: non-finite truth or a test patient without target rows")
    if sorted(res[tag], key=int) != levels:
        raise ValueError(f"{arm}: level set {sorted(res[tag], key=int)} differs from {levels}")


def patient_mean(rows):
    reps = sorted({r for r, _ in rows})
    return float(np.mean([np.mean([v for (r, _), v in rows.items() if r == q]) for q in reps]))


def main(mode, cohort, model):
    spec = MODES[mode]
    data = {}
    def put(arm, level, errs, r, s):
        for p, v in errs.items():
            cell = data.setdefault((arm, level), {}).setdefault(p, {})
            if (r, s) in cell:
                raise ValueError("duplicate")
            cell[r, s] = v
    n_tasks, levels_expected = 0, [str(v) for v in LEVELS[cohort]]
    for r in range(3):
        for f in range(5):
            for s in range(3):
                sc, s_audit, s_fixed = read(FROZEN / f"{cohort}_{model}_r{r}_f{f}_scratch_{s}")
                if (s_audit["cohort"], s_audit["model"], s_audit["r"], s_audit["f"]) != (cohort, model, r, f) \
                        or sorted(sc["Scratch"], key=int) != levels_expected:
                    raise ValueError("Scratch task identity or level set differs from the expected folder")
                for level, errs in sc["Scratch"].items():
                    put("Scratch", level, errs, r, s)
                for arm, tag in spec["arms"].items():
                    res, audit, fixed = read(spec["root"] / f"{cohort}_{model}_r{r}_f{f}_{arm}_{s}")
                    if set(res) != {tag}:
                        raise ValueError(f"unexpected tags {sorted(res)}")
                    check_pair(arm, tag, res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), levels_expected)
                    n_tasks += 1
                    for level, errs in res[tag].items():
                        put(arm, level, errs, r, s)
    if n_tasks != 90:
        raise ValueError(f"expected 90 supplement tasks, read {n_tasks}")
    arms = [*spec["arms"], "Scratch"]
    levels = sorted({lv for _, lv in data}, key=int)
    rng = np.random.default_rng(SEED)
    out = {"mode": mode, "cohort": cohort, "model": model, "supplement_tasks_read": n_tasks, "levels": {}}
    for lv in levels:
        ids = sorted(data["Scratch", lv])
        keys = sorted(data["Scratch", lv][ids[0]])
        for arm in arms:
            if sorted(data[arm, lv]) != ids or any(sorted(data[arm, lv][p]) != sorted(data["Scratch", lv][p]) for p in ids):
                raise ValueError(f"{arm} {lv}: patients or (repeat, seed) differ from Scratch")
        if len(keys) != 9:
            raise ValueError("expected 3 repeats x 3 training seeds per patient")
        pm = {arm: np.array([patient_mean(data[arm, lv][p]) for p in ids]) for arm in arms}
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for arm in arms:
            m = pm[arm][idx].mean(1)
            row["macro_mse"][arm] = [float(pm[arm].mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
        for a, b in spec["contrasts"]:
            d = pm[a] - pm[b]
            m = d[idx].mean(1)
            row["contrasts"].append({"first": a, "second": b, "mean_difference": float(d.mean()),
                                     "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))],
                                     "relative_pct_of_scratch": float(d.mean() / pm["Scratch"].mean() * 100),
                                     "share_first_better": float(np.mean(d < 0))})
        out["levels"][lv] = row
    print(json.dumps(out, indent=1))


main(sys.argv[1], sys.argv[2], sys.argv[3])
