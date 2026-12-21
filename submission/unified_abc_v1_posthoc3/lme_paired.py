"""Linear mixed-effects reference (LME) paired with the neural models at patient level (post hoc, descriptive).

Plan: post hoc analysis plan v3, section 10 (LME version of
2026-12-09), written after the neural previews, the learning curves and the unpaired ridge estimates were seen. Not part
of the 210 primary rows; no p- or q-values. Read-only on the frozen run; writes one aggregate JSON file outside the run
folder and never overwrites it.

Model, per feature j and patient i, using only feature j's own values (CLR through the frozen transformation, as in
linear_baselines_20261208/linear.py), time s = day / 100 (MSK day 0 = first transplant):
    y_ij(s) = beta0_j + beta1_j s + b0_i + b1_i s + e,   (b0_i, b1_i) ~ N(0, sigma_j^2 diag(lam0, lam1)), e ~ N(0, sigma_j^2).
The variance ratios (lam0, lam1) are shared by all features and chosen from GRID0 x GRID1 (30 pairs) on the frozen
validation patients (patient-macro MSE; ties: smaller lam1, then smaller lam0); sigma_j^2 does not affect the estimates.
Fixed effects: GLS on the history and target visits of the training patients (frozen nested prefixes roster(r, f)[1][:level]),
V_i = Z_i Lambda Z_i' + I, standard GLS weights. Prediction for a validation or test patient from its history visits only:
    b_hat = Lambda Z_h' V_h^-1 (y_h - X_h beta),   y_hat(target) = X_t beta + Z_t b_hat   (Gaussian conditional mean).
Data gate (else stop), before any LME fit: every input value finite; the History Mean patient-macro MSE from the same
rows equals REFERENCE_HISTORY_MEAN (aggregate.json of the linear baselines) within relative 1e-9 for both cohorts. During
the fits: GLS matrices with condition number above 1e12 and non-finite predictions or errors stop the run.
The entry needs the complete frozen run (frozen `Context.check_complete`, including the HMP2 no-newborn folders); the
later supplement packages (time-context grid, A arms) are not read.
Row checks and pairing: see pairing.py. Rows: 2 cohorts x 2 models x 5 levels x {Scratch, B.P1, B.P2} minus LME = 60.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc3 import pairing as PA

GRID0 = (0.01, 0.1, 1.0, 10.0, 100.0)
GRID1 = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0)
SCALE = 100.0
OUT = Path("benchmarks/unified_abc_v1_posthoc3/lme_paired.json")
REFERENCE_FILE = "research_reports/unified_design_v1_20261129/linear_baselines_20261208/aggregate.json"
REFERENCE_SHA256 = "8b64d69ffaf0e7283a697212cacda7f3234246f865b68423fdc699f554c4c75a"
REFERENCE_HISTORY_MEAN = {"HMP2": 5.818840368232016, "MSK": 7.305991059166759}
NOTE = ("Post hoc, descriptive (post hoc analysis plan v3, section 10, LME version): per-feature linear mixed model with random "
        "intercept and slope, variance ratios chosen on the frozen validation patients; neural model (seed mean) minus LME "
        "per patient and outer repeat, outer repeats and patients equally weighted; paired patient-bootstrap percentile "
        "intervals. Not part of the primary family; no test. Aggregates only.")


# ------------------------------------------------------------------ model
def design(s):
    """Fixed- and random-effects design: intercept and time."""
    s = np.asarray(s, float)
    return np.c_[np.ones(len(s)), s]


def _vinv(Z, lam):
    """V^-1 Z and V^-1 for V = Z diag(lam) Z' + I."""
    V = Z @ np.diag(lam) @ Z.T + np.eye(len(Z))
    return np.linalg.solve(V, Z), V


def fit(train, lam):
    """train: [(s (n,), Y (n, F))] all visits of the training patients. Returns beta (2, F)."""
    A, B = np.zeros((2, 2)), 0.0
    for s, Y in train:
        Z = design(s)
        _, V = _vinv(Z, lam)
        A = A + Z.T @ np.linalg.solve(V, Z)
        B = B + Z.T @ np.linalg.solve(V, Y)
    if not np.all(np.isfinite(A)) or np.linalg.cond(A) > 1e12:
        raise ValueError("Singular GLS matrix")
    beta = np.linalg.solve(A, B)
    if not np.all(np.isfinite(beta)):
        raise ValueError("Non-finite fixed effects")
    return beta


def predict(beta, lam, s_hist, Y_hist, s_target):
    """BLUP from the history visits only; returns (t, F) predictions at the target times."""
    Zh, Zt = design(s_hist), design(s_target)
    _, Vh = _vinv(Zh, lam)
    b = np.diag(lam) @ Zh.T @ np.linalg.solve(Vh, Y_hist - Zh @ beta)
    out = Zt @ (beta + b)
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite prediction")
    return out


def patient_mse(pred, Y):
    return float(((pred - Y) ** 2).mean())


def score(beta, lam, patients):
    """Patient-macro MSE over [(s_hist, Y_hist, s_target, Y_target)]."""
    return float(np.mean([patient_mse(predict(beta, lam, sh, Yh, st), Yt) for sh, Yh, st, Yt in patients]))


def select(train, val):
    """(lam, beta) with the lowest validation patient-macro MSE; ties keep the smaller lam1, then the smaller lam0."""
    best = None
    for l1 in GRID1:
        for l0 in GRID0:
            lam = (l0, l1)
            beta = fit(train, lam)
            v = score(beta, lam, val)
            if not np.isfinite(v):
                raise ValueError("Non-finite validation error")
            if best is None or v < best[0]:
                best = (v, lam, beta)
    return best[1], best[2]


# ------------------------------------------------------------------ frozen inputs
def patient_rows(cohort, space):
    """{pid: (s_hist, Y_hist, s_target, Y_target, target days)} of the eligible patients; values as linear.py.
    Any non-finite time or value stops the run."""
    rows = {}
    for k in cohort.eligible():
        (days, x), = cohort.down[k].segments.values()
        c = space.to_clr(space.transform(x).astype(np.float32)).astype(np.float64)
        hi, ti = cohort.history_index(days), cohort.target_index(days)
        if len(hi) < 2 or not len(ti):
            raise ValueError("ineligible patient")
        d = np.asarray(days)
        rows[k] = (d[hi] / SCALE, c[hi], d[ti] / SCALE, c[ti], d[ti].astype(int))
        if not all(np.all(np.isfinite(np.asarray(v, float))) for v in rows[k]):
            raise ValueError(f"Non-finite input values of {k}")
    return rows


def check_history_mean(got):
    """Both cohorts must be present and reproduce the reference History Mean."""
    if set(got) != set(REFERENCE_HISTORY_MEAN):
        raise ValueError(f"History Mean check needs exactly {sorted(REFERENCE_HISTORY_MEAN)}, got {sorted(got)}")
    for c, want in REFERENCE_HISTORY_MEAN.items():
        if not PA.close(got[c], want):
            raise ValueError(f"{c}: History Mean not reproduced ({got[c]!r} vs {want!r})")


def prepare(cohort, space, frozen_fits, sheet, read_archive, digest, name):
    """Rows, rosters and the History Mean of one cohort after the row and roster checks; no LME is fitted here."""
    rows = patient_rows(cohort, space)
    levels = list(cohort.params.levels)
    folds, hm = {}, []
    for r in range(3):
        for f in range(5):
            _, truth, _ = sheet(name, r, f)
            val, train, test = cohort.roster(r, f)
            PA.check_roster(frozen_fits[f"{r}{f}"], val, train, levels, digest)
            if sum(len(rows[k][3]) for k in test) != len(truth):
                raise ValueError("test target rows differ")
            targets = {k: (rows[k][3], rows[k][4]) for k in test}
            for model in ("M2", "TPG"):
                PA.check_rows(read_archive(name, model, r, f), test, targets, space.names)
            hm.extend(patient_mse(np.broadcast_to(rows[k][1].mean(0), rows[k][3].shape), rows[k][3]) for k in test)
            folds[r, f] = (val, train, test)
    return {"rows": rows, "levels": levels, "folds": folds, "patients": len(cohort.eligible()),
            "history_mean": float(np.mean(hm))}


def fit_errors(prep):
    """Per-patient LME errors {level: {pid: {r: mse}}} and the aggregate record of one prepared cohort."""
    rows, levels = prep["rows"], prep["levels"]
    err = {lv: {} for lv in levels}
    chosen = {lv: [] for lv in levels}
    for (r, f), (val, train, test) in sorted(prep["folds"].items()):
        vals = [rows[k][:4] for k in val]
        for lv in levels:
            train_rows = [(np.r_[rows[k][0], rows[k][2]], np.r_[rows[k][1], rows[k][3]]) for k in train[:lv]]
            lam, beta = select(train_rows, vals)
            chosen[lv].append(lam)
            for k in test:
                v = patient_mse(predict(beta, lam, *rows[k][:3]), rows[k][3])
                if not np.isfinite(v):
                    raise ValueError("Non-finite test error")
                if r in err[lv].setdefault(k, {}):
                    raise ValueError("A patient is tested twice in one outer repeat")
                err[lv][k][r] = v
    for lv in levels:
        if len(err[lv]) != prep["patients"] or any(set(v) != {0, 1, 2} for v in err[lv].values()):
            raise ValueError("not every patient tested once per repeat")
    record = {"history_mean_check": prep["history_mean"], "lme": {}}
    for lv in levels:
        per_repeat = [float(np.mean([err[lv][k][r] for k in sorted(err[lv])])) for r in range(3)]
        counts = {}
        for lam in chosen[lv]:
            counts[f"{lam[0]}|{lam[1]}"] = counts.get(f"{lam[0]}|{lam[1]}", 0) + 1
        record["lme"][str(lv)] = {"patient_macro_mse": float(np.mean(per_repeat)), "per_repeat": per_repeat,
                                  "variance_ratios_lam0_lam1": dict(sorted(counts.items()))}
    return err, record


def fit_all(preps):
    """The History Mean gate of both cohorts first; LME fits only after it passes."""
    check_history_mean({name: p["history_mean"] for name, p in preps.items()})
    return {name: fit_errors(p) for name, p in preps.items()}


def collect(root):
    from submission.unified_abc_v1 import common as C
    stats, DS, K = C.module("stats"), C.module("downstream"), C.module("core")
    context = stats.Context(root)
    res = stats.load_all(context, sensitivity=False)                  # frozen checks; needs the complete frozen run

    def read_archive(name, model, r, f):
        folder = DS.folder_for(context.root, name, model, r, f, "scratch_0")
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        data = (folder / "predictions.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != audit["archive_sha256"]:
            raise ValueError("A prediction archive changed")
        return np.load(io.BytesIO(data))

    preps = {name: prepare(context.cohort[name], context.space[name], context.manifest[name]["report"]["rosters"]["fits"],
                           context.sheet, read_archive, K.digest, name) for name in stats.COHORTS}
    fitted = fit_all(preps)
    reference, record, neural = {}, {}, {}
    for name in stats.COHORTS:
        err, record[name] = fitted[name]
        for lv, rows in err.items():
            reference[name, lv] = rows
        for model in ("M2", "TPG"):
            for lv in stats.LEVELS[name]:
                neural[name, model, "Scratch", lv] = res.scratch[name, model, lv]
                for tag in PA.TAGS[1:]:
                    neural[name, model, tag, lv] = res.arm[name, model, tag, lv]
    return neural, reference, record


def analyse(neural, reference, record, boot=PA.BOOT, seed=PA.SEED):
    rows = PA.table(neural, reference, "LME", boot, seed)
    if len(rows) != 60:
        raise ValueError("Expected 60 rows")
    out = {"note": NOTE, "bootstrap": boot, "seed": seed, "grid_lam0": list(GRID0), "grid_lam1": list(GRID1),
           "time_scale_days": SCALE, "history_mean_reference": {"file": REFERENCE_FILE, "sha256": REFERENCE_SHA256},
           "lme": record, "rows": rows}
    return json.loads(json.dumps(out, allow_nan=False))


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish, sha
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():
        raise FileExistsError(out)
    data = json.dumps(analyse(*collect(root)), indent=1, allow_nan=False).encode("utf-8")
    publish(out, data)
    print(out, sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    from submission.unified_abc_v1 import common as C
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
