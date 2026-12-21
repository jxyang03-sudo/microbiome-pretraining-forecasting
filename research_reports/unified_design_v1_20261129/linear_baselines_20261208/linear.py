"""Descriptive linear reference forecasts on the frozen downstream folds. Read-only, aggregates only.

Written after the model previews were seen (post hoc, descriptive; not part of the 210 rows, no tests).
Run from the project root through standard input:  python -B - < linear.py   (add --test for the self-test only)

For each cohort, outer fold (3 repeats x 5 folds) and label level, the labelled training patients are exactly those of
the frozen downstream fits (``roster(r, f)[1][:level]``), the validation patients are the frozen validation roster and the
test patients and target visits are the frozen ones. Values are CLR coordinates through the frozen transformation, as in
``simple_baselines_20261201``. Per (patient, target visit, feature j) the inputs are taken from the patient's own
history only:
    last_j, mean_j, slope_j * dt, dt / 100, where dt = target day - last history day and slope_j is the
    least-squares slope of feature j over the history days.
Models (ridge, unpenalised intercept, inputs standardised on the training rows, rows weighted so that every training
patient has equal weight, as in the patient-macro loss):
    per_feature  separate coefficients for every feature (5 parameters per feature);
    pooled       one set of coefficients shared by all features, plus a free intercept per feature.
The ridge penalty is chosen from GRID on the validation patients (patient-macro MSE; ties keep the larger penalty).
No refit on validation patients (the deep models do not refit either). Errors: per-patient MSE over target visits and
features, then the mean over patients.
"""
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = "benchmarks/unified_abc_v1_frozen/runs/formal"
GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0, 1e4)


def design(hist_days, hist, tgt_days):
    """hist: (h, F) CLR values in time order. Returns X (t, F, 4) for the t target days."""
    d = hist_days.astype(float)
    last, mean = hist[-1], hist.mean(0)
    dc = d - d.mean()
    slope = (dc[:, None] * (hist - mean)).sum(0) / (dc ** 2).sum()
    dt = tgt_days.astype(float) - d[-1]                                   # (t,)
    t, F = len(dt), hist.shape[1]
    X = np.empty((t, F, 4))
    X[..., 0], X[..., 1] = last, mean
    X[..., 2] = slope[None] * dt[:, None]
    X[..., 3] = (dt / 100.0)[:, None]
    return X


def _solve(A, y, w, lam):
    """Weighted ridge with an unpenalised intercept column (last column of A)."""
    Aw = A * w[:, None]
    G = A.T @ Aw
    P = np.eye(A.shape[1]) * lam
    P[-1, -1] = 0.0
    return np.linalg.solve(G + P, Aw.T @ y)


class Ridge:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, Y, w, lam):
        """X (n, F, 4), Y (n, F), w (n,)."""
        mu = np.average(X, axis=0, weights=w) if self.kind == "per_feature" else \
            np.average(X.reshape(-1, 4), axis=0, weights=np.repeat(w, X.shape[1]))
        sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w)) if self.kind == "per_feature" else \
            np.sqrt(np.average((X.reshape(-1, 4) - mu) ** 2, axis=0, weights=np.repeat(w, X.shape[1])))
        sd = np.where(sd > 1e-12, sd, 1.0)
        self.mu, self.sd = mu, sd
        Z = (X - mu) / sd
        n, F, _ = Z.shape
        if self.kind == "per_feature":
            self.coef = np.stack([_solve(np.c_[Z[:, j], np.ones(n)], Y[:, j], w, lam) for j in range(F)])   # (F, 5)
        else:
            # shared slopes, free intercept per feature: centre within feature (weighted), then one ridge on the slopes
            zm = np.average(Z, axis=0, weights=w)                          # (F, 4)
            ym = np.average(Y, axis=0, weights=w)                          # (F,)
            A = (Z - zm).reshape(-1, 4)
            ww = np.repeat(w, F)
            b = np.linalg.solve(A.T @ (A * ww[:, None]) + lam * np.eye(4), (A * ww[:, None]).T @ (Y - ym).reshape(-1))
            self.coef = np.c_[np.tile(b, (F, 1)), ym - zm @ b]
        return self

    def predict(self, X):
        Z = (X - self.mu) / self.sd
        return np.einsum("nfk,fk->nf", Z, self.coef[:, :4]) + self.coef[:, 4]


def stack(rows):
    """rows: [(X (t, F, 4), Y (t, F))]. Returns X, Y, patient-equal weights, owner index."""
    X = np.concatenate([r[0] for r in rows])
    Y = np.concatenate([r[1] for r in rows])
    w = np.concatenate([np.full(len(r[1]), 1.0 / len(r[1])) for r in rows])
    owner = np.concatenate([np.full(len(r[1]), i) for i, r in enumerate(rows)])
    return X, Y, w, owner


def patient_mse(pred, Y, owner):
    e = ((pred - Y) ** 2).mean(1)
    return np.array([e[owner == i].mean() for i in range(owner.max() + 1)])


def fit_select(kind, train_rows, val_rows):
    X, Y, w, _ = stack(train_rows)
    Xv, Yv, _, ov = stack(val_rows)
    best = None
    for lam in GRID:
        m = Ridge(kind).fit(X, Y, w, lam)
        v = patient_mse(m.predict(Xv), Yv, ov).mean()
        if not np.isfinite(v):
            raise ValueError("nonfinite validation error")
        if best is None or v <= best[0]:
            best = (v, lam, m)
    return best


def self_test():
    rng = np.random.default_rng(0)
    # ridge with tiny penalty recovers an exact linear rule
    rows = []
    for _ in range(30):
        hd = np.sort(rng.choice(np.arange(-60, 0), 3, replace=False))
        h = rng.normal(size=(3, 5))
        td = np.array([10, 30])
        X = design(hd, h, td)
        Y = 0.3 * X[..., 0] + 0.7 * X[..., 1] + 0.5 * X[..., 2] - 0.2 * X[..., 3] + np.arange(5) * 0.1
        rows.append((X, Y))
    for kind in ("per_feature", "pooled"):
        m = Ridge(kind).fit(*stack(rows)[:3], 1e-9)
        X, Y, _, _ = stack(rows)
        assert np.abs(m.predict(X) - Y).max() < 1e-6, kind
    # slope of a straight line
    X = design(np.array([0, 2]), np.array([[1.0], [3.0]]), np.array([4]))
    assert np.allclose(X[0, 0], [3.0, 2.0, 2.0, 0.02])
    # equal patient weights
    _, _, w, _ = stack([(np.zeros((2, 1, 4)), np.zeros((2, 1))), (np.zeros((4, 1, 4)), np.zeros((4, 1)))])
    assert np.allclose(w, [.5, .5, .25, .25, .25, .25])


def main():
    from pathlib import Path
    from benchmarks.unified_abc_v1_frozen import accept, cohorts as C, freeze as F
    out = {"grid": list(GRID)}
    for name in ("HMP2", "MSK"):
        cohort = C.load(name)
        manifest, space = F.verify(Path(ROOT), name, cohort)
        rows = {}
        for k in cohort.eligible():
            (days, x), = cohort.down[k].segments.values()
            c = space.to_clr(space.transform(x).astype(np.float32)).astype(np.float64)
            hi, ti = cohort.history_index(days), cohort.target_index(days)
            if len(hi) < 2 or not len(ti):
                raise ValueError("ineligible patient")
            rows[k] = (design(days[hi], c[hi], days[ti]), c[ti])
        levels = list(cohort.params.levels)
        res = {kind: {lv: [] for lv in levels} for kind in ("per_feature", "pooled")}
        lams = {kind: {lv: [] for lv in levels} for kind in res}
        hm = []
        for r in range(3):
            for f in range(5):
                digest, truth, _ = accept.sheet(cohort, space, r, f)
                if digest != manifest["report"]["rosters"]["targets"][f"{r}{f}"]:
                    raise ValueError("target visits differ from the accepted manifest")
                val, train, test = cohort.roster(r, f)
                if sum(len(rows[k][1]) for k in test) != len(truth):
                    raise ValueError("test target rows differ")
                Xt, Yt, _, ot = stack([rows[k] for k in test])
                hm.extend(patient_mse(Xt[..., 1], Yt, ot))
                for lv in levels:
                    ids = train[:lv]
                    if len(ids) != lv:
                        raise ValueError("training roster shorter than the level")
                    for kind in res:
                        _, lam, m = fit_select(kind, [rows[k] for k in ids], [rows[k] for k in val])
                        e = patient_mse(m.predict(Xt), Yt, ot)
                        if not np.isfinite(e).all():
                            raise ValueError("nonfinite test error")
                        res[kind][lv].extend(e)
                        lams[kind][lv].append(lam)
        n = len(cohort.eligible())
        out[name] = {"patients": n, "features": space.width, "levels": levels,
                     "history_mean_check": float(np.mean(hm)),
                     **{kind: {str(lv): {"patient_macro_mse": float(np.mean(v)),
                                         "per_repeat": [float(np.mean(v[i * n:(i + 1) * n])) for i in range(3)],
                                         "penalties": dict(zip(*np.unique(lams[kind][lv], return_counts=True)))}
                            for lv, v in res[kind].items()} for kind in res}}
        for kind in res:
            for lv in levels:
                out[name][kind][str(lv)]["penalties"] = {str(k): int(c) for k, c in
                                                          out[name][kind][str(lv)]["penalties"].items()}
            if any(len(v) != 3 * n for v in res[kind].values()):
                raise ValueError("not every patient tested once per repeat")
    print(json.dumps(out, indent=1))


self_test()
if "--test" not in sys.argv:
    main()
