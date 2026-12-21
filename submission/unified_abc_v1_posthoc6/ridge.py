"""Ridge reference of research_reports/unified_design_v1_20261129/linear_baselines_20261208/linear.py (sha f8ce8ef7...).

Copied unchanged (design, _solve, Ridge, stack, patient_mse, fit_select, GRID) so the per-patient errors can be kept; the
original is a standard-input script that runs on import. test_paired6 checks agreement with the original where it exists.
"""
import numpy as np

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
