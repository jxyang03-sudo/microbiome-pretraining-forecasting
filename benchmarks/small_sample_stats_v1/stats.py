import math
from functools import lru_cache
from statistics import NormalDist

import numpy as np

BOOT = 2000
SEED = 2026112900
T95 = 2.1447866879169273  # Student t with 14 df
_NODES, _WEIGHTS = np.polynomial.laguerre.laggauss(48)
_CHI_WEIGHTS = _WEIGHTS * _NODES**6 / math.factorial(6)


def t_two_sided_14(t):
    # I_x(7, 1/2), using the finite binomial sum for integer shape 7.
    x = 14 / (14 + t * t)
    return min(1., max(0., 1 - math.sqrt(1 - x) * sum(
        math.comb(2 * k, k) * x ** k / 4 ** k for k in range(7))))


def corrected(delta, test_train_ratio=0.25):
    d = np.asarray(delta, dtype=float)
    if d.shape != (15,) or not np.isfinite(d).all():
        raise ValueError('15 finite paired folds required')
    mean = float(d.mean())
    se = float(d.std(ddof=1) * math.sqrt(1 / 15 + test_train_ratio))
    return {'mean': mean, 'se': se, 'ci95': [mean - T95 * se, mean + T95 * se],
            'p': t_two_sided_14(mean / se) if se else (1. if mean == 0 else 0.),
            'mde80': mde_multiplier() * se}


@lru_cache(maxsize=1)
def mde_multiplier():
    """Solve two-sided noncentral t power with df=14 by gamma quadrature."""
    dist = NormalDist()
    cut = T95 * np.sqrt(2 * _NODES / 14)
    lo, hi = 0., 10.
    for _ in range(38):
        mid = (lo + hi) / 2
        power = sum(w * (dist.cdf(mid - c) + dist.cdf(-mid - c)) for c, w in zip(cut, _CHI_WEIGHTS))
        if power < .8:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def stratified(labels, seed, n=BOOT):
    rng = np.random.default_rng(seed)
    y = np.asarray(labels)
    groups = [np.flatnonzero(y == label) for label in np.unique(y)]
    return np.concatenate([rng.choice(g, size=(n, len(g)), replace=True) for g in groups], axis=1)


def interval(values):
    return [float(x) for x in np.percentile(values, [2.5, 97.5])]


def ratio(num, den):
    if den[0] <= 0:
        return None
    valid = den[1:] > 0
    draws = (num[1:][valid] / den[1:][valid])
    return {'value': float(num[0] / den[0]), 'ci95_conditional': interval(draws) if len(draws) else None,
            'valid_bootstrap_draws': int(valid.sum())}


def adjust(p):
    ordered = sorted(p, key=p.__getitem__)
    x = np.asarray([p[k] for k in ordered])
    m = len(x)
    holm = np.minimum(1., np.maximum.accumulate(x * np.arange(m, 0, -1)))
    bh = np.minimum(1., np.minimum.accumulate((x * m / np.arange(1, m + 1))[::-1])[::-1])
    return {k: {'holm': float(a), 'bh': float(b), 'holm_significant': bool(a <= .05),
                'bh_significant': bool(b <= .05)} for k, a, b in zip(ordered, holm, bh)}
