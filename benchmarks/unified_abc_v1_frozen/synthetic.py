"""Synthetic cohorts with known answers (no real data)."""
import numpy as np

from . import cohorts as C


def composition(z):
    e = np.exp(z - z.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def make(params=C.HMP2, n_pool=120, n_down=None, taxa=12, signal=1.0, seed=0, sources=("s1", "s2"), multi_segment=True):
    """Each person has a stable profile of SD `signal` plus unit visit noise.

    signal > 0: other visits of the same person carry information about a visit; signal = 0: they carry none.
    """
    n_down = n_down or (210 if params.name == "MSK" else 110)
    rng = np.random.default_rng([77, seed])
    centre = rng.normal(0, 1, taxa)
    lo = -30 if params.name == "MSK" else 0

    def visits(days):
        own = rng.normal(0, signal, taxa) if signal else np.zeros(taxa)
        return composition(centre + own + rng.normal(0, 1, (len(days), taxa)))

    def days_for(n, span):
        return np.sort(rng.choice(np.arange(lo, lo + span), n, replace=False))

    pool = {}
    for i in range(n_pool):
        key, src = f"pool|{i:03d}", sources[i % len(sources)]
        d = days_for(int(rng.integers(4, 9)), 112)
        segs = {f"{key}|0": (d, visits(d))}
        if multi_segment and i % 10 == 0:
            d2 = days_for(3, 60)
            segs[f"{key}|1"] = (d2, visits(d2))
        pool[key] = C.Person(key, src, segs, newborn=i % 4 == 0)
    down, strata = {}, ("CD", "UC", "nonIBD")
    for i in range(n_down):
        key = f"down|{i:03d}"
        if params.name == "MSK":
            d = np.concatenate([np.sort(rng.choice(np.arange(-30, 29), 4, replace=False)),
                                np.sort(rng.choice(np.arange(29, 85), 2, replace=False))])
        else:
            d = np.concatenate([np.sort(rng.choice(np.arange(0, 57), 4, replace=False)),
                                np.sort(rng.choice(np.arange(60, 300), 2, replace=False))])
        down[key] = C.Person(key, "down", {key: (d, visits(d))}, strata[i % 3] if params.name != "MSK" else "all")
    folds = {}
    for r in range(3):
        parts = np.array_split(np.random.default_rng([78, r]).permutation(sorted(down)), 5)
        for f in range(5):
            folds[r, f] = tuple(sorted(parts[f].tolist()))
    return C.Cohort(params, [f"g__t{j}" for j in range(taxa)], pool, down, folds)


def encoded(cohort):
    space = C.fit_space(cohort)
    return space, C.encode(cohort, space, [cohort.pool[k] for k in sorted(cohort.pool)])
