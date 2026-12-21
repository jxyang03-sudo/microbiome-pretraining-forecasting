"""Paired HallAB estimates, conditional on the saved fits. No patient keys in the output."""
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np

from .panel import LEVELS, MODELS, TAGS, require, read, checked, frozen

BH_FILE = Path("benchmarks/unified_abc_v1_posthoc8/bh8.json")
BH_SHA = "315d3ad99ae0e69faab907f4f9b4c6887a80ecfab442021347b1633c81668a3a"
PAIRS = {"A": (("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch")),
         "B": (("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch"))}
FAMILY = tuple((line, lv, m, a, b) for line in PAIRS for lv in LEVELS for m in MODELS for a, b in PAIRS[line])
KEYS = tuple(product(MODELS, TAGS, LEVELS, range(3), range(5), range(3)))


def internal():
    raw = read(checked(BH_FILE, BH_SHA))
    rows = [r for r in raw["rows"] if r["cohort"] == "HMP2"]
    require(len(rows) == 60 and raw["family_size"] == 120, "Incomplete internal family")
    out = {}
    for k, r in zip(FAMILY, rows, strict=True):
        require(k == tuple(r[t] for t in ("line", "level", "model", "first", "second"))
                and r["n_patients"] == 107, "Wrong internal reference")
        out[k] = r["mean_difference"]
    return out


def sign(v):
    return "negative" if v < 0 else "positive" if v > 0 else "zero"


def ci(z):
    return np.quantile(z, [.025, .975]).tolist()


def interval_class(limits):
    a, b = limits
    return "below" if b < 0 else "above" if a > 0 else "includes_zero"


def estimates(x, idx, denominator=None):
    x = np.asarray(x, float)
    require(x.ndim == 1 and len(x) and np.isfinite(x).all(), "Invalid patient errors")
    out = {"mean": float(x.mean())}
    if idx is not None:
        out["ci95"] = ci(x[idx].mean(1))
    if len(x) > 1:
        leave = np.array([np.delete(x, i).mean() for i in range(len(x))])
        out["loo_range"] = [float(leave.min()), float(leave.max())]
        out["loo_direction_stable"] = bool((np.sign(leave) == np.sign(x.mean())).all())
    if denominator is None:
        return out
    s = np.asarray(denominator, float)
    require(s.shape == x.shape and np.isfinite(s).all() and (s >= 0).all(), "Invalid paired denominator")
    out.update(first_lower=float(np.mean(x < 0)), direction=sign(x.mean()), denominator_mean=float(s.mean()),
               relative_pct=float(100*x.mean()/s.mean()) if s.mean() else None)
    if len(x) > 1:
        ds = np.array([np.delete(s, i).mean() for i in range(len(x))])
        out["loo_pct_range"] = [float(min(100*leave/ds)), float(max(100*leave/ds))] if (ds > 0).all() else None
    if idx is not None:
        ds = s[idx].mean(1)
        out.update(relative_ci95=ci(100*x[idx].mean(1)/ds) if (ds > 0).all() else None,
                   relative_undefined_resamples=int((ds == 0).sum()),
                   interval_class=interval_class(out["ci95"]))
    return out


def validate_cube(data, shape):
    x = np.asarray(data, float)
    require(x.shape == shape and np.isfinite(x).all() and (x >= 0).all(), "Incomplete or invalid fold scores")
    return x


def summarize(scores, references, n, baseline):
    # One fixed, sorted participant order for both architectures and all references.
    require(n > 0 and set(scores) == set(KEYS) and set(baseline) == set(FAMILY), "Incomplete score grid")
    require({"History Mean", "Last Observation"} <= set(references)
            <= {"History Mean", "Last Observation", "LME", "pooled ridge"}, "Unexpected reference set")
    idx = np.random.default_rng(2026122101).integers(n, size=(2000, n)) if n >= 20 else None
    test_rng = np.random.default_rng(2026122102)
    absolute, paired, main, ref_rows, means = [], [], [], [], {}
    for ref, data in references.items():
        sizes = LEVELS if ref in ("LME", "pooled ridge") else (None,)
        require(set(data) == set(sizes), "Incomplete reference")
        for lv in sizes:
            arr = validate_cube(data[lv], (3, 5, n) if lv else (n,))
            ref_rows.append(dict(reference=ref, level=lv, **estimates(arr.reshape(-1, n).mean(0), idx)))
    for m, arm, lv in product(MODELS, TAGS, LEVELS):
        arr = [scores[m, arm, lv, r, f, s] for r, f, s in product(range(3), range(5), range(3))]
        fold = validate_cube(arr, (45, n)).reshape(3, 5, 3, n).mean(2)
        avg = means[m, arm, lv] = fold.mean((0, 1))
        label = dict(model=m, arm=arm, level=lv)
        absolute.append(dict(**label, **estimates(avg, idx)))
        for ref, data in references.items():
            base = data[None] if None in data else data[lv]
            diff = (fold - base).mean((0, 1))
            paired.append(dict(**label, reference=ref, **estimates(diff, idx, np.asarray(base).reshape(-1,n).mean(0))))
    for k in FAMILY:
        line, lv, m, first, second = k
        diff = means[m, first, lv] - means[m, second, lv]
        row = dict(line=line, model=m, level=lv, first=first, second=second,
                   **estimates(diff, idx, means[m, "Scratch", lv]))
        row["hmp2_direction"] = sign(baseline[k])
        row["agreement"] = ("zero" if "zero" in (row["direction"], row["hmp2_direction"])
                            else "same" if row["direction"] == row["hmp2_direction"] else "opposite")
        if n >= 20:
            stats = frozen.module("stats")
            require(stats.PERMUTATIONS == 20000, "Wrong sign-flip budget")
            row["p"] = float(stats.sign_flip(diff, test_rng))
        main.append(row)
    if n >= 20:
        from benchmarks.paper1_results_v1.build import bh
        for row, q in zip(main, bh([r["p"] for r in main]), strict=True):
            row["q_bh"] = float(q)
    return dict(n_patients=n, models_per_cell=45, arm_errors=absolute, references=ref_rows,
                resampling=(dict(bootstrap=2000, bootstrap_seed=2026122101, sign_flips=20000,
                                 sign_flip_seed=2026122102, generator="PCG64") if n >= 20 else None),
                primary=main, reference_contrasts=paired, bh_family_size=60 if n >= 20 else 0,
                interval_counts=dict(Counter(r["interval_class"] for r in main)) if idx is not None else None,
                direction_counts=dict(Counter(r["agreement"] for r in main)),
                note="Exploratory. Patient-macro CLR MSE. Primary percentages use Scratch. "
                     "Reference contrasts use the named reference. No prediction ensembling.")
