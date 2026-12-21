"""Descriptive reference forecasts (last observation, history mean) on the frozen target visits. Read-only, aggregates only.

Run from the project root through standard input. Reads no prediction, no model weight and no training log.
"""
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = "benchmarks/unified_abc_v1_frozen/runs/formal"


def forecasts(history):
    """history: (visits, features) CLR values in time order."""
    return {"last_observation": history[-1], "history_mean": history.mean(0)}


def patient_errors(history, truth):
    """Per-patient MSE: features first, then target visits (as in the frozen evaluation)."""
    return {k: float((((p[None] - truth) ** 2).mean(1)).mean()) for k, p in forecasts(history).items()}


def self_test():
    h = np.array([[0., 0.], [2., 4.]])
    t = np.array([[2., 4.], [1., 2.], [3., 4.]])
    e = patient_errors(h, t)
    assert abs(e["last_observation"] - np.mean([0, 2.5, .5])) < 1e-12
    assert abs(e["history_mean"] - np.mean([2.5, 0, 4.])) < 1e-12
    one = patient_errors(h[:1], t[:1])                          # a genuine zero is data
    assert one["last_observation"] == one["history_mean"] == 10.0


def main():
    from pathlib import Path
    from benchmarks.unified_abc_v1_frozen import accept, cohorts as C, freeze as F
    out = {}
    for name in ("HMP2", "MSK"):
        cohort = C.load(name)
        manifest, space = F.verify(Path(ROOT), name, cohort)
        enc = {}
        for k in cohort.eligible():
            (days, x), = cohort.down[k].segments.values()
            c = space.to_clr(space.transform(x).astype(np.float32))          # the route of the frozen archive
            enc[k] = c[cohort.history_index(days)], c[cohort.target_index(days)]
            if len(enc[k][0]) < 2 or not len(enc[k][1]):
                raise ValueError("ineligible patient")
        err = {k: patient_errors(*v) for k, v in enc.items()}
        seen = []
        for r in range(3):                                                   # second route: the frozen expected archive of every fold
            for f in range(5):
                digest, truth, past = accept.sheet(cohort, space, r, f)
                if digest != manifest["report"]["rosters"]["targets"][f"{r}{f}"]:
                    raise ValueError("target visits differ from the accepted manifest")
                a = b = 0
                for k in cohort.roster(r, f)[2]:
                    nh, nt = len(enc[k][0]), len(enc[k][1])
                    e = patient_errors(past[a:a + nh], truth[b:b + nt])
                    a, b = a + nh, b + nt
                    if any(abs(e[m] - err[k][m]) > 1e-4 * (1 + e[m]) for m in e):
                        raise ValueError("the two routes differ")
                    seen.append((r, k))
                if (a, b) != (len(past), len(truth)):
                    raise ValueError("unused rows")
        if sorted(seen) != sorted((r, k) for r in range(3) for k in err):
            raise ValueError("not every eligible patient is tested once per repeat")
        cols = {m: np.array([e[m] for e in err.values()]) for m in ("last_observation", "history_mean")}
        if not all(np.isfinite(v).all() for v in cols.values()):
            raise ValueError("nonfinite error")
        out[name] = {"patients": len(err), "target_visits": sum(len(v[1]) for v in enc.values()), "features": space.width,
                     **{m: {"patient_macro_mse": float(v.mean()), "sd_between_patients": float(v.std(ddof=1)),
                            "median": float(np.median(v))} for m, v in cols.items()},
                     "share_history_mean_lower": float(np.mean(cols["history_mean"] < cols["last_observation"]))}
    print(json.dumps(out, indent=1))


self_test()
if "--test" not in sys.argv:
    main()
