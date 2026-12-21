"""Table 1: descriptive summary of the two cohorts as used by the frozen unified design (aggregates only).

Read-only: loads each cohort with the frozen package's loader, writes nothing, prints aggregate statistics.
Run from the project root through standard input:  python -B - COHORT < cohort_table.py   (U1_PACKAGE selects the package)

Downstream patients are the eligible ones (>= 2 history visits and >= 1 target visit). Visits are sampling days after
same-day merging. Per-patient summaries are taken first, then median, quartiles and range across patients.
Compositional change uses Bray-Curtis dissimilarity of the closed relative abundances in the frozen feature space
(fitted on the pretraining-training people, `other` included): (i) between consecutive history visits, averaged within
patient; (ii) between the last history visit and each target visit, averaged within patient.

v2 (after review): the feature space is the accepted one of the frozen run, loaded and checked with the frozen
`freeze.verify` (cohort content, code, environment and space file against the manifest), and its digest must equal the
`transform` recorded in the frozen Scratch audits of both models (repeat 0, fold 0, seed 0). A refit is compared with it
(feature names, aggregation matrix, eps, mean and SD) and the differences are reported; the first retained sampling day of each eligible patient is summarised; the
newborn flag is reported only where the loader assesses it (HMP2; not assessed for MSK).
"""
from pathlib import Path
import importlib
import json
import os
import sys

import numpy as np

PKG = os.environ.get("U1_PACKAGE", "unified_abc_v1_frozen")
CO = importlib.import_module(f"benchmarks.{PKG}.cohorts")


def summary(values):
    v = np.asarray(values, float)
    q = np.quantile(v, [0, .25, .5, .75, 1])
    return {"n": int(v.size), "median": float(q[2]), "q1": float(q[1]), "q3": float(q[3]), "min": float(q[0]),
            "max": float(q[4]), "mean": float(v.mean())}


def bray_curtis(a, b):
    return float(np.abs(a - b).sum() / (a + b).sum())


def main(name):
    cohort = CO.load(name)
    FZ = importlib.import_module(f"benchmarks.{PKG}.freeze")
    _, space = FZ.verify(Path(f"benchmarks/{PKG}/runs/formal"), name, cohort)
    refit = CO.fit_space(cohort)
    refit_check = {"names_equal": refit.names == space.names, "M_equal": bool(np.array_equal(refit.M, space.M)),
                   "eps_equal": refit.eps == space.eps, "max_abs_mean_diff": float(np.abs(refit.mean - space.mean).max()),
                   "max_abs_sd_diff": float(np.abs(refit.sd - space.sd).max())}
    frozen = Path(f"benchmarks/{PKG}/runs/formal/downstream")
    recorded = {m: json.loads((frozen / f"{name}_{m}_r0_f0_scratch_0" / "audit.json").read_text())["transform"]
                for m in ("M2", "TPG")}
    if set(recorded.values()) != {space.digest()}:
        raise ValueError("The accepted feature space differs from the frozen audits")
    elig = cohort.eligible()
    rows = {k: [] for k in ("history_visits", "target_visits", "all_visits", "history_interval_median",
                            "gap_last_history_to_target_median", "history_span_days", "bc_consecutive_history",
                            "bc_last_history_to_target", "first_target_day", "last_target_day", "first_sampling_day")}
    strata = {}
    for k in elig:
        p = cohort.down[k]
        days, x = next(iter(p.segments.values()))
        h, t = cohort.history_index(days), cohort.target_index(days)
        y = space.compose(x)
        strata[p.stratum] = strata.get(p.stratum, 0) + 1
        rows["history_visits"].append(h.size)
        rows["target_visits"].append(t.size)
        rows["all_visits"].append(len(days))
        rows["history_interval_median"].append(float(np.median(np.diff(days[h]))))
        rows["history_span_days"].append(float(days[h][-1] - days[h][0]))
        rows["gap_last_history_to_target_median"].append(float(np.median(days[t] - days[h][-1])))
        rows["first_target_day"].append(float(days[t][0]))
        rows["first_sampling_day"].append(float(days[0]))
        rows["last_target_day"].append(float(days[t][-1]))
        rows["bc_consecutive_history"].append(float(np.mean([bray_curtis(y[a], y[b]) for a, b in zip(h, h[1:])])))
        rows["bc_last_history_to_target"].append(float(np.mean([bray_curtis(y[h[-1]], y[j]) for j in t])))
    pool_sources = {}
    for p in cohort.pool.values():
        pool_sources[p.source] = pool_sources.get(p.source, 0) + 1
    pool_days = [sum(len(d) for d, _ in p.segments.values()) for p in cohort.pool.values()]
    out = {
        "cohort": name, "package": PKG,
        "params": {"history_days": list(cohort.params.history), "target_days": list(cohort.params.target),
                   "levels": list(cohort.params.levels), "validation_patients": cohort.params.nval,
                   "pretraining_validation_fraction": cohort.params.holdout},
        "features": {"raw_taxa": len(cohort.features), "model_features_including_other": space.width,
                     "transform_digest": space.digest(), "matches_frozen_scratch_audits": True,
                     "refit_comparison": refit_check},
        "downstream": {"patients_loaded": len(cohort.down), "eligible": len(elig), "strata": strata,
                       "first_sampling_day_after_day0": int(sum(d > 0 for d in rows["first_sampling_day"])),
                       **{k: summary(v) for k, v in rows.items()}},
        "pretraining_pool": {"people": len(cohort.pool), "training": len(cohort.train), "validation": len(cohort.val),
                             "sources": len(pool_sources),
                             "largest_source_share": max(pool_sources.values()) / len(cohort.pool),
                             "source_counts": pool_sources if len(pool_sources) <= 3 else None,
                             "newborn": sum(p.newborn for p in cohort.pool.values()) if name == "HMP2" else None,
                             "sampling_days_total": int(sum(pool_days)), "sampling_days_per_person": summary(pool_days)},
    }
    print(json.dumps(out, indent=1))


main(sys.argv[1])
