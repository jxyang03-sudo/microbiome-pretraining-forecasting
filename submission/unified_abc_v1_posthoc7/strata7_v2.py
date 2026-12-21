"""Strata of patient characteristics with the reference forecasts added (v2 of strata7; strata7.json is kept unchanged).

Question: within strata of realized change (and the other Table 1 characteristics), how do the pretrained arms compare
with History Mean, Last Observation, the linear mixed-effects model and the pooled ridge regression? Descriptive and
exploratory; read-only; one aggregate JSON written exclusively; no per-patient value.

Forecasts: Scratch, Ah15, P2p, P1h15 (posthoc6 reading and checks), LME and pooled ridge (posthoc6 fits with all its gates),
History Mean and Last Observation (computed from the frozen CLR rows as in linear_baselines; they do not depend on the
fold). Neural error per patient: seed mean within repeat, then the mean over repeats; LME and ridge: mean over repeats.
Strata: exactly those of strata7 (same characteristics, cuts and merging rule). Per stratum and level (8, 64): the
stratum's mean error of every forecast with a 95% stratified patient-bootstrap interval, and paired differences
arm - reference (percent of the reference error) with intervals and the share of patients with lower arm error.
Gates: every posthoc6 gate; History Mean and Last Observation over all patients reproduce the simple-baseline aggregate;
the characteristics reproduce Table 1; the strata equal those of strata7.json (SHA-256 checked).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc6 import paired6 as P6
from submission.unified_abc_v1_posthoc7 import strata7 as S7

OUT = Path("benchmarks/unified_abc_v1_posthoc7/strata7_v2.json")
S7_FILE = Path("benchmarks/unified_abc_v1_posthoc7/strata7.json")
S7_SHA256 = "3b03b8e5620ac47e01cbcdfdb6b1f011620f4f10711197363a38f4bfc3b1f59c"
ARMS = ("Scratch", "Ah15", "P2p", "P1h15")
REFS = ("history_mean", "last_observation", "lme", "pooled_ridge")
# simple_baselines_20261201/aggregate.json (sha 9e9f60d1...)
REFERENCE_LAST_OBSERVATION = {"HMP2": 7.863284331523171, "MSK": 9.03261980755797}
SEED = 2026121103
NOTE = ("Exploratory description: errors of pretrained arms and reference forecasts within strata of patient "
        "characteristics; strata describe patients and are not selection rules. 95% stratified patient-bootstrap intervals "
        "without multiplicity adjustment; no test, no p or q value. Negative differences: the neural arm has the lower "
        "error. Aggregates only.")


def simple_errors(cohort, space):
    """{pid: {'history_mean': mse, 'last_observation': mse}} on the frozen CLR rows (linear.py / baselines.py)."""
    out = {}
    for k in cohort.eligible():
        (days, x), = cohort.down[k].segments.values()
        c = space.to_clr(space.transform(x).astype(np.float32)).astype(np.float64)
        hi, ti = cohort.history_index(days), cohort.target_index(days)
        if len(hi) < 2 or not len(ti):
            raise ValueError("ineligible patient")
        h, t = c[hi], c[ti]
        out[k] = {"history_mean": float(((h.mean(0)[None] - t) ** 2).mean(1).mean()),
                  "last_observation": float(((h[-1][None] - t) ** 2).mean(1).mean())}
    return out


def check_simple(cohort_name, err):
    hm = float(np.mean([v["history_mean"] for v in err.values()]))
    lo = float(np.mean([v["last_observation"] for v in err.values()]))
    want_hm, want_lo = P6.LP.REFERENCE_HISTORY_MEAN[cohort_name], REFERENCE_LAST_OBSERVATION[cohort_name]
    if abs(hm - want_hm) > 1e-9 * want_hm or abs(lo - want_lo) > 1e-9 * want_lo:
        raise ValueError(f"{cohort_name}: History Mean or Last Observation not reproduced ({hm!r}, {lo!r})")


def check_strata(cohort_name, strata, published):
    """The strata (sizes and value ranges) must equal those of strata7.json."""
    want = published["cohorts"][cohort_name]["characteristics"]
    got = {f: {"strata": info, **extra} for f, (_, info, extra) in strata.items()}
    if not P6.same(json.loads(json.dumps(got)), want):
        raise ValueError(f"{cohort_name}: strata differ from strata7.json")


def errors_by_patient(ids, data, lme, ridge, simple, lv):
    """{forecast: array over ids} of patient errors at one level."""
    out = {arm: np.array([P6.patient_mean(data[arm, lv][p]) for p in ids]) for arm in ARMS}
    for name, ref in (("lme", lme), ("pooled_ridge", ridge)):
        rows = ref[lv]
        if sorted(rows) != ids or any(set(rows[p]) != {0, 1, 2} for p in ids):
            raise ValueError(f"{name}: patients or repeats incomplete")
        out[name] = np.array([np.mean([rows[p][r] for r in range(3)]) for p in ids])
    for name in ("history_mean", "last_observation"):
        out[name] = np.array([simple[p][name] for p in ids])
    if any(not np.all(np.isfinite(v)) or np.any(v <= 0) for v in out.values()):
        raise ValueError("Invalid patient error")
    return out


def interval(x, q=(.025, .975)):
    return [float(np.quantile(x, v)) for v in q]


def stratum_summary(err, sel, draws):
    absolute = {k: {"mean": float(v[sel].mean()), "ci95": interval(v[sel][draws].mean(1))} for k, v in err.items()}
    diffs = {}
    for a in ARMS:
        for r in REFS:
            d, den = err[a][sel] - err[r][sel], err[r][sel]
            num, dd = d[draws].mean(1), den[draws].mean(1)
            diffs[f"{a} - {r}"] = {"mean_difference": float(d.mean()), "ci95": interval(num),
                                   "relative_pct": float(d.mean() / den.mean() * 100),
                                   "relative_pct_ci95": interval(num / dd * 100),
                                   "share_arm_lower": float(np.mean(d < 0))}
    return {"patients": int(len(sel)), "absolute": absolute, "differences": diffs}


def summarise(ids, strata, err_by_level, cohort_name, boot=P6.BOOT):
    out = {}
    for lv, err in err_by_level.items():
        whole = np.arange(len(ids))
        dw = np.random.default_rng(S7.seed_for(SEED, cohort_name, "all")).integers(0, len(ids), (boot, len(ids)))
        row = {"all": stratum_summary(err, whole, dw)}
        for f, (lab, info, _) in strata.items():
            groups = []
            for g in range(lab.max() + 1):
                sel = np.flatnonzero(lab == g)
                draws = np.random.default_rng(S7.seed_for(SEED, cohort_name, f, g)).integers(0, len(sel), (boot, len(sel)))
                groups.append({**info[g], **stratum_summary(err, sel, draws)})
            row[f] = groups
        out[str(lv)] = row
    return out


def collect(root):
    from submission.unified_abc_v1 import common as C
    raw = S7_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != S7_SHA256:
        raise ValueError("strata7.json changed")
    published = json.loads(raw)
    got = P6.collect(root)                                         # posthoc6 gates, LME and ridge fits, archives
    context = C.module("stats").Context(root)
    out = {}
    for c in P6.COHORTS:
        chars = S7.characteristics(context.cohort[c], context.space[c])
        S7.check_characteristics(c, chars)
        ids = sorted(chars)
        strata = S7.stratifications(ids, chars, c)
        check_strata(c, strata, published)
        simple = simple_errors(context.cohort[c], context.space[c])
        check_simple(c, simple)
        lme = {lv: got["lme"][c, lv] for lv in S7.LEVELS7}
        ridge = {lv: got["ridge"][c, lv] for lv in S7.LEVELS7}
        out[c] = {"patients": len(ids), "models": {}}
        for m in P6.MODELS:
            data = got["settings"][c, m]
            if sorted(data["Scratch", S7.LEVELS7[0]]) != ids:
                raise ValueError(f"{c} {m}: test patients differ from the eligible patients")
            err = {lv: errors_by_patient(ids, data, lme, ridge, simple, lv) for lv in S7.LEVELS7}
            out[c]["models"][m] = summarise(ids, strata, err, c)
    return out


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish
    root, out = Path(root), Path(out)
    for r in (root, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    result = {"note": NOTE, "levels": list(S7.LEVELS7), "arms": list(ARMS), "references": list(REFS),
              "strata_source": {"file": str(S7_FILE), "sha256": S7_SHA256}, "bootstrap": {"draws": P6.BOOT, "seed": SEED},
              "cohorts": collect(root)}
    data = json.dumps(json.loads(json.dumps(result, allow_nan=False)), indent=1).encode("utf-8")
    publish(out, data)
    print(out, hashlib.sha256(data).hexdigest())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    from submission.unified_abc_v1 import common as C
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
