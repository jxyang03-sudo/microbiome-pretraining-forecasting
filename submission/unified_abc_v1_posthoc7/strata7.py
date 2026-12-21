"""Who benefits: paired differences between arms within strata of patient characteristics (descriptive, exploratory).

Requested by the researcher on 2026-12-11. Read-only on every run folder; writes one aggregate JSON file outside the run
folders and never overwrites it. No per-patient value is written; strata are reported by size and value range only.

Patient characteristics (definitions of Table 1, research_reports/unified_design_v1_20261129/table1_20261210/cohort_table.py,
on the accepted frozen feature space):
    history_visits             number of history visits;
    history_interval_median    median days between consecutive history visits;
    bc_consecutive_history     mean Bray-Curtis dissimilarity between consecutive history visits;
    bc_last_history_to_target  mean Bray-Curtis dissimilarity between the last history visit and each target visit
                               (realized change; a description of the outcome, never an input or a selection rule);
    diagnosis                  HMP2 only: CD, UC or non-IBD (the fold stratification label).
Continuous characteristics are cut at their within-cohort tertiles (value cuts, so tied values share a stratum; a value
equal to a cut joins the lower stratum). Empty strata are dropped, and while a stratum has fewer than MIN_GROUP patients it
joins the adjacent stratum with the closer median (the lower one on a tie).

Arms: Scratch, Ah15, As15, P2p, P1h15 (archives read and checked by posthoc6.read_setting). Contrasts: each pretrained arm
minus Scratch, Ah15 - As15 and P2p - P1h15, at 8 and 64 labeled patients per fold. Per patient: seed mean within repeat,
then the mean over repeats (fig_data convention), per arm; the difference of the two patient means.
Per stratum: mean difference, percentage of the stratum's Scratch error, share of patients with lower error for the first
arm, and a 95% interval from 2,000 resamples of the stratum's patients (stratified bootstrap; seed derived from SEED and
the cohort, characteristic and stratum). Highest minus lowest stratum: difference of the two stratum means, interval from
the same independent draws (ordered characteristics only, not diagnosis). All patients: the same quantities without strata (must reproduce the figure data).
Gates: the cohort-level means of the four characteristics and the diagnosis counts reproduce Table 1 (cohort_*_v2.json);
the patients of every setting are exactly the eligible patients.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc6 import paired6 as P6

OUT = Path("benchmarks/unified_abc_v1_posthoc7/strata7.json")
ARMS7 = {**P6.ARMS, "As15": (P6.A_ROOT, "A.P1.As15")}
ALL7 = ("Scratch", "Ah15", "As15", "P2p", "P1h15")
CONTRASTS = (("P2p", "Scratch"), ("P1h15", "Scratch"), ("Ah15", "Scratch"), ("As15", "Scratch"),
             ("Ah15", "As15"), ("P2p", "P1h15"))
LEVELS7 = (8, 64)
FEATURES = ("history_visits", "history_interval_median", "bc_consecutive_history", "bc_last_history_to_target")
MIN_GROUP, BOOT, SEED = 15, 2000, 2026121102
# Table 1 (table1_20261210/cohort_{HMP2,MSK}_v2.json): cohort means of the per-patient characteristics and the strata
REFERENCE_MEANS = {
    "HMP2": {"history_visits": 3.7850467289719627, "history_interval_median": 16.94392523364486,
             "bc_consecutive_history": 0.3381347665730969, "bc_last_history_to_target": 0.4070452993178124},
    "MSK": {"history_visits": 9.161904761904761, "history_interval_median": 4.454761904761905,
            "bc_consecutive_history": 0.5018373385012929, "bc_last_history_to_target": 0.6627891891125322}}
REFERENCE_STRATA = {"HMP2": {"CD": 50, "UC": 30, "nonIBD": 27}, "MSK": {"all": 210}}
NOTE = ("Exploratory description of heterogeneity in the paired differences across patient characteristics; strata are "
        "descriptions, not selection rules. 95% stratified patient-bootstrap intervals without multiplicity adjustment; "
        "no test, no p or q value. Negative: the first arm has the lower error. Aggregates only.")


# ------------------------------------------------------------------ characteristics (Table 1 definitions)
def bray_curtis(a, b):
    return float(np.abs(a - b).sum() / (a + b).sum())


def characteristics(cohort, space):
    """{pid: {feature: value, 'diagnosis': stratum}} of the eligible patients."""
    out = {}
    for k in cohort.eligible():
        p = cohort.down[k]
        days, x = next(iter(p.segments.values()))
        h, t = cohort.history_index(days), cohort.target_index(days)
        if len(h) < 2 or not len(t):
            raise ValueError("ineligible patient")
        y = space.compose(x)
        out[k] = {"history_visits": float(h.size),
                  "history_interval_median": float(np.median(np.diff(days[h]))),
                  "bc_consecutive_history": float(np.mean([bray_curtis(y[a], y[b]) for a, b in zip(h, h[1:])])),
                  "bc_last_history_to_target": float(np.mean([bray_curtis(y[h[-1]], y[j]) for j in t])),
                  "diagnosis": p.stratum}
    return out


def check_characteristics(cohort_name, chars):
    for f, want in REFERENCE_MEANS[cohort_name].items():
        got = float(np.mean([v[f] for v in chars.values()]))
        if not abs(got - want) <= 1e-9 * abs(want):
            raise ValueError(f"{cohort_name} {f}: mean {got!r} does not reproduce Table 1 ({want!r})")
    counts = {}
    for v in chars.values():
        counts[v["diagnosis"]] = counts.get(v["diagnosis"], 0) + 1
    if counts != REFERENCE_STRATA[cohort_name]:
        raise ValueError(f"{cohort_name}: strata {counts} do not reproduce Table 1")


# ------------------------------------------------------------------ strata
def tertile_groups(values, minimum=MIN_GROUP):
    """values (n,). Returns labels (n,) in 0..k-1 ordered by value, after dropping empty strata and merging small ones."""
    v = np.asarray(values, float)
    cuts = np.quantile(v, [1 / 3, 2 / 3])
    layer = np.searchsorted(cuts, v, side="left")          # v <= cut1 -> 0, cut1 < v <= cut2 -> 1, else 2
    groups = [[k] for k in range(3) if np.any(layer == k)]
    while len(groups) > 1:
        sizes = [int(np.isin(layer, g).sum()) for g in groups]
        if min(sizes) >= minimum:
            break
        i = sizes.index(min(sizes))
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            m = np.median(v[np.isin(layer, groups[i])])
            left = abs(m - np.median(v[np.isin(layer, groups[i - 1])]))
            right = abs(np.median(v[np.isin(layer, groups[i + 1])]) - m)
            j = i - 1 if left <= right else i + 1
        a, b = sorted((i, j))
        groups[a:b + 1] = [groups[a] + groups[b]]
    final = {k: i for i, g in enumerate(groups) for k in g}
    return np.array([final[k] for k in layer]), cuts


def stratifications(ids, chars, cohort_name):
    """{characteristic: (labels (n,), [stratum descriptions])}, patients in the order of ids."""
    out = {}
    for f in FEATURES:
        v = np.array([chars[p][f] for p in ids])
        lab, cuts = tertile_groups(v)
        out[f] = (lab, [{"patients": int((lab == g).sum()), "min": float(v[lab == g].min()), "max": float(v[lab == g].max()),
                         "median": float(np.median(v[lab == g]))} for g in range(lab.max() + 1)],
                  {"tertile_cuts": cuts.tolist()})
    if cohort_name == "HMP2":
        names = sorted({chars[p]["diagnosis"] for p in ids})
        lab = np.array([names.index(chars[p]["diagnosis"]) for p in ids])
        out["diagnosis"] = (lab, [{"label": n, "patients": int((lab == g).sum())} for g, n in enumerate(names)], {})
    return out


# ------------------------------------------------------------------ summaries
def seed_for(*parts):
    return int.from_bytes(hashlib.sha256(json.dumps([SEED, *parts]).encode()).digest()[:8], "little")


def describe(d, scratch, draws):
    """d, scratch (n,) of one stratum; draws (boot, n) indices into the stratum."""
    num, den = d[draws].mean(1), scratch[draws].mean(1)
    return {"patients": int(len(d)), "scratch_macro_mse": float(scratch.mean()), "mean_difference": float(d.mean()),
            "ci95": [float(np.quantile(num, q)) for q in (.025, .975)],
            "relative_pct_of_scratch": float(d.mean() / scratch.mean() * 100),
            "relative_pct_ci95": [float(np.quantile(num / den * 100, q)) for q in (.025, .975)],
            "share_first_lower": float(np.mean(d < 0))}, num


def summarise_setting(data, ids, strata, cohort_name, boot=BOOT):
    """Rows for one (cohort, model): {level: {contrast: {'all': ..., characteristic: {...}}}}."""
    out = {}
    for lv in LEVELS7:
        pm = {arm: np.array([P6.patient_mean(data[arm, lv][p]) for p in ids]) for arm in ALL7}
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        out[str(lv)] = {}
        for a, b in CONTRASTS:
            d = pm[a] - pm[b]
            whole = np.random.default_rng(seed_for(cohort_name, "all")).integers(0, len(ids), (boot, len(ids)))
            row = {"all": describe(d, pm["Scratch"], whole)[0]}
            for f, (lab, info, extra) in strata.items():
                groups, means = [], []
                for g in range(lab.max() + 1):
                    sel = np.flatnonzero(lab == g)
                    draws = np.random.default_rng(seed_for(cohort_name, f, g)).integers(0, len(sel), (boot, len(sel)))
                    summary, m = describe(d[sel], pm["Scratch"][sel], draws)
                    groups.append({**info[g], **summary})
                    means.append(m)
                contrast = None
                if len(groups) > 1 and f != "diagnosis":                 # ordered characteristics only
                    gap = means[-1] - means[0]
                    contrast = {"last_minus_first": groups[-1]["mean_difference"] - groups[0]["mean_difference"],
                                "ci95": [float(np.quantile(gap, q)) for q in (.025, .975)]}
                row[f] = {**extra, "strata": groups, "last_minus_first_stratum": contrast}
            out[str(lv)][f"{a} - {b}"] = row
    return out


# ------------------------------------------------------------------ entry
def collect(root):
    from submission.unified_abc_v1 import common as C
    stats = C.module("stats")
    if tuple(stats.COHORTS) != P6.COHORTS:
        raise ValueError("Cohorts differ from the frozen package")
    context = stats.Context(root)                                  # frozen inputs, code, environment and feature space
    out = {}
    for c in P6.COHORTS:
        chars = characteristics(context.cohort[c], context.space[c])
        check_characteristics(c, chars)
        ids = sorted(chars)
        strata = stratifications(ids, chars, c)
        out[c] = {"patients": len(ids),
                  "characteristics": {f: {"strata": info, **extra} for f, (_, info, extra) in strata.items()},
                  "models": {}}
        for m in P6.MODELS:
            data = P6.read_setting(c, m, arms=ARMS7)
            if sorted(data["Scratch", LEVELS7[0]]) != ids:
                raise ValueError(f"{c} {m}: test patients differ from the eligible patients")
            out[c]["models"][m] = summarise_setting(data, ids, strata, c)
    return out


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish
    root, out = Path(root), Path(out)
    for r in (root, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    result = {"note": NOTE, "levels": list(LEVELS7), "contrasts": [f"{a} - {b}" for a, b in CONTRASTS],
              "minimum_stratum": MIN_GROUP, "bootstrap": {"draws": BOOT, "seed": SEED}, "cohorts": collect(root)}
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
