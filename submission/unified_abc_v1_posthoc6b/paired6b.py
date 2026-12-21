"""Paired intervals of paired6 extended to all four pretrained arms (adds single-visit pretraining, A.P1.As15).

Researcher's decision of 2026-12-19: the comparisons with the linear references and across training sizes cover every
pretrained arm, Scratch, A with history (Ah15), A single visit (As15), B P1 (P1h15) and B P2 (P2p). paired6
(submission/unified_abc_v1_posthoc6, result benchmarks/unified_abc_v1_posthoc6/paired6.json, sha 046759db...) covered
Scratch and three arms; it is not changed.

Everything is computed by the functions of paired6 and posthoc3 (archive reading and pairing checks, LME refit, pooled
ridge, gates, bootstrap draws, row summaries). Only the functions that hold the arm list (equivalence, reference_rows,
collect, analyse) are restated here with the arm list as an argument; their arithmetic is that of paired6. The bootstrap
draws depend only on the cohort (same seeds and patient order as paired6), so adding an arm leaves every other row
unchanged.

Gates (any failure stops the run before writing), in addition to all paired6 gates:
  - paired6.json has the recorded SHA-256;
  - every row of paired6.json (equivalence rows of Ah15, P2p and P1h15; LME and pooled-ridge rows of Scratch, Ah15, P2p
    and P1h15) is reproduced field by field (relative 1e-9 for floats), and the LME and pooled-ridge records equal those
    of paired6.json;
  - the only new rows are those of As15: 2 x 2 x 15 equivalence rows and 20 rows per reference.
Writes one aggregate JSON, benchmarks/unified_abc_v1_posthoc6b/paired6b.json, exclusively; no per-patient value.
Run (cluster, frozen environment): python -B -m submission.unified_abc_v1_posthoc6b.paired6b
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc3 import lme_paired as LP, pairing as PA
from submission.unified_abc_v1_posthoc6 import paired6 as P6

OUT = Path("benchmarks/unified_abc_v1_posthoc6b/paired6b.json")
PAIRED6 = Path("benchmarks/unified_abc_v1_posthoc6/paired6.json")
PAIRED6_SHA256 = "046759db4479f59c6a1f0f68291e26304bf0c8605889480ff9a10eb9aaac6fc9"
ARMS = {"Ah15": (P6.A_ROOT, "A.P1.Ah15"), "As15": (P6.A_ROOT, "A.P1.As15"),
        "P1h15": (P6.B_ROOT, "B.P1.P1h15"), "P2p": (P6.B_ROOT, "B.P2.P2p")}
ALL = ("Scratch", *ARMS)
NEW = "As15"
NOTE = ("Part 1: pretrained arm at a training size minus Scratch at an equal or larger training size, same test patients. "
        "Part 2: arm minus LME and arm minus pooled ridge, paired by patient and outer repeat. Arms: Scratch, Ah15, "
        "As15, P1h15, P2p. Patient-bootstrap percentile intervals (95%) without multiplicity adjustment; no test. "
        "Negative: the neural network arm has the lower error. Rows other than those of As15 reproduce paired6.json. "
        "Aggregates only.")


def equivalence(data, levels, idx, arms):
    """paired6.equivalence with the arm list as an argument."""
    ids = sorted(data["Scratch", levels[0]])
    if idx.shape[1] != len(ids):
        raise ValueError("Draw matrix does not match the patients")
    pm = {(arm, lv): np.array([P6.patient_mean(data[arm, lv][p]) for p in ids]) for arm in ("Scratch", *arms)
          for lv in levels}
    rows = []
    for arm in arms:
        for i, l1 in enumerate(levels):
            for l2 in levels[i:]:
                a, b = pm[arm, l1], pm["Scratch", l2]
                if not np.all(b > 0):
                    raise ValueError("Scratch MSE must be positive")
                d = a - b
                num, den = d[idx].mean(1), b[idx].mean(1)
                rows.append({"arm": arm, "arm_level": int(l1), "scratch_level": int(l2), "patients": len(ids),
                             "arm_macro_mse": float(a.mean()), "scratch_macro_mse": float(b.mean()),
                             "macro_difference": float(d.mean()),
                             "macro_difference_ci95": [float(np.quantile(num, q)) for q in (.025, .975)],
                             "relative_difference": float(d.mean() / b.mean()),
                             "relative_difference_ci95": [float(np.quantile(num / den, q)) for q in (.025, .975)],
                             "share_arm_lower": float(np.mean(d < 0))})
    return rows


def reference_rows(neural, reference, name, idx_by_cohort, order):
    """paired6.reference_rows with the arm order as an argument."""
    rows = []
    for (c, m, arm, lv) in sorted(neural, key=lambda k: (k[0], k[1], k[3], order.index(k[2]))):
        pids, d, nm, rm = PA.pair(neural[c, m, arm, lv], reference[c, lv])
        if idx_by_cohort[c][0] != pids:
            raise ValueError("Patients differ between rows of one cohort")
        rows.append({"cohort": c, "model": m, "comparison": f"{arm} - {name}", "level": int(lv),
                     **PA.row_summary(d, nm, rm, idx_by_cohort[c][1])})
    return rows


def collect(root, arms=ARMS):
    """paired6.collect with the arm list as an argument (same gates, same order of work)."""
    from submission.unified_abc_v1 import common as C
    stats, DS, K = C.module("stats"), C.module("downstream"), C.module("core")
    if tuple(stats.COHORTS) != P6.COHORTS or any(tuple(stats.LEVELS[c]) != P6.LEVELS[c] for c in P6.COHORTS):
        raise ValueError("Cohorts or levels differ from the frozen package")
    raw = P6.LME_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != P6.LME_SHA256:
        raise ValueError("lme_paired.json changed")
    frozen_lme = json.loads(raw)
    context = stats.Context(root)
    res = stats.load_all(context, sensitivity=False)

    def read_archive(name, model, r, f):
        import io
        folder = DS.folder_for(context.root, name, model, r, f, "scratch_0")
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        data = (folder / "predictions.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != audit["archive_sha256"]:
            raise ValueError("A prediction archive changed")
        return np.load(io.BytesIO(data))

    preps = {name: LP.prepare(context.cohort[name], context.space[name], context.manifest[name]["report"]["rosters"]["fits"],
                              context.sheet, read_archive, K.digest, name) for name in P6.COHORTS}
    fitted = LP.fit_all(preps)
    lme_record = {c: fitted[c][1] for c in P6.COHORTS}
    P6.check_lme(lme_record, frozen_lme)
    lme = {(c, lv): rows for c in P6.COHORTS for lv, rows in fitted[c][0].items()}
    ridge, ridge_record = {}, {}
    for c in P6.COHORTS:
        err, ridge_record[c], hm = P6.ridge_errors(preps[c], P6.ridge_rows(context.cohort[c], context.space[c]),
                                                   list(P6.LEVELS[c]))
        P6.check_pooled(c, ridge_record[c], hm)
        for lv, rows in err.items():
            ridge[c, lv] = rows
    neural, settings, deviation = {}, {}, {}
    for c in P6.COHORTS:
        for m in P6.MODELS:
            data = P6.read_setting(c, m, arms=arms)
            settings[c, m] = data
            deviation[f"{c}_{m}"] = max(P6.check_scratch(data["Scratch", lv], res.scratch[c, m, lv]) for lv in P6.LEVELS[c])
            for lv in P6.LEVELS[c]:
                neural[c, m, "Scratch", lv] = res.scratch[c, m, lv]
                for arm in arms:
                    neural[c, m, arm, lv] = data[arm, lv]
    return {"settings": settings, "neural": neural, "lme": lme, "ridge": ridge, "lme_record": lme_record,
            "ridge_record": ridge_record, "frozen_lme": frozen_lme, "scratch_deviation": deviation}


def check_against_paired6(out, old, new_arm=NEW, n_reference=20):
    """Every paired6 row and record is reproduced; the only additional rows belong to new_arm: as many equivalence rows
    per cohort and model as each paired6 arm has, and n_reference rows per reference (2 cohorts x 2 models x 5 sizes)."""
    if not P6.same(out["lme"], old["lme"]) or not P6.same(out["pooled_ridge"], old["pooled_ridge"]):
        raise ValueError("LME or pooled-ridge record differs from paired6.json")
    for c in P6.COHORTS:
        for m in P6.MODELS:
            got = {(r["arm"], r["arm_level"], r["scratch_level"]): r for r in out["equivalence"][c][m]}
            want = {(r["arm"], r["arm_level"], r["scratch_level"]): r for r in old["equivalence"][c][m]}
            extra = set(got) - set(want)
            if set(want) - set(got) or {k[0] for k in extra} != {new_arm} or len(extra) * len(P6.ARMS) != len(want):
                raise ValueError(f"{c} {m}: equivalence rows do not extend paired6 by {new_arm} only")
            for k, r in want.items():
                if not P6.same(got[k], r):
                    raise ValueError(f"{c} {m} {k}: equivalence row differs from paired6.json")
    for key in ("versus_lme", "versus_pooled_ridge"):
        got = {(r["cohort"], r["model"], r["comparison"], r["level"]): r for r in out[key]}
        want = {(r["cohort"], r["model"], r["comparison"], r["level"]): r for r in old[key]}
        extra = set(got) - set(want)
        if set(want) - set(got) or {k[2].split(" - ")[0] for k in extra} != {new_arm} or len(extra) != n_reference:
            raise ValueError(f"{key}: rows do not extend paired6 by the 20 rows of {new_arm}")
        for k, r in want.items():
            if not P6.same(got[k], r):
                raise ValueError(f"{key} {k}: row differs from paired6.json")


def analyse(got, old, arms=ARMS, boot=P6.BOOT):
    """paired6.analyse with the arm list as an argument, followed by the paired6 reproduction gate."""
    order = ("Scratch", *arms)
    eq = {}
    for c in P6.COHORTS:
        n = len(got["settings"][c, P6.MODELS[0]]["Scratch", P6.LEVELS[c][0]])
        idx = np.random.default_rng(P6.SEED_EQ).integers(0, n, (boot, n))
        eq[c] = {m: equivalence(got["settings"][c, m], P6.LEVELS[c], idx, tuple(arms)) for m in P6.MODELS}
    idx = {}
    for c in P6.COHORTS:
        pids = sorted(got["lme"][c, P6.LEVELS[c][0]])
        idx[c] = (pids, PA.draws(len(pids), PA.BOOT, PA.SEED))
    lme_rows = reference_rows(got["neural"], got["lme"], "LME", idx, order)
    P6.check_scratch_rows(lme_rows, got["frozen_lme"])
    ridge_rows = reference_rows(got["neural"], got["ridge"], "pooled ridge", idx, order)
    expect = len(order) * 20
    if len(lme_rows) != expect or len(ridge_rows) != expect:
        raise ValueError(f"Expected {expect} rows per reference")
    out = {"note": NOTE, "arms": list(order),
           "bootstrap": {"draws": boot, "equivalence_seed": P6.SEED_EQ, "reference_seed": PA.SEED},
           "gates": {"history_mean": LP.REFERENCE_HISTORY_MEAN, "lme_paired_sha256": P6.LME_SHA256,
                     "paired6_sha256": PAIRED6_SHA256, "paired6_rows_reproduced": True,
                     "scratch_lme_rows_reproduced": True, "pooled_ridge_reproduced": True,
                     "scratch_archive_vs_frozen_max_relative_deviation": got["scratch_deviation"]},
           "lme": got["lme_record"], "pooled_ridge": got["ridge_record"],
           "equivalence": eq, "versus_lme": lme_rows, "versus_pooled_ridge": ridge_rows}
    out = json.loads(json.dumps(out, allow_nan=False))
    check_against_paired6(out, old)
    return out


def load_paired6(path=PAIRED6):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PAIRED6_SHA256:
        raise ValueError("paired6.json changed")
    return json.loads(raw)


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish
    root, out = Path(root), Path(out)
    for r in (root, P6.FROZEN, P6.A_ROOT, P6.B_ROOT, PAIRED6.parent):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder or in the paired6 folder")
    if out.exists():
        raise FileExistsError(out)
    old = load_paired6()
    data = json.dumps(analyse(collect(root), old), indent=1, allow_nan=False).encode("utf-8")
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
