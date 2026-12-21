"""Strata with reference forecasts, As15 added (v3 of strata7; strata7.json and strata7_v2.json are kept unchanged).

Same analysis as strata7_v2 with the single-visit arm As15 read as well, so that every main-line arm (Ah15, As15, P2p,
P1h15) and Scratch is compared with History Mean, Last Observation, the linear mixed-effects model and the pooled ridge
regression within the same strata. Descriptive and exploratory; read-only; one aggregate JSON written exclusively; no
per-patient value.

The bootstrap seed and the per-stratum patient draws are those of strata7_v2, so every v2 number is reproduced and the
As15 rows use the same draws as the other forecasts.
Gates: every posthoc6 and strata7_v2 gate; the output without As15 equals strata7_v2.json; As15 - Scratch per stratum
equals the published strata7.json contrast (both files SHA-256 checked).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc6 import paired6 as P6
from submission.unified_abc_v1_posthoc7 import strata7 as S7, strata7_v2 as V2

OUT = Path("benchmarks/unified_abc_v1_posthoc7/strata7_v3.json")
V2_FILE = Path("benchmarks/unified_abc_v1_posthoc7/strata7_v2.json")
V2_SHA256 = "cb5284b631530ce7a9ba00243a9613b994a881a85a0cd17265149c36bc0802e3"
ARMS = ("Scratch", "Ah15", "As15", "P2p", "P1h15")
NEW = "As15"
REFS = V2.REFS
SEED = V2.SEED
NOTE = V2.NOTE


def errors_by_patient(ids, data, lme, ridge, simple, lv):
    """{forecast: array over ids} of patient errors at one level (strata7_v2 with ARMS)."""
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


def stratum_summary(err, sel, draws):
    absolute = {k: {"mean": float(v[sel].mean()), "ci95": V2.interval(v[sel][draws].mean(1))} for k, v in err.items()}
    diffs = {}
    for a in ARMS:
        for r in REFS:
            d, den = err[a][sel] - err[r][sel], err[r][sel]
            num, dd = d[draws].mean(1), den[draws].mean(1)
            diffs[f"{a} - {r}"] = {"mean_difference": float(d.mean()), "ci95": V2.interval(num),
                                   "relative_pct": float(d.mean() / den.mean() * 100),
                                   "relative_pct_ci95": V2.interval(num / dd * 100),
                                   "share_arm_lower": float(np.mean(d < 0))}
    return {"patients": int(len(sel)), "absolute": absolute, "differences": diffs}


def summarise(ids, strata, err_by_level, cohort_name, boot=P6.BOOT):
    """Draws exactly as strata7_v2.summarise."""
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


def strip(models):
    """Copy of {model: summaries} without any As15 entry (the strata7_v2 layout)."""
    def cell(c):
        return {**c, "absolute": {k: v for k, v in c["absolute"].items() if k != NEW},
                "differences": {k: v for k, v in c["differences"].items() if not k.startswith(NEW + " - ")}}
    out = {}
    for m, levels in models.items():
        out[m] = {lv: {f: ([cell(g) for g in row] if isinstance(row, list) else cell(row)) for f, row in rows.items()}
                  for lv, rows in levels.items()}
    return json.loads(json.dumps(out))


def check_v2(cohort_name, models, published_v2):
    if not P6.same(strip(models), published_v2["cohorts"][cohort_name]["models"]):
        raise ValueError(f"{cohort_name}: the arms of strata7_v2 are not reproduced")


def check_as15(cohort_name, err_by_level, strata, published_v1, tol=1e-9):
    """As15 - Scratch per stratum must equal the strata7.json contrast."""
    for m, by_level in err_by_level.items():
        for lv, err in by_level.items():
            want = published_v1["cohorts"][cohort_name]["models"][m][str(lv)]["As15 - Scratch"]
            d = err[NEW] - err["Scratch"]
            pairs = [(float(d.mean()), want["all"]["mean_difference"])]
            for f, (lab, _, _) in strata.items():
                for g in range(lab.max() + 1):
                    sel = lab == g
                    pairs.append((float(d[sel].mean()), want[f]["strata"][g]["mean_difference"]))
            if any(abs(a - b) > tol * max(1.0, abs(b)) for a, b in pairs):
                raise ValueError(f"{cohort_name} {m} {lv}: As15 - Scratch differs from strata7.json")


def read_checked(path, sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError(f"{path} changed")
    return json.loads(raw)


def collect(root):
    from submission.unified_abc_v1 import common as C
    published_v1 = read_checked(V2.S7_FILE, V2.S7_SHA256)
    published_v2 = read_checked(V2_FILE, V2_SHA256)
    got = P6.collect(root)                                         # posthoc6 gates, LME and ridge fits, archives
    context = C.module("stats").Context(root)
    out = {}
    for c in P6.COHORTS:
        chars = S7.characteristics(context.cohort[c], context.space[c])
        S7.check_characteristics(c, chars)
        ids = sorted(chars)
        strata = S7.stratifications(ids, chars, c)
        V2.check_strata(c, strata, published_v1)
        simple = V2.simple_errors(context.cohort[c], context.space[c])
        V2.check_simple(c, simple)
        lme = {lv: got["lme"][c, lv] for lv in S7.LEVELS7}
        ridge = {lv: got["ridge"][c, lv] for lv in S7.LEVELS7}
        out[c] = {"patients": len(ids), "models": {}}
        errs = {}
        for m in P6.MODELS:
            data = P6.read_setting(c, m, arms=S7.ARMS7)            # Scratch, Ah15, P2p, P1h15 and As15, all checks
            if sorted(data["Scratch", S7.LEVELS7[0]]) != ids:
                raise ValueError(f"{c} {m}: test patients differ from the eligible patients")
            errs[m] = {lv: errors_by_patient(ids, data, lme, ridge, simple, lv) for lv in S7.LEVELS7}
            out[c]["models"][m] = summarise(ids, strata, errs[m], c)
        check_v2(c, out[c]["models"], published_v2)
        check_as15(c, errs, strata, published_v1)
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
              "strata_source": {"file": str(V2.S7_FILE), "sha256": V2.S7_SHA256},
              "reproduces": {"file": str(V2_FILE), "sha256": V2_SHA256},
              "bootstrap": {"draws": P6.BOOT, "seed": SEED}, "cohorts": collect(root)}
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
