"""Paired patient-level intervals for two descriptive readouts of the pretrained arms (post hoc, exploratory).

Written on 2026-12-11 after all previews, the main figures and the unpaired linear comparison were seen. Not part of any
primary family; no p or q value. Read-only on every run folder; writes one aggregate JSON file outside the run folders and
never overwrites it. No per-patient value is written.

Arms: Scratch (frozen run), Ah15 (A supplement), P2p and P1h15 (B supplement), each from the 45 tasks of a setting.
Per-patient errors are recomputed from the prediction archives exactly as figure_data_20261210/fig_data.py (v2 pairing
checks: every arm archive must equal the Scratch archive of the same cohort, model, repeat, fold and seed in every
non-prediction array, and the audit identity must agree).

Part 1, label equivalence (per cohort and model): arm at level l1 minus Scratch at level l2 >= l1, same test patients.
  Per patient: seed mean within repeat, then the mean over the 3 repeats (fig_data convention), for each side separately;
  the difference of the two patient means; macro difference = mean over patients. Interval: 2,000 patient resamples
  (seed SEED_EQ, one draw matrix per cohort, patients sorted); relative difference = macro difference / Scratch macro at
  l2, numerator and denominator recomputed on each draw. l2 = l1 rows reproduce the fig_data contrasts (point estimates).

Part 2, versus linear references: arm minus LME and arm minus pooled ridge, for Scratch, Ah15, P2p and P1h15, using
  `posthoc3.pairing` unchanged (seed mean within repeat minus the reference error of the same patient and repeat, then
  repeats equally weighted; 2,000 paired patient resamples with the pairing seed, one draw matrix per cohort).
  LME: `posthoc3.lme_paired.prepare` and `fit_all` unchanged (History Mean gate first).
  Pooled ridge: the code of linear_baselines_20261208/linear.py (copied in ridge.py), per-patient errors kept.

Gates (any failure stops the run before writing):
  - the frozen checks of `stats.load_all` and the roster and row checks of `lme_paired.prepare`;
  - History Mean of both cohorts reproduces the linear-baseline aggregate (inside `fit_all`, and again on the ridge rows);
  - the LME aggregate record of every cohort and level equals the one in lme_paired.json (SHA-256 checked);
  - every Scratch - LME row equals the corresponding row of lme_paired.json, field by field;
  - the pooled ridge per-repeat patient-macro MSE reproduces the linear-baseline aggregate (relative 1e-9);
  - the ridge target values equal the LME target values of every test patient;
  - the archive-recomputed Scratch error of every patient, repeat and seed agrees with the frozen loader (relative 1e-9).
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_posthoc3 import lme_paired as LP, pairing as PA
from submission.unified_abc_v1_posthoc6 import ridge as RG

OUT = Path("benchmarks/unified_abc_v1_posthoc6/paired6.json")
FROZEN = Path("benchmarks/unified_abc_v1_frozen/runs/formal/downstream")
A_ROOT = Path("benchmarks/unified_abc_v1_p1ctx_a/runs/downstream")
B_ROOT = Path("benchmarks/unified_abc_v1_p1ctx_own/runs/downstream")
ARMS = {"Ah15": (A_ROOT, "A.P1.Ah15"), "P2p": (B_ROOT, "B.P2.P2p"), "P1h15": (B_ROOT, "B.P1.P1h15")}
ALL = ("Scratch", *ARMS)
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
BOOT, SEED_EQ = 2000, 2026121101
LME_FILE = Path("benchmarks/unified_abc_v1_posthoc3/lme_paired.json")
LME_SHA256 = "e1e3f2b8822ccf55d1c4dc50460db3e579e2deee4d4644a181824df9eff2fc6e"
# linear_baselines_20261208/aggregate.json (sha 8b64d69f...), pooled ridge, per outer repeat
REFERENCE_POOLED = {
    "HMP2": {8: [5.888486735602664, 5.89231945594124, 5.829341888877196],
             16: [5.70570586472205, 5.713740248446951, 5.650898739371114],
             32: [5.594574259203141, 5.58012342400646, 5.587149872611011],
             48: [5.5467604359339955, 5.5854966974084554, 5.5452883392763574],
             64: [5.52147806313411, 5.557715733823863, 5.523022079950249]},
    "MSK": {8: [6.58975655938237, 6.735773542188064, 6.403944022466644],
            16: [6.177868219808988, 6.177955708538552, 6.130746477222835],
            32: [6.1140064927242905, 6.023298674926382, 6.020423359868692],
            64: [5.977849875904649, 5.949797251082629, 5.913897011104959],
            128: [5.917998958596221, 5.91510865205995, 5.8882555309256555]}}
NOTE = ("Post hoc, exploratory, written after all previews and figures were seen. Part 1: pretrained arm at a lower label "
        "level minus Scratch at an equal or higher level, same test patients. Part 2: arm minus LME and arm minus pooled "
        "ridge, paired by patient and outer repeat. Patient-bootstrap percentile intervals without multiplicity "
        "adjustment; no test, no p or q value. Negative: the neural arm has the lower error. Aggregates only.")


# ------------------------------------------------------------------ archives (fig_data.py v2, unchanged logic)
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def recompute(path):
    a = np.load(path)
    people, owner, truth = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
    if len(set(people)) != len(people) or not np.all(a["observed"]):
        raise ValueError("Unexpected archive content")
    out = {}
    for name in a.files:
        if name.startswith("pred|"):
            _, tag, level = name.split("|")
            pred = a[name].astype(float)
            if not np.all(np.isfinite(pred)):
                raise ValueError(f"Non-finite prediction: {path} {name}")
            row = ((pred - truth) ** 2).mean(1)
            out.setdefault(tag, {})[level] = {p: float(row[owner == i].mean()) for i, p in enumerate(people)}
    return out


def read(folder):
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    if not audit.get("evaluated") or audit["archive_sha256"] != sha(folder / "predictions.npz"):
        raise ValueError(f"Unevaluated task or changed archive: {folder}")
    a = np.load(folder / "predictions.npz")
    fixed = {k: a[k] for k in a.files if not k.startswith("pred|")}
    return recompute(folder / "predictions.npz"), audit, fixed


SAME_AUDIT = ("cohort", "model", "r", "f", "fingerprint", "transform", "targets", "n_test", "n_train", "n_val")


def check_pair(arm, tag, res, audit, fixed, s_audit, s_fixed, expect, levels):
    """The arm task and the Scratch task of the same (repeat, fold, seed) must describe the same evaluation."""
    for k in SAME_AUDIT:
        if audit.get(k) != s_audit.get(k):
            raise ValueError(f"{arm}: audit field {k} differs from Scratch")
    if (audit["cohort"], audit["model"], audit["r"], audit["f"]) != expect or audit.get("arm") != arm or audit.get("tag") != tag:
        raise ValueError(f"{arm}: task identity differs from the expected folder")
    if set(fixed) != set(s_fixed) or any(not np.array_equal(fixed[k], s_fixed[k]) for k in fixed):
        raise ValueError(f"{arm}: archive rows, truth, features or transform differ from Scratch")
    truth, owner = s_fixed["truth_clr"], s_fixed["row_person"]
    if not np.all(np.isfinite(truth)) or set(np.unique(owner).tolist()) != set(range(len(s_fixed["people"]))):
        raise ValueError(f"{arm}: non-finite truth or a test patient without target rows")
    if sorted(res[tag], key=int) != levels:
        raise ValueError(f"{arm}: level set {sorted(res[tag], key=int)} differs from {levels}")


def read_setting(cohort, model, frozen=FROZEN, arms=None):
    """{(arm, level int): {pid: {(r, s): mse}}} of Scratch and the three arms; 45 Scratch and 135 arm tasks."""
    arms = ARMS if arms is None else arms
    levels = [str(v) for v in LEVELS[cohort]]
    data, n = {}, 0

    def put(arm, level, errs, r, s):
        for p, v in errs.items():
            if not np.isfinite(v) or v < 0:
                raise ValueError("Invalid patient error")
            cell = data.setdefault((arm, int(level)), {}).setdefault(p, {})
            if (r, s) in cell:
                raise ValueError("duplicate")
            cell[r, s] = v

    for r in range(3):
        for f in range(5):
            for s in range(3):
                sc, s_audit, s_fixed = read(frozen / f"{cohort}_{model}_r{r}_f{f}_scratch_{s}")
                if (s_audit["cohort"], s_audit["model"], s_audit["r"], s_audit["f"]) != (cohort, model, r, f) \
                        or set(sc) != {"Scratch"} or sorted(sc["Scratch"], key=int) != levels:
                    raise ValueError("Scratch task identity or level set differs from the expected folder")
                for level, errs in sc["Scratch"].items():
                    put("Scratch", level, errs, r, s)
                for arm, (root, tag) in arms.items():
                    res, audit, fixed = read(root / f"{cohort}_{model}_r{r}_f{f}_{arm}_{s}")
                    if set(res) != {tag}:
                        raise ValueError(f"unexpected tags {sorted(res)}")
                    check_pair(arm, tag, res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), levels)
                    n += 1
                    for level, errs in res[tag].items():
                        put(arm, level, errs, r, s)
    if n != 45 * len(arms):
        raise ValueError(f"expected {45 * len(arms)} supplement tasks, read {n}")
    check_complete(data, ("Scratch", *arms), LEVELS[cohort])
    return data


def check_complete(data, arms, levels):
    """Every arm and level covers the same patients, each with all 3 repeats x 3 seeds."""
    need = {(r, s) for r in range(3) for s in range(3)}
    ids = sorted(data["Scratch", levels[0]])
    for arm in arms:
        for lv in levels:
            if sorted(data[arm, lv]) != ids or any(set(data[arm, lv][p]) != need for p in ids):
                raise ValueError(f"{arm} {lv}: patients or (repeat, seed) records incomplete")


def patient_mean(rows):
    """Seed mean within each repeat, then the mean over repeats."""
    return float(np.mean([np.mean([rows[r, s] for s in range(3)]) for r in range(3)]))


# ------------------------------------------------------------------ part 1: label equivalence
def equivalence(data, levels, idx):
    """Rows arm@l1 - Scratch@l2 for l2 >= l1; idx (boot, n) fixed patient draws."""
    ids = sorted(data["Scratch", levels[0]])
    if idx.shape[1] != len(ids):
        raise ValueError("Draw matrix does not match the patients")
    pm = {(arm, lv): np.array([patient_mean(data[arm, lv][p]) for p in ids]) for arm in ALL for lv in levels}
    rows = []
    for arm in ARMS:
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


# ------------------------------------------------------------------ part 2: references
def ridge_errors(prep, rrows, levels):
    """Per-patient pooled-ridge errors {level: {pid: {r: mse}}}, the aggregate record and the History Mean of the ridge rows.
    rrows {pid: (X (t, F, 4), Y (t, F))} built as linear.py; folds and rosters are those checked by `lme_paired.prepare`."""
    err, lams, hm = {lv: {} for lv in levels}, {lv: [] for lv in levels}, []
    for (r, f), (val, train, test) in sorted(prep["folds"].items()):
        for k in test:
            if not np.array_equal(rrows[k][1], prep["rows"][k][3]):
                raise ValueError("Ridge and LME target values differ")
        Xt, Yt, _, ot = RG.stack([rrows[k] for k in test])
        hm.extend(RG.patient_mse(Xt[..., 1], Yt, ot))
        for lv in levels:
            ids = train[:lv]
            if len(ids) != lv:
                raise ValueError("training roster shorter than the level")
            _, lam, m = RG.fit_select("pooled", [rrows[k] for k in ids], [rrows[k] for k in val])
            e = RG.patient_mse(m.predict(Xt), Yt, ot)
            if not np.isfinite(e).all():
                raise ValueError("nonfinite test error")
            lams[lv].append(lam)
            for k, v in zip(test, e):
                if r in err[lv].setdefault(k, {}):
                    raise ValueError("A patient is tested twice in one outer repeat")
                err[lv][k][r] = float(v)
    for lv in levels:
        if len(err[lv]) != prep["patients"] or any(set(v) != {0, 1, 2} for v in err[lv].values()):
            raise ValueError("not every patient tested once per repeat")
    record = {}
    for lv in levels:
        per_repeat = [float(np.mean([err[lv][k][r] for k in sorted(err[lv])])) for r in range(3)]
        counts = {}
        for lam in lams[lv]:
            counts[str(lam)] = counts.get(str(lam), 0) + 1
        record[str(lv)] = {"patient_macro_mse": float(np.mean(per_repeat)), "per_repeat": per_repeat,
                           "penalties": dict(sorted(counts.items()))}
    return err, record, float(np.mean(hm))


def check_pooled(cohort, record, history_mean):
    if not PA.close(history_mean, LP.REFERENCE_HISTORY_MEAN[cohort]):
        raise ValueError(f"{cohort}: History Mean not reproduced on the ridge rows")
    want = REFERENCE_POOLED[cohort]
    if set(record) != {str(lv) for lv in want}:
        raise ValueError(f"{cohort}: ridge levels differ")
    for lv, values in want.items():
        got = record[str(lv)]["per_repeat"]
        if len(got) != 3 or not all(PA.close(g, w) for g, w in zip(got, values)):
            raise ValueError(f"{cohort} {lv}: pooled ridge not reproduced ({got} vs {values})")


def check_lme(record, frozen_lme):
    """record {cohort: lme_paired record}; frozen_lme = the parsed lme_paired.json."""
    for cohort in COHORTS:
        got, want = record[cohort]["lme"], frozen_lme["lme"][cohort]["lme"]
        if set(got) != set(want):
            raise ValueError(f"{cohort}: LME levels differ")
        for lv in want:
            if got[lv]["variance_ratios_lam0_lam1"] != want[lv]["variance_ratios_lam0_lam1"] or \
                    not all(PA.close(g, w) for g, w in zip(got[lv]["per_repeat"], want[lv]["per_repeat"])):
                raise ValueError(f"{cohort} {lv}: LME not reproduced")


def reference_rows(neural, reference, name, idx_by_cohort):
    """neural {(cohort, model, arm, level): {pid: {(r, s): v}}}; reference {(cohort, level): {pid: {r: v}}}."""
    rows = []
    for (c, m, arm, lv) in sorted(neural, key=lambda k: (k[0], k[1], k[3], ALL.index(k[2]))):
        pids, d, nm, rm = PA.pair(neural[c, m, arm, lv], reference[c, lv])
        if idx_by_cohort[c][0] != pids:
            raise ValueError("Patients differ between rows of one cohort")
        rows.append({"cohort": c, "model": m, "comparison": f"{arm} - {name}", "level": int(lv),
                     **PA.row_summary(d, nm, rm, idx_by_cohort[c][1])})
    return rows


def same(a, b, rtol=PA.RTOL):
    """Equal structure; floats within relative rtol (the LME refit may run on other hardware), everything else exact."""
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(same(a[k], b[k], rtol) for k in a)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y, rtol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and PA.close(float(a), float(b), rtol)
    return a == b


def check_scratch_rows(rows, frozen_lme):
    """Every Scratch - LME row must equal the published lme_paired.json row, field by field."""
    want = {(r["cohort"], r["model"], r["level"]): r for r in frozen_lme["rows"] if r["comparison"] == "Scratch - LME"}
    got = {(r["cohort"], r["model"], r["level"]): r for r in rows if r["comparison"] == "Scratch - LME"}
    if set(got) != set(want) or len(got) != 20:
        raise ValueError("Scratch - LME rows do not cover the published rows")
    for k, r in got.items():
        if not same(json.loads(json.dumps(r)), want[k]):
            raise ValueError(f"Scratch - LME row {k} differs from lme_paired.json")


def check_scratch(fig, frozen, rtol=PA.RTOL):
    """Archive-recomputed Scratch errors against the frozen loader; returns the largest relative deviation."""
    if set(fig) != set(frozen):
        raise ValueError("Scratch patients differ between the frozen loader and the archives")
    worst = 0.0
    for p, cells in fig.items():
        if set(cells) != set(frozen[p]):
            raise ValueError("Scratch records differ between the frozen loader and the archives")
        for k, v in cells.items():
            w = frozen[p][k]
            if not PA.close(v, w, rtol):
                raise ValueError(f"Scratch error of {p} {k} differs: {v!r} vs {w!r}")
            worst = max(worst, abs(v - w) / abs(w) if w else 0.0)
    return worst


# ------------------------------------------------------------------ entry
def ridge_rows(cohort, space):
    """{pid: (X, Y)} exactly as linear.py main."""
    rows = {}
    for k in cohort.eligible():
        (days, x), = cohort.down[k].segments.values()
        c = space.to_clr(space.transform(x).astype(np.float32)).astype(np.float64)
        hi, ti = cohort.history_index(days), cohort.target_index(days)
        if len(hi) < 2 or not len(ti):
            raise ValueError("ineligible patient")
        rows[k] = (RG.design(days[hi], c[hi], days[ti]), c[ti])
    return rows


def collect(root):
    from submission.unified_abc_v1 import common as C
    stats, DS, K = C.module("stats"), C.module("downstream"), C.module("core")
    if tuple(stats.COHORTS) != COHORTS or any(tuple(stats.LEVELS[c]) != LEVELS[c] for c in COHORTS):
        raise ValueError("Cohorts or levels differ from the frozen package")
    raw = LME_FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != LME_SHA256:
        raise ValueError("lme_paired.json changed")
    frozen_lme = json.loads(raw)
    context = stats.Context(root)
    res = stats.load_all(context, sensitivity=False)                  # frozen checks; needs the complete frozen run

    def read_archive(name, model, r, f):
        folder = DS.folder_for(context.root, name, model, r, f, "scratch_0")
        audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
        data = (folder / "predictions.npz").read_bytes()
        if hashlib.sha256(data).hexdigest() != audit["archive_sha256"]:
            raise ValueError("A prediction archive changed")
        return np.load(io.BytesIO(data))

    preps = {name: LP.prepare(context.cohort[name], context.space[name], context.manifest[name]["report"]["rosters"]["fits"],
                              context.sheet, read_archive, K.digest, name) for name in COHORTS}
    fitted = LP.fit_all(preps)                                         # History Mean gate, then LME fits
    lme_record = {c: fitted[c][1] for c in COHORTS}
    check_lme(lme_record, frozen_lme)
    lme = {(c, lv): rows for c in COHORTS for lv, rows in fitted[c][0].items()}
    ridge, ridge_record = {}, {}
    for c in COHORTS:
        err, ridge_record[c], hm = ridge_errors(preps[c], ridge_rows(context.cohort[c], context.space[c]), list(LEVELS[c]))
        check_pooled(c, ridge_record[c], hm)
        for lv, rows in err.items():
            ridge[c, lv] = rows
    neural, settings, deviation = {}, {}, {}
    for c in COHORTS:
        for m in MODELS:
            data = read_setting(c, m)
            settings[c, m] = data
            deviation[f"{c}_{m}"] = max(check_scratch(data["Scratch", lv], res.scratch[c, m, lv]) for lv in LEVELS[c])
            for lv in LEVELS[c]:
                neural[c, m, "Scratch", lv] = res.scratch[c, m, lv]
                for arm in ARMS:
                    neural[c, m, arm, lv] = data[arm, lv]
    return {"settings": settings, "neural": neural, "lme": lme, "ridge": ridge, "lme_record": lme_record,
            "ridge_record": ridge_record, "frozen_lme": frozen_lme, "scratch_deviation": deviation}


def analyse(got, boot=BOOT):
    eq = {}
    for c in COHORTS:
        n = len(got["settings"][c, MODELS[0]]["Scratch", LEVELS[c][0]])
        idx = np.random.default_rng(SEED_EQ).integers(0, n, (boot, n))
        eq[c] = {m: equivalence(got["settings"][c, m], LEVELS[c], idx) for m in MODELS}
    idx = {}
    for c in COHORTS:
        pids = sorted(got["lme"][c, LEVELS[c][0]])
        idx[c] = (pids, PA.draws(len(pids), PA.BOOT, PA.SEED))
    lme_rows = reference_rows(got["neural"], got["lme"], "LME", idx)
    check_scratch_rows(lme_rows, got["frozen_lme"])
    ridge_rows_ = reference_rows(got["neural"], got["ridge"], "pooled ridge", idx)
    if len(lme_rows) != 80 or len(ridge_rows_) != 80:
        raise ValueError("Expected 80 rows per reference")
    out = {"note": NOTE,
           "bootstrap": {"draws": boot, "equivalence_seed": SEED_EQ, "reference_seed": PA.SEED},
           "gates": {"history_mean": LP.REFERENCE_HISTORY_MEAN, "lme_paired_sha256": LME_SHA256,
                     "scratch_lme_rows_reproduced": True, "pooled_ridge_reproduced": True,
                     "scratch_archive_vs_frozen_max_relative_deviation": got["scratch_deviation"]},
           "lme": got["lme_record"], "pooled_ridge": got["ridge_record"],
           "equivalence": eq, "versus_lme": lme_rows, "versus_pooled_ridge": ridge_rows_}
    return json.loads(json.dumps(out, allow_nan=False))


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish
    root, out = Path(root), Path(out)
    for r in (root, FROZEN, A_ROOT, B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    data = json.dumps(analyse(collect(root)), indent=1, allow_nan=False).encode("utf-8")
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
