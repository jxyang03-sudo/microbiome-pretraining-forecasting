"""Post hoc diagnostics of the downstream error (post hoc analysis plan,
revision 2). Read-only; aggregates only. Proposed after the internal view of 2026-12-07 and an exploratory MAE summary.

Runs once, after all 900 downstream tasks are complete. Every task read passes the frozen `stats.load`; the results pass the
frozen `Results.check`. Detection status is rebuilt from the frozen inputs by the reviewed amendment-10 code.

Per patient and fit, MSE and MAE are split additively, each over all target cells of the patient, into
  - four detection classes (last history visit -> target),
  - three horizon segments (target day minus last history day; tertile cut points over the unique target visits),
  - four feature groups (tertiles of the detection rate in history visits, without `other`; `other` alone),
so that the parts of every split add up to the patient MSE or MAE. Patients are further stratified by their number of
distinct history sampling days (tertiles, ties kept together, small strata merged by a fixed rule). Pairing and averaging
follow the main metric: differences per patient, outer repeat and training seed, then seeds, repeats, patients.

Levels 8 and 64 only; contrasts A and C (each arm minus Scratch, arm minus arm) and B (P2 - P1). Descriptive patient-level
bootstrap intervals without multiplicity adjustment; no test, no p or q value. Cut points use input days and history
compositions only (horizons also use the target days), never target abundances or errors.
"""
import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_detection import decompose as D
from submission.unified_abc_v1_mae import mae as MAE

OUT = Path("benchmarks/unified_abc_v1_posthoc/posthoc.json")
BOOT = 2000
SEED_STRATA, SEED_SPEARMAN, SEED_PARTS = 2026120702, 2026120703, 2026120704
MIN_STRATUM = 15
GROUPS = {"detection": 4, "horizon": 3, "feature": 4}
METRICS = ("mse", "mae")
NOTE = ("POST HOC EXPLORATORY, INTERNAL. Specified after the internal view of 2026-12-07 and an exploratory MAE summary "
        "(post hoc analysis plan, revision 2). Descriptive patient-level bootstrap intervals without multiplicity "
        "adjustment; no test, no p or q value. Negative: the first arm has the lower error.")


def _slices():
    out, at = {}, len(METRICS)
    for metric in METRICS:
        for g, n in GROUPS.items():
            out[metric, g] = slice(at, at + n)
            at += n
    return out, at


SLICES, WIDTH = _slices()
TOTAL = {m: i for i, m in enumerate(METRICS)}


# ------------------------------------------------------------------ fixed rules
def cuts(x):
    """Tertile cut points (inverted CDF, so every cut point is an observed value), duplicates removed."""
    x = np.asarray(x, float)
    if not len(x) or not np.all(np.isfinite(x)):
        raise ValueError("Cut points need finite values")
    return np.unique(np.quantile(x, [1 / 3, 2 / 3], method="inverted_cdf"))


def assign(x, c):
    """Layer of each value: x <= c1 -> 0, c1 < x <= c2 -> 1, x > c2 -> 2 (equal values never split)."""
    return np.searchsorted(np.asarray(c, float), np.asarray(x, float), side="left")


def merge(x, layer, layers, minimum=MIN_STRATUM):
    """[[original layers]] after the merging rule: drop empty layers; while a stratum has fewer than `minimum` members, the
    smallest (first on ties) joins its neighbour, the one whose median is closer (the lower one on equal distance)."""
    x, layer = np.asarray(x, float), np.asarray(layer)
    groups = [[k] for k in range(layers) if np.any(layer == k)]

    def members(g):
        return x[np.isin(layer, g)]
    while len(groups) > 1:
        sizes = [len(members(g)) for g in groups]
        if min(sizes) >= minimum:
            break
        i = sizes.index(min(sizes))
        if i == 0:
            j = 1
        elif i == len(groups) - 1:
            j = i - 1
        else:
            m = np.median(members(groups[i]))
            left, right = abs(m - np.median(members(groups[i - 1]))), abs(np.median(members(groups[i + 1])) - m)
            j = i - 1 if left <= right else i + 1
        a, b = sorted((i, j))
        groups[a:b + 1] = [groups[a] + groups[b]]
    return groups


def ranks(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    out, sv, i = np.empty(len(v)), v[order], 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and sv[j + 1] == sv[i]:
            j += 1
        out[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return out


def spearman(x, y):
    """Spearman correlation with average ranks; None when either side is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


# ------------------------------------------------------------------ inputs only
def schedule(cohort):
    """{patient: {history_days, last, targets [(visit, day)]}} of the patients tested in the outer folds, from the inputs."""
    tested = None
    for r in range(3):
        now = set()
        for f in range(5):
            now |= set(cohort.roster(r, f)[2])
        if tested is not None and now != tested:
            raise ValueError("The outer repeats test different patients")
        tested = now
    out = {}
    for p in sorted(tested):
        (days, _), = cohort.down[p].segments.values()
        days = np.asarray(days).astype(int)
        h, t = cohort.history_index(days), cohort.target_index(days)
        if not len(h) or not len(t):
            raise ValueError("A tested patient without history or target visits")
        out[p] = {"history": days[h].tolist(), "history_days": sorted(set(days[h].tolist())), "last": int(days[h].max()),
                  "targets": [(int(v), int(days[v])) for v in t]}
    return out


def prevalence(cohort, space, people):
    """Detection rate of every feature over the history visits of the given patients (closed composition > 0)."""
    rows = []
    for p in people:
        (days, x), = cohort.down[p].segments.values()
        h = cohort.history_index(np.asarray(days).astype(int))
        rows.append(space.compose(np.asarray(x, float)[h]) > 0)
    return np.concatenate(rows).mean(0)


def feature_groups(names, rate):
    """(group of every feature: 0..2 by detection-rate tertile, 3 for `other`; cut points)."""
    names = list(names)
    if names.count("other") != 1 or names[-1] != "other":
        raise ValueError("The feature `other` must be the single last feature")
    c = cuts(rate[:-1])
    return np.append(assign(rate[:-1], c), 3), c


def strata(sched):
    """(stratum of every patient, description) by number of distinct history sampling days."""
    people = sorted(sched)
    x = np.array([len(sched[p]["history_days"]) for p in people], float)
    c = cuts(x)
    layer = assign(x, c)
    groups = merge(x, layer, len(c) + 1)
    of = {k: i for i, g in enumerate(groups) for k in g}
    stratum = {p: of[int(layer[n])] for n, p in enumerate(people)}
    desc = {"cut_points": c.tolist(), "layer_sizes": [int(np.sum(layer == k)) for k in range(len(c) + 1)],
            "strata": [{"layers": g, "patients": int(np.sum(np.isin(layer, g))), "min": float(x[np.isin(layer, g)].min()),
                        "max": float(x[np.isin(layer, g)].max())} for g in groups]}
    return stratum, desc


def horizon_cuts(sched):
    """Cut points over the unique target visits (each patient and visit once) and their number."""
    h = [d - sched[p]["last"] for p in sorted(sched) for _, d in sched[p]["targets"]]
    return cuts(h), len(h)


# ------------------------------------------------------------------ one patient
def parts(pred, truth, det, seg, grp):
    """Vector [MSE, MAE, then per metric the parts of each split]; every split adds up to its metric. det: class of every
    target cell; seg: segment of every target row; grp: group of every feature."""
    diff = np.asarray(pred, float) - np.asarray(truth, float)
    out = np.empty(WIDTH)
    for metric, e in zip(METRICS, (diff ** 2, np.abs(diff))):
        out[TOTAL[metric]] = e.mean()
        n = e.size
        out[SLICES[metric, "detection"]] = [e[det == k].sum() / n for k in range(4)]
        out[SLICES[metric, "horizon"]] = [e[seg == k].sum() / n for k in range(3)]
        out[SLICES[metric, "feature"]] = [e[:, grp == k].sum() / n for k in range(4)]
    return out


def shares(det, seg, grp):
    return {"detection": [float(np.mean(det == k)) for k in range(4)], "horizon": [float(np.mean(seg == k)) for k in range(3)],
            "feature": [float(np.mean(grp == k)) for k in range(4)]}


def adds_up(v, ref):
    """Total and every split of each metric equal the reference of that metric ({metric: value}), on its own scale."""
    return all(D.close(float(v[TOTAL[m]]), ref[m], ref[m]) and
               all(D.close(float(v[SLICES[m, g]].sum()), ref[m], ref[m]) for g in GROUPS) for m in METRICS)


def ratio(num, den):
    return None if den == 0 else float(num / den)


def relative_parts(comp, scratch, idx):
    """(relative components, their intervals) of patient components comp [n, k] against the patient Scratch totals [n]:
    ratios of macro means, numerator and denominator resampled with the same patients; None where a denominator is zero."""
    comp, scratch = np.asarray(comp, float), np.asarray(scratch, float)
    den = scratch[idx].mean(1)
    point = [ratio(v, scratch.mean()) for v in comp.mean(0)]
    if scratch.mean() == 0 or np.any(den == 0):
        return point, [None] * comp.shape[1]
    draws = comp[idx].mean(1) / den[:, None]
    return point, [np.quantile(draws[:, k], [.025, .975]).tolist() for k in range(comp.shape[1])]


def architecture(data, cohort, a, b, level):
    """{patient: M2 difference minus TPG difference} of the patient MSE, paired by patient, outer repeat and seed."""
    stats, M = C.module("stats"), C.module("models")
    parts_ = {}
    for model in M.MODELS:
        x, y = data[cohort, model, a, level], data[cohort, model, b, level]
        if set(x) != set(y) or any(set(x[p]) != set(y[p]) for p in x):
            raise ValueError("Unpaired records")
        parts_[model] = {p: {k: x[p][k][TOTAL["mse"]] - y[p][k][TOTAL["mse"]] for k in x[p]} for p in x}
    m2, tpg = (parts_[m] for m in M.MODELS)
    if set(m2) != set(tpg) or any(set(m2[p]) != set(tpg[p]) for p in m2):
        raise ValueError("Models were evaluated on different patients, folds or repeats")
    return stats.patient_mean({p: {k: v - tpg[p][k] for k, v in r.items()} for p, r in m2.items()})


# ------------------------------------------------------------------ the run
def kinds(cohort, s):
    """Every downstream task of a cohort and seed; the newborn sensitivity is verified but not analysed."""
    return [f"scratch_{s}"] + [f"main_{c}_{s}" for c in C.module("core").COMPARISONS] + \
        ([f"nonewborn_{c}_{s}" for c in "AB"] if cohort == "HMP2" else [])


def collect(root):
    """(frozen Results of MSE, Results of MAE as in mae.py, data[c, m, tag, level][patient][(r, seed)] = vector, cell
    shares[c][patient], info[c], layers[c] = ({patient: stratum}, {patient: distinct history days})). Every one of the 900
    downstream tasks passes the frozen `stats.load` before anything is summarised."""
    stats, DS, M = (C.module(x) for x in ("stats", "downstream", "models"))
    context = stats.Context(root)
    context.check_complete()
    res, res_mae, data, verified = stats.Results(), stats.Results(), defaultdict(lambda: defaultdict(dict)), 0
    cells, info, layers = defaultdict(dict), {}, {}
    for cohort in stats.COHORTS:
        co, space = context.cohort[cohort], context.space[cohort]
        sched = schedule(co)
        stratum, desc = strata(sched)
        layers[cohort] = stratum, {p: len(sched[p]["history_days"]) for p in sched}
        tcut, visits = horizon_cuts(sched)
        grp, fcut = feature_groups(space.names, prevalence(co, space, sorted(sched)))
        info[cohort] = {"patients": len(sched), "history_strata": desc, "horizon": {"cut_points": tcut.tolist(), "unique_target_visits": visits},
                        "feature": {"cut_points": fcut.tolist(), "features": [int(np.sum(grp == k)) for k in range(4)]}}
        sheets = {}
        for model in M.MODELS:
            for r in range(3):
                for f in range(5):
                    if (r, f) not in sheets:
                        got, want = D.detection(co, space, r, f), context.sheet(cohort, r, f)
                        if got[0] != want[0] or not np.array_equal(got[1], want[1]) or not np.array_equal(got[2], want[2]):
                            raise ValueError("The rebuilt cells are not those of the frozen sheet")
                        sheets[r, f] = got
                    digest, _, _, seen, before = sheets[r, f]
                    for s in range(3):
                        for kind in kinds(cohort, s):
                            audit, mse, truth = stats.load(context, cohort, model, r, f, kind)
                            res.add(audit, mse, truth, s)
                            verified += 1
                            if kind.startswith("nonewborn_"):
                                continue
                            raw = (DS.folder_for(context.root, cohort, model, r, f, kind) / "predictions.npz").read_bytes()
                            if D.sha(raw) != audit["archive_sha256"]:
                                raise ValueError("A prediction archive changed while it was read")
                            mae, again = MAE.errors(io.BytesIO(raw))
                            if again != mse:
                                raise ValueError("The squared errors differ from the frozen recompute")
                            res_mae.add(audit, mae, truth, s)
                            a = np.load(io.BytesIO(raw))
                            if [str(x) for x in a["features"]] != list(space.names) or DS.target_record(io.BytesIO(raw))[0] != digest:
                                raise ValueError("The archive features or targets are not the frozen ones")
                            code = D.classes(a, seen, before)
                            people, owner, true = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
                            rows, seg = [], []
                            for i, p in enumerate(people):
                                at = np.flatnonzero(owner == i)
                                plan = sched[p]
                                if a["row_day"][at].astype(int).tolist() != [d for _, d in plan["targets"]] or \
                                        a["row_visit"][at].astype(int).tolist() != [v for v, _ in plan["targets"]] or \
                                        a["history_day"][a["history_person"] == i].astype(int).tolist() != plan["history"]:
                                    raise ValueError("The archived schedule of a patient is not that of the inputs")
                                rows.append(at)
                                seg.append(assign(a["row_day"][at].astype(int) - plan["last"], tcut))
                                one = shares(code[at], seg[-1], grp)
                                if cells[cohort].setdefault(p, one) != one:
                                    raise ValueError("The cells of a patient differ between tasks")
                            for name in a.files:
                                if not name.startswith("pred|"):
                                    continue
                                _, tag, level = name.split("|")
                                if (tag != "Scratch" and tag.count(".") != 1) or int(level) not in DS.SENSITIVITY_LEVELS:
                                    continue
                                pred = a[name].astype(float)
                                for i, p in enumerate(people):
                                    v = parts(pred[rows[i]], true[rows[i]], code[rows[i]], seg[i], grp)
                                    if not adds_up(v, {"mse": mse[tag][level][p], "mae": mae[tag][level][p]}):
                                        raise ValueError("The parts do not add up to the patient error")
                                    store = data[cohort, model, tag, int(level)][p]
                                    if (r, s) in store:
                                        raise ValueError("Duplicate record")
                                    store[r, s] = v
    res.check()
    res_mae.check()
    if verified != len(C.module("run").downstream_jobs()):
        raise ValueError("Not every downstream task passed the frozen verification")
    return res, res_mae, data, cells, info, layers


def contrasts():
    K = C.module("core")
    out = []
    for c, (one, two) in K.COMPARISONS.items():
        out += [(c, one, two)] if c == "B" else [(c, one, "Scratch"), (c, two, "Scratch"), (c, one, two)]
    return out


def paired_vectors(data, cohort, model, a, b, level):
    x, y = data[cohort, model, a, level], data[cohort, model, b, level]
    if set(x) != set(y) or any(set(x[p]) != set(y[p]) for p in x):
        raise ValueError("Unpaired records")
    return D.patient_mean({p: {k: x[p][k] - y[p][k] for k in x[p]} for p in x})


def interval(x, s, rng):
    """(mean, ci, relative, relative ci) of patient values x with Scratch values s, both resampled with the same patients."""
    idx = rng.integers(0, len(x), size=(BOOT, len(x)))
    point, (ci,) = relative_parts(x[:, None], s, idx)
    return {"mean": float(x.mean()), "ci95": [float(np.quantile(x[idx].mean(1), q)) for q in (.025, .975)],
            "relative": point[0], "relative_ci95": ci}


def correlation(x, y, rng):
    value, idx = spearman(x, y), rng.integers(0, len(x), size=(BOOT, len(x)))
    draws = [spearman(x[i], y[i]) for i in idx]
    ok = [d for d in draws if d is not None]
    return {"spearman": value, "ci95": [float(np.quantile(ok, q)) for q in (.025, .975)] if ok else None,
            "undefined_draws": len(draws) - len(ok)}


def stratified(values, scratch, ids, layer, count, seed):
    """Per stratum: mean paired difference (MSE) with interval; Spearman of history days and the difference."""
    out = []
    for k in sorted(set(layer[p] for p in ids)):
        sub = [p for p in ids if layer[p] == k]
        x = np.array([values[p] for p in sub])
        s = np.array([scratch[p] for p in sub]) if scratch is not None else np.ones(len(sub))
        e = interval(x, s, np.random.default_rng([SEED_STRATA, *seed, k]))
        if scratch is None:
            e.pop("relative"), e.pop("relative_ci95")
        out.append({"stratum": k, "patients": len(sub), **e, "share_first_better": float(np.mean(x < 0))})
    x = np.array([count[p] for p in ids], float)
    y = np.array([values[p] for p in ids])
    return {"by_stratum": out, "spearman": correlation(x, y, np.random.default_rng([SEED_SPEARMAN, *seed]))}


def summarise(res, res_mae, data, cells, info, layers):
    stats, M, DS = (C.module(x) for x in ("stats", "models", "downstream"))
    out = {"note": NOTE, "groups": {"detection": list(D.CLASSES), "horizon": ["near", "middle", "far"],
                                    "feature": ["low detection", "middle detection", "high detection", "other"]},
           "levels": list(DS.SENSITIVITY_LEVELS),
           "conventions": {
               "units": "mse: squared CLR error per target cell; mae: absolute CLR error per target cell",
               "components": "parts of the patient-macro error; parts of a split add up to the total. Point estimates add up, "
                             "interval end points do not",
               "relative": "ratio to the Scratch patient-macro error of the same metric, cohort, model and level (x 100 for "
                           "percent); null where that denominator is zero",
               "within_group": "macro contribution divided by the macro cell share of the group; null for an empty group",
               "intervals": f"{BOOT} patient-level bootstrap draws, numerator and denominator resampled together; percentile 95%; "
                            "no multiplicity adjustment",
               "seeds": {"components": SEED_PARTS, "strata": SEED_STRATA, "spearman": SEED_SPEARMAN},
               "spearman": "average ranks; undefined for a constant side; interval from the defined draws only"},
           "cohorts": {}}
    for ci, cohort in enumerate(stats.COHORTS):
        ids = sorted(cells[cohort])
        layer, count = layers[cohort]
        entry = {**info[cohort], "cell_share": {g: np.mean([cells[cohort][p][g] for p in ids], axis=0).tolist() for g in GROUPS},
                 "models": {}, "architecture": {}}
        for mi, model in enumerate(M.MODELS):
            for level in DS.SENSITIVITY_LEVELS:
                scratch = data[cohort, model, "Scratch", level]
                if set(scratch) != set(ids):
                    raise ValueError("Scratch covers other patients")
                sm = D.patient_mean(scratch)
                S = np.array([sm[p] for p in ids])
                cell = {"scratch": {m: {"total": float(S[:, TOTAL[m]].mean()),
                                        **{g: {"contribution": S[:, SLICES[m, g]].mean(0).tolist(),
                                               "within_group": D.within(S[:, SLICES[m, g]].mean(0), entry["cell_share"][g])}
                                           for g in GROUPS}} for m in METRICS},
                        "contrasts": []}
                for ki, (c, a, b) in enumerate(contrasts()):
                    ta, tb = stats.tag(c, a), stats.tag(c, b)
                    pm = paired_vectors(data, cohort, model, ta, tb, level)
                    if sorted(pm) != ids:
                        raise ValueError("A contrast covers other patients")
                    X = np.array([pm[p] for p in ids])
                    main = {m: float(np.mean(list(stats.patient_mean(stats.paired(r, cohort, model, ta, tb, level)).values())))
                            for m, r in (("mse", res), ("mae", res_mae))}
                    for m in METRICS:
                        scale = float(S[:, TOTAL[m]].mean())
                        if not D.close(float(X[:, TOTAL[m]].mean()), main[m], scale) or \
                                not all(D.close(float(X[:, SLICES[m, g]].mean(0).sum()), main[m], scale) for g in GROUPS):
                            raise ValueError("The difference or its parts differ from the main analysis")
                    rng = np.random.default_rng([SEED_PARTS, ci, mi, level, ki])
                    idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
                    row = {"comparison": c, "first": a, "second": b}
                    for m in METRICS:
                        st = S[:, TOTAL[m]]
                        point, (band,) = relative_parts(X[:, [TOTAL[m]]], st, idx)
                        row[m] = {"difference": float(X[:, TOTAL[m]].mean()), "relative": point[0], "relative_ci95": band}
                        for g in GROUPS:
                            comp = X[:, SLICES[m, g]]
                            point, bands = relative_parts(comp, st, idx)
                            row[m][g] = {"components": comp.mean(0).tolist(), "relative_components": point,
                                         "relative_components_ci95": bands,
                                         "within_group_difference": D.within(comp.mean(0), entry["cell_share"][g])}
                    row["history_strata"] = stratified({p: pm[p][TOTAL["mse"]] for p in ids}, {p: sm[p][TOTAL["mse"]] for p in ids},
                                                       ids, layer, count, (ci, mi, level, ki))
                    cell["contrasts"].append(row)
                entry["models"].setdefault(model, {})[str(level)] = cell
        for level in DS.SENSITIVITY_LEVELS:
            rows = []
            for ki, (c, a, b) in enumerate(contrasts()):
                did = architecture(data, cohort, stats.tag(c, a), stats.tag(c, b), level)
                if sorted(did) != ids:
                    raise ValueError("The architecture difference covers other patients")
                rows.append({"comparison": c, "first": a, "second": b, "difference": float(np.mean([did[p] for p in ids])),
                             "history_strata": stratified(did, None, ids, layer, count, (ci, 9, level, ki))})
            entry["architecture"][str(level)] = rows
        out["cohorts"][cohort] = entry
    return json.loads(json.dumps(out, allow_nan=False))


def run(root, out):
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():
        raise FileExistsError(out)
    data = json.dumps(summarise(*collect(root)), indent=1, ensure_ascii=False).encode("utf-8")
    D.publish(out, data)
    print(out, D.sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
