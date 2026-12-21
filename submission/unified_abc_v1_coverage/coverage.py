"""C coverage diagnosis (coverage analysis plan, revision 2).
Read-only; aggregates only. Proposed after the internal view of 2026-12-07, before any coverage number was computed.

Comparison C pretrains on 716 visits either as 179 people x 4 visits (linked) or as 716 people x 1 visit (single). The two
arms therefore hold different people and visits. Two questions are kept apart:

  part "inputs" (frozen inputs and the frozen transformation only, no error is read)
    1. diversity inside each arm: people, sources, newborn share, spans, overlap; pairwise distances over all pairs and
       over pairs of different people, same-person pairs of the linked arm, dispersion, distance to the nearest visit of
       another person;
    2. coverage of the evaluated downstream patients: for every history visit the distance to the nearest pretraining
       visit of each arm, averaged per patient; patient-equal quantiles; paired difference linked - single per patient.
  part "errors" (after all 900 tasks pass the frozen `stats.load_all`)
    3. association, within patient and training seed, of the coverage difference with the C paired MSE difference.

Distances are Euclidean, in the model input space (standardised CLR, main) and in unstandardised CLR (sensitivity).
Nearest neighbours: the nearest visit (main); the mean of the 5 nearest visits; the mean of the 5 nearest people, each
person represented by its visit nearest to the query. The whole pretraining training pool is a reference: it contains
both arms, so its distances are never larger.

Downstream repeat s uses the pretraining run of sampling seed K.SEEDS[s] (frozen `stats.Context.pretraining`), the key of
`tasks.c_lists`. Descriptive patient-level bootstrap intervals; no test, no p or q value.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_detection import decompose as D
from submission.unified_abc_v1_posthoc import posthoc as P

OUT = {"inputs": Path("benchmarks/unified_abc_v1_coverage/coverage_inputs.json"),
       "errors": Path("benchmarks/unified_abc_v1_coverage/coverage_errors.json")}
BOOT = 2000
SEED_BOOT, SEED_ERRORS = 2026120705, 2026120706
NEAR = 5
SPACES = ("standardized", "clr")
MEASURES = ("visit_1", "visit_5", "people_5")
ARMS = ("linked", "single")
NOTE = ("POST HOC EXPLORATORY, INTERNAL. Specified after the internal view of 2026-12-07 and before any coverage number "
        "(coverage analysis plan, revision 2). Descriptive patient-level bootstrap intervals; no test, no p or q value. "
        "Differences are linked - single: a negative coverage difference means the linked arm is closer to the patient.")


# ------------------------------------------------------------------ geometry
def embed(space, x, kind):
    x = np.asarray(x, float)
    if kind == "standardized":
        return space.transform(x)
    if kind == "clr":
        return space.clr(space.compose(x))
    raise ValueError(f"Unknown space {kind}")


def distances(Q, X, elements=2 ** 23):
    """Euclidean distances [len(Q), len(X)] by direct subtraction, in chunks of queries (no loss for near duplicates)."""
    Q, X = np.asarray(Q, float), np.asarray(X, float)
    out = np.empty((len(Q), len(X)))
    step = max(1, elements // max(1, X.size))
    for i in range(0, len(Q), step):
        out[i:i + step] = np.sqrt(((Q[i:i + step, None, :] - X[None, :, :]) ** 2).sum(-1))
    return out


def nearest(dist, owners, k=NEAR):
    """{measure: per query row}: the nearest visit, the mean of the k nearest visits, and the mean of the k nearest people,
    each person represented by its visit nearest to the query (so one person's visits count as one neighbour)."""
    dist, owners = np.asarray(dist, float), np.asarray(owners)
    if dist.ndim != 2 or dist.shape[1] != len(owners):
        raise ValueError("One owner per pretraining visit")
    if len(set(owners.tolist())) < k:
        raise ValueError(f"Fewer than {k} people")
    srt = np.sort(dist, axis=1)
    order = np.argsort(owners, kind="stable")
    o = owners[order]
    starts = np.flatnonzero(np.r_[True, o[1:] != o[:-1]])
    per = np.sort(np.minimum.reduceat(dist[:, order], starts, axis=1), axis=1)
    return {"visit_1": srt[:, 0], "visit_5": srt[:, :k].mean(1), "people_5": per[:, :k].mean(1)}


def diversity(Xe, owners):
    """Composition diversity of one arm, every visit weighted equally."""
    Xe, owners = np.asarray(Xe, float), np.asarray(owners)
    dist = distances(Xe, Xe)
    i, j = np.triu_indices(len(Xe), 1)
    same = owners[i] == owners[j]
    other = np.where(owners[:, None] != owners[None, :], dist, np.inf)
    return {"pairwise_all": float(dist[i, j].mean()),
            "pairwise_different_people": float(dist[i, j][~same].mean()),
            "pairwise_same_person": float(dist[i, j][same].mean()) if same.any() else None,
            "same_person_pairs": int(same.sum()),
            "dispersion": float(np.linalg.norm(Xe - Xe.mean(0), axis=1).mean()),
            "nearest_other_person_median": float(np.median(other.min(1)))}


# ------------------------------------------------------------------ inputs
def evaluated(cohort):
    """{patient: history compositions} of the patients tested in the outer folds (the same in every repeat)."""
    sched = P.schedule(cohort)
    out = {}
    for p in sorted(sched):
        (days, x), = cohort.down[p].segments.values()
        h = cohort.history_index(np.asarray(days).astype(int))
        if not len(h):
            raise ValueError("An evaluated patient without history visits")
        out[p] = np.asarray(x, float)[h]
    return out


def arm_rows(cohort, lists):
    """{arm: (raw compositions, owner of every visit, sampling day of every visit)} of one seed."""
    linked, single = lists
    out = {}
    for arm, items in (("linked", {k: (s, list(v)) for k, (s, v) in linked.items()}),
                       ("single", {k: (s, [v]) for k, (s, v) in single.items()})):
        xs, owners, days = [], [], []
        for k in sorted(items):
            sid, idx = items[k]
            d, x = cohort.pool[k].segments[sid]
            xs.append(np.asarray(x, float)[idx])
            owners += [k] * len(idx)
            days.append(np.asarray(d)[idx])
        out[arm] = np.concatenate(xs), np.array(owners), np.concatenate(days)
    if len(out["linked"][0]) != len(out["single"][0]):
        raise ValueError("The two C arms differ in the number of visits")
    return out


def pool_rows(cohort):
    xs, owners = [], []
    for k in sorted(cohort.train):
        for sid in sorted(cohort.pool[k].segments):
            x = np.asarray(cohort.pool[k].segments[sid][1], float)
            xs.append(x)
            owners += [k] * len(x)
    return np.concatenate(xs), np.array(owners)


def source_week(cohort, rows):
    """Visit counts per (source, week bin) of each arm, with the frozen bins of `tasks.c_lists`; refused unless equal."""
    tasks = C.module("tasks")
    longest = {}
    for k in sorted(cohort.train):
        p = cohort.pool[k]
        longest.setdefault(p.source, {})[k] = [int(d) for d in p.segments[p.longest()][0]]
    bins = tasks.bins_for(cohort.params, longest)
    counts = {}
    for arm in ARMS:
        _, owners, days = rows[arm]
        cells = np.searchsorted(bins, np.asarray(days).astype(int), side="right") - 1
        if np.any(cells < 0) or np.any(cells >= len(bins)):
            raise ValueError("A C visit lies outside the frozen week bins")
        counts[arm] = Counter((cohort.pool[k].source, int(bins[c])) for k, c in zip(owners.tolist(), cells.tolist()))
    if counts["linked"] != counts["single"]:
        raise ValueError("The C arms differ in their visits per source and week")
    return {"matched": True, "cells": [[s, w, counts["linked"][s, w]] for s, w in sorted(counts["linked"])]}


def describe(cohort, rows):
    out = {}
    for arm, (x, owners, days) in rows.items():
        people = sorted(set(owners.tolist()))
        spans = [int(days[owners == k].max() - days[owners == k].min()) for k in people] if arm == "linked" else None
        out[arm] = {"people": len(people), "visits": int(len(x)),
                    "sources_people": dict(sorted(Counter(cohort.pool[k].source for k in people).items())),
                    "newborn_share_people": float(np.mean([cohort.pool[k].newborn for k in people]))
                    if cohort.params.name == "HMP2" else None,
                    "span_days_quartiles": [float(v) for v in np.quantile(spans, [.25, .5, .75])] if spans else None}
    out["people_in_both_arms"] = len(set(rows["linked"][1].tolist()) & set(rows["single"][1].tolist()))
    out["visits_by_source_and_week"] = source_week(cohort, rows)
    return out


def seed_mean(entries):
    """Equal-weight mean over seeds of every diversity figure; undefined if undefined in any seed."""
    out = {}
    for kind in SPACES:
        out[kind] = {}
        for a in ARMS:
            vals = [e[kind][a] for e in entries]
            out[kind][a] = {k: (None if any(v[k] is None for v in vals) else float(np.mean([v[k] for v in vals])))
                            for k in vals[0]}
    return out


def quantiles(v):
    v = np.asarray(v, float)
    return {"mean": float(v.mean()), "median": float(np.median(v)), "q75": float(np.quantile(v, .75)),
            "q90": float(np.quantile(v, .9))}


def paired_summary(delta, rng):
    delta = np.asarray(delta, float)
    idx = rng.integers(0, len(delta), size=(BOOT, len(delta)))
    q = lambda a: [float(np.quantile(a, p)) for p in (.025, .975)]  # noqa: E731
    return {"mean": float(delta.mean()), "mean_ci95": q(delta[idx].mean(1)), "median": float(np.median(delta)),
            "median_ci95": q(np.median(delta[idx], axis=1)), "share_linked_closer": float(np.mean(delta < 0))}


def patient_coverage(space, hist, sets, kind):
    """{set name: {measure: {patient: mean over the patient's history visits}}} for sets {name: (compositions, owners)}."""
    out = {}
    for name, (x, owners) in sets.items():
        X = embed(space, x, kind)
        out[name] = {m: {} for m in MEASURES}
        for p, h in hist.items():
            near = nearest(distances(embed(space, h, kind), X), owners)
            for m in MEASURES:
                out[name][m][p] = float(near[m].mean())
    return out


def check_disjoint(cohort, hist, lists):
    used = set(cohort.train) | {k for linked, single in lists.values() for k in (*linked, *single)}
    if set(hist) & used or set(hist) - set(cohort.down):
        raise ValueError("An evaluated patient is in the pretraining data or not in the downstream cohort")


def coverage_by_seed(cohort, space, total):
    """(hist, lists, {seed index: {space: patient_coverage}}), from the inputs only."""
    K, tasks = C.module("core"), C.module("tasks")
    hist = evaluated(cohort)
    lists, _ = tasks.c_lists(cohort, cohort.train, total=total)
    check_disjoint(cohort, hist, lists)
    pool = {kind: patient_coverage(space, hist, {"pool": pool_rows(cohort)}, kind)["pool"] for kind in SPACES}
    cov = {}
    for s, seed in enumerate(K.SEEDS):
        rows = arm_rows(cohort, lists[seed])
        cov[s] = {kind: {**patient_coverage(space, hist, {a: rows[a][:2] for a in ARMS}, kind), "pool": pool[kind]}
                  for kind in SPACES}
    return hist, lists, cov


def inputs_summary(cohorts, spaces, total=None):
    K = C.module("core")
    total = total or K.BLOCKS
    out = {"note": NOTE, "conventions": {"bootstrap": BOOT, "seed": SEED_BOOT, "near": NEAR, "spaces": list(SPACES),
                                         "measures": list(MEASURES), "patient_value": "mean over history visits",
                                         "downstream_repeat_to_sampling_seed": list(K.SEEDS),
                                         "space_standardized": "model input space: every column rescaled by the frozen SD",
                                         "space_clr": "unstandardised CLR: Aitchison distance on the frozen panel",
                                         "pool": "whole pretraining training pool, all segments: a reference, not a third arm "
                                                 "at the same visit budget; its distances are never larger",
                                         "age": "newborn flag of the pool (HMP2 only); MSK has no age field"}, "cohorts": {}}
    for ci, name in enumerate(sorted(cohorts)):
        cohort, space = cohorts[name], spaces[name]
        hist, lists, cov = coverage_by_seed(cohort, space, total)
        entry = {"evaluated_patients": len(hist), "downstream_cohort": len(cohort.down),
                 "history_visits": int(sum(len(h) for h in hist.values())), "pool_people": len(cohort.train), "seeds": []}
        for s, seed in enumerate(K.SEEDS):
            rows = arm_rows(cohort, lists[seed])
            seed_entry = {"sampling_seed": seed, "composition": describe(cohort, rows), "diversity": {}, "coverage": {}}
            for vi, kind in enumerate(SPACES):
                seed_entry["diversity"][kind] = {a: diversity(embed(space, rows[a][0], kind), rows[a][1]) for a in ARMS}
                c = cov[s][kind]
                ids = sorted(hist)
                seed_entry["coverage"][kind] = {}
                for mi, m in enumerate(MEASURES):
                    delta = np.array([c["linked"][m][p] - c["single"][m][p] for p in ids])
                    rng = np.random.default_rng([SEED_BOOT, ci, s, vi, mi])
                    seed_entry["coverage"][kind][m] = {
                        **{a: quantiles([c[a][m][p] for p in ids]) for a in (*ARMS, "pool")},
                        "linked_minus_single": paired_summary(delta, rng)}
            entry["seeds"].append(seed_entry)
        entry["diversity_seed_mean"] = seed_mean([e["diversity"] for e in entry["seeds"]])
        out["cohorts"][name] = entry
    return json.loads(json.dumps(out, allow_nan=False))


# ------------------------------------------------------------------ errors
def association(x_by_seed, y_by_seed, ids, rng):
    """Per seed: Spearman of coverage difference x and error difference y over the same patients, then their mean; tertiles
    of x per seed (ties kept together) with the mean of y. One set of patient indices resamples every seed together."""
    X = np.array([[x_by_seed[s][p] for p in ids] for s in sorted(x_by_seed)])
    Y = np.array([[y_by_seed[s][p] for p in ids] for s in sorted(x_by_seed)])
    per = [P.spearman(x, y) for x, y in zip(X, Y)]
    mean = None if None in per else float(np.mean(per))
    idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
    draws = []
    for i in idx:
        v = [P.spearman(x[i], y[i]) for x, y in zip(X, Y)]
        draws.append(None if None in v else float(np.mean(v)))
    ok = [d for d in draws if d is not None]
    tertiles = []
    for x, y in zip(X, Y):
        c = P.cuts(x)
        layer = P.assign(x, c)
        tertiles.append({"cut_points": c.tolist(), "groups": [
            {"patients": int(np.sum(layer == k)),
             "coverage_range": [float(x[layer == k].min()), float(x[layer == k].max())] if np.any(layer == k) else None,
             "mean_error_difference": float(y[layer == k].mean()) if np.any(layer == k) else None} for k in range(3)]})
    return {"spearman_by_seed": per, "spearman_mean": mean,
            "spearman_mean_ci95": [float(np.quantile(ok, q)) for q in (.025, .975)] if ok else None,
            "undefined_draws": len(draws) - len(ok), "tertiles_by_seed": tertiles}


def errors_summary(cohorts, spaces, res, total=None):
    K, stats, DS = C.module("core"), C.module("stats"), C.module("downstream")
    M = C.module("models")
    total = total or K.BLOCKS
    out = {"note": NOTE, "conventions": {"bootstrap": BOOT, "seed": SEED_ERRORS, "levels": list(DS.SENSITIVITY_LEVELS),
                                         "error": "C paired patient MSE, linked - single, mean of the three outer repeats per seed",
                                         "positive_spearman": "the closer the linked arm, the lower its error"}, "cohorts": {}}
    for ci, name in enumerate(sorted(cohorts)):
        hist, _, cov = coverage_by_seed(cohorts[name], spaces[name], total)
        ids = sorted(hist)
        entry = {}
        for mi, model in enumerate(M.MODELS):
            for level in DS.SENSITIVITY_LEVELS:
                d = stats.paired(res, name, model, stats.tag("C", "linked"), stats.tag("C", "single"), level)
                if sorted(d) != ids:
                    raise ValueError("The C results cover other patients than the coverage")
                y = {}
                for s in range(len(K.SEEDS)):
                    if any(sorted(k for k in d[p] if k[1] == s) != [(r, s) for r in range(3)] for p in ids):
                        raise ValueError("A patient lacks an outer repeat of a seed")
                    y[s] = {p: float(np.mean([d[p][r, s] for r in range(3)])) for p in ids}
                cell = {}
                for vi, kind in enumerate(SPACES):
                    cell[kind] = {}
                    for ki, m in enumerate(MEASURES):
                        x = {s: {p: cov[s][kind]["linked"][m][p] - cov[s][kind]["single"][m][p] for p in ids} for s in cov}
                        cell[kind][m] = association(x, y, ids, np.random.default_rng([SEED_ERRORS, ci, mi, level, vi, ki]))
                entry.setdefault(model, {})[str(level)] = cell
        out["cohorts"][name] = {"patients": len(ids), "models": entry}
    return json.loads(json.dumps(out, allow_nan=False))


# ------------------------------------------------------------------ the run
def run(part, root, out, context_class=None, load_all=None):
    stats = C.module("stats")
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():
        raise FileExistsError(out)
    context = (context_class or stats.Context)(root)
    if part == "inputs":
        summary = inputs_summary(context.cohort, context.space)
    elif part == "errors":
        summary = errors_summary(context.cohort, context.space, (load_all or stats.load_all)(context))
    else:
        raise ValueError(part)
    data = json.dumps(summary, indent=1, ensure_ascii=False).encode("utf-8")
    D.publish(out, data)
    print(out, D.sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=sorted(OUT))
    a = ap.parse_args(argv)
    run(a.part, C.ROOT, OUT[a.part])
    return 0


if __name__ == "__main__":
    sys.exit(main())
