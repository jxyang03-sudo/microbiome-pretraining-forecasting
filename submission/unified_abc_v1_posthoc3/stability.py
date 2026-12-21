"""Community stability: within- versus between-person Bray-Curtis distance by time distance (post hoc, descriptive).

Plan: post hoc analysis plan v3, section 9, written after the learning
curves and the unpaired ridge estimates were seen. Read-only on the frozen run; writes one aggregate JSON file outside
the run folder and never overwrites it.

Patients and history schedules come from the frozen archives: every Scratch task (both models, 3 outer repeats x 5 folds,
seed 0) passes the frozen `stats.load`; in every outer repeat the archived test patients of the 5 folds are the eligible
downstream patients, each once; a patient's archived history days are the same in every archive. Compositions are the
closed relative abundances in the frozen feature space (`Space.compose`, `other` included), rebuilt from the frozen
inputs for the history visits only; their CLR must equal the archived `history_clr` (tolerance 1e-4, as `stats.load`)
and the archived feature names must equal the frozen ones, otherwise the run stops. Same-day visits are merged in the
frozen inputs (`cohorts.merge_days`); the run stops if a patient has two history visits on one day.

Time is the day of the frozen inputs. MSK day 0 is the first transplant (benchmarks/msk_validation_v1/data.py,
`eligible_samples`: day = sample timepoint - first transplant timepoint).

Pairs. Within: two history visits of one patient, t_a < t_b. Between: ordered (anchor a of patient i, donor b of patient
j != i) with t_a < t_b; pairs with equal days are excluded. Delta = t_b - t_a.
Bins. Cut points c = quantile of the within-pair Delta at 0.2/0.4/0.6/0.8 (inverted_cdf, duplicates removed); bins
Delta <= c1, c1 < Delta <= c2, ... While some bin has fewer than 10 distinct patients among its within pairs, the first
such bin (lowest index) is merged into a neighbour: the one whose median within Delta (days) is closer, ties to the lower
index. Between pairs in a bin without within pairs have no support. Stages: HMP2 tertile cut points of all history visit
days (same quantile rule); MSK t < 0 / t >= 0, tertiles inside each side. Cell = (bin, stage of earlier visit, stage of
later visit), the same rule for within and between pairs.
Estimate per bin k (main analysis): patient i is an anchor patient of cell u if it has a within pair in u whose earlier
visit anchors at least one between pair in u. For anchor patients: W_iu = mean within distance in u, B_iu = mean distance
of all between pairs anchored at i's visits in u, n_iu = number of within pairs. W_ik, B_ik = n_iu-weighted means over the
cells of k where i is an anchor patient; the bin value is the equal-weight mean over anchor patients; D = B - W.
Bootstrap: 2,000 patient resamples, seed 2026120801; cut points, bins, stages and cells fixed. A patient drawn m_i times
counts m_i times as anchor patient; in between distances every donor j counts m_j times; copies of one patient never pair
with each other. A resample without anchor patients in a bin is invalid for that bin; percentile intervals only with at
least 95% valid resamples.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

BOOT, SEED, MIN_PATIENTS, VALID_SHARE, TOLERANCE = 2000, 2026120801, 10, 0.95, 1e-4
OUT = Path("benchmarks/unified_abc_v1_posthoc3/stability.json")
NOTE = ("Post hoc, descriptive (post hoc analysis plan v3, section 9): Bray-Curtis distance of history visits within and between "
        "patients, matched on time-distance bin and sampling stage of both visits; patient-bootstrap percentile intervals. "
        "Aggregates only; no test.")


# ------------------------------------------------------------------ rules
def cuts(x, qs):
    """Quantile cut points (inverted_cdf: always observed values), duplicates removed."""
    return np.unique(np.quantile(np.asarray(x, float), qs, method="inverted_cdf"))


def assign(x, c):
    """Bin index: x <= c1 -> 0, c1 < x <= c2 -> 1, ..., x > c_last -> len(c)."""
    return np.searchsorted(np.asarray(c, float), np.asarray(x, float), side="left")


def merge_bins(bins, patients, delta, min_patients=MIN_PATIENTS):
    """{raw bin: merged bin} over the raw bins that hold within pairs."""
    bins, patients, delta = np.asarray(bins), np.asarray(patients), np.asarray(delta, float)
    groups = [[b] for b in sorted(set(bins.tolist()))]

    def n_pat(g):
        return len(set(patients[np.isin(bins, g)].tolist()))

    def med(g):
        return float(np.median(delta[np.isin(bins, g)]))

    while len(groups) > 1:
        small = [i for i, g in enumerate(groups) if n_pat(g) < min_patients]
        if not small:
            break
        i = small[0]
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
        if len(nb) == 2:
            d0, d1 = (abs(med(groups[j]) - med(groups[i])) for j in nb)
            j = nb[0] if d0 <= d1 else nb[1]
        else:
            j = nb[0]
        lo, hi = min(i, j), max(i, j)
        groups[lo:hi + 1] = [groups[lo] + groups[hi]]
    return {b: k for k, g in enumerate(groups) for b in g}


def stages(days, cohort_name):
    """Stage of every visit: HMP2 tertiles; MSK split at day 0 (day 0 after), tertiles inside each side."""
    days = np.asarray(days, float)
    out = np.full(len(days), -1)
    sides = [days < 0, days >= 0] if cohort_name == "MSK" else [np.ones(len(days), bool)]
    base, edges = 0, []
    for side in sides:
        if not side.any():
            continue
        c = cuts(days[side], [1 / 3, 2 / 3])
        out[side] = base + assign(days[side], c)
        edges.append({"first_stage": base, "day_min": float(days[side].min()), "day_max": float(days[side].max()),
                      "cuts": c.tolist()})
        base += len(c) + 1
    return out, edges


def bray_curtis(P):
    """Pairwise Bray-Curtis of closed compositions: half the L1 distance."""
    P = np.asarray(P, float)
    return np.stack([0.5 * np.abs(P - P[a]).sum(1) for a in range(len(P))])


# ------------------------------------------------------------------ core
def build(person, day, comp, cohort_name, min_patients=MIN_PATIENTS):
    """person (V,) patient index 0..P-1, day (V,), comp (V, F) closed compositions -> fixed structure of section 9."""
    person, day, comp = np.asarray(person), np.asarray(day, float), np.asarray(comp, float)
    P = int(person.max()) + 1
    if set(person.tolist()) != set(range(P)):
        raise ValueError("Patient indices must be 0..P-1")
    if not np.all(np.isfinite(comp)) or np.any(comp < 0) or np.any(np.abs(comp.sum(1) - 1) > 1e-9):
        raise ValueError("Compositions must be finite, closed and non-negative")
    for p in range(P):
        d = day[person == p]
        if len(d) != len(np.unique(d)):
            raise ValueError("Same-day visits must be merged")
    D = bray_curtis(comp)
    st, edges = stages(day, cohort_name)
    a, b = np.nonzero(day[None, :] - day[:, None] > 0)                    # ordered pairs, t_a < t_b
    within = person[a] == person[b]
    if not within.any():
        raise ValueError("No within-person pairs")
    delta = day[b] - day[a]
    c = cuts(delta[within], [0.2, 0.4, 0.6, 0.8])
    raw = assign(delta, c)
    merge = merge_bins(raw[within], person[a][within], delta[within], min_patients)
    kbin = np.array([merge.get(int(x), -1) for x in raw])                  # -1: bin without within pairs, no support
    S, K = int(st.max()) + 1, max(merge.values()) + 1
    full = np.where(kbin >= 0, (kbin * S + st[a]) * S + st[b], -1)
    used = np.unique(full[full >= 0])
    cell = np.where(full >= 0, np.searchsorted(used, full), -1)           # compact cell index
    U = len(used)
    ok = cell >= 0
    w, bt = within & ok, ~within & ok
    Wsum, Wcnt = np.zeros((P, U)), np.zeros((P, U))
    np.add.at(Wsum, (person[a][w], cell[w]), D[a, b][w])
    np.add.at(Wcnt, (person[a][w], cell[w]), 1)
    Bsum, Bcnt, Mcnt = np.zeros((P, U, P)), np.zeros((P, U, P)), np.zeros((P, U, P))
    np.add.at(Bsum, (person[a][bt], cell[bt], person[b][bt]), D[a, b][bt])
    np.add.at(Bcnt, (person[a][bt], cell[bt], person[b][bt]), 1)
    marked = np.zeros((len(person), U), bool)                              # earlier visits of within pairs, per cell
    marked[a[w], cell[w]] = True
    sel = bt.copy()
    sel[bt] = marked[a[bt], cell[bt]]
    np.add.at(Mcnt, (person[a][sel], cell[sel], person[b][sel]), 1)
    return {"P": P, "K": K, "S": S, "U": U, "Wsum": Wsum, "Wcnt": Wcnt, "Bsum": Bsum, "Bcnt": Bcnt, "Mcnt": Mcnt,
            "bin_of_cell": used // (S * S), "early_of_cell": (used // S) % S, "late_of_cell": used % S,
            "cuts": c.tolist(), "merge": {int(k): int(v) for k, v in sorted(merge.items())}, "stage_edges": edges,
            "pairs": {"within": within, "delta": delta, "cell": cell, "bin": kbin, "day_a": day[a], "day_b": day[b],
                      "person_a": person[a], "person_b": person[b]}}


def estimate(s, mult=None):
    """Per bin: (W, B, D) or None without anchor patients; and the anchor indicator (P, U) of this resample."""
    m = np.ones(s["P"]) if mult is None else np.asarray(mult, float)
    Bs = s["Bsum"] @ m                                                     # donors weighted m_j; j == i never stored
    Bc = s["Bcnt"] @ m
    Mc = s["Mcnt"] @ m
    anchor = (s["Wcnt"] > 0) & (Mc > 0) & (m[:, None] > 0)
    Wiu = np.divide(s["Wsum"], s["Wcnt"], out=np.zeros_like(s["Wsum"]), where=s["Wcnt"] > 0)
    Biu = np.divide(Bs, Bc, out=np.zeros_like(Bs), where=Bc > 0)
    n = np.where(anchor, s["Wcnt"], 0.0)
    out = []
    for k in range(s["K"]):
        cols = s["bin_of_cell"] == k
        nk = n[:, cols].sum(1)
        who = nk > 0
        if not who.any():
            out.append(None)
            continue
        Wik = (n[:, cols] * Wiu[:, cols]).sum(1)[who] / nk[who]
        Bik = (n[:, cols] * Biu[:, cols]).sum(1)[who] / nk[who]
        W, B = float(np.average(Wik, weights=m[who])), float(np.average(Bik, weights=m[who]))
        out.append((W, B, B - W))
    return out, anchor


def bootstrap(s, boot=BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    draws = [[] for _ in range(s["K"])]
    for _ in range(boot):
        mult = np.bincount(rng.integers(0, s["P"], s["P"]), minlength=s["P"])
        for k, e in enumerate(estimate(s, mult)[0]):
            if e is not None:
                draws[k].append(e)
    out = []
    for k in range(s["K"]):
        row = {"valid_resamples": len(draws[k]), "interval": None}
        if len(draws[k]) >= VALID_SHARE * boot:
            arr = np.array(draws[k])
            row["interval"] = {name: [float(np.quantile(arr[:, i], q)) for q in (.025, .975)]
                               for i, name in enumerate(("within", "between", "difference"))}
        out.append(row)
    return out


def q3(x):
    x = np.asarray(x, float)
    return [float(np.quantile(x, q)) for q in (.25, .5, .75)] if len(x) else None


def summary(s, boot=BOOT, seed=SEED):
    est, anchor = estimate(s)
    ci = bootstrap(s, boot, seed)
    pr = s["pairs"]
    ok = pr["cell"] >= 0
    counted = np.zeros(len(ok), bool)                                      # pair in a cell where its anchor is an anchor patient
    counted[ok] = anchor[pr["person_a"][ok], pr["cell"][ok]]
    bins = []
    for k in range(s["K"]):
        inb = pr["bin"] == k
        w, b = inb & pr["within"], inb & ~pr["within"]
        pw, pu = set(pr["person_a"][w].tolist()), set(pr["person_a"][w & counted].tolist())
        bins.append({
            "bin": k, "delta_range_days": [float(pr["delta"][w].min()), float(pr["delta"][w].max())],
            "within_pairs": int(w.sum()), "between_pairs": int(b.sum()),
            "within_pairs_used": int((w & counted).sum()), "between_pairs_used": int((b & counted).sum()),
            "within_pairs_excluded": int((w & ~counted).sum()), "patients_with_within_pairs": len(pw),
            "anchor_patients": len(pu), "patients_excluded": len(pw - pu),
            "delta_quartiles_days": {"within": q3(pr["delta"][w & counted]), "between": q3(pr["delta"][b & counted])},
            "earlier_day_quartiles": {"within": q3(pr["day_a"][w & counted]), "between": q3(pr["day_a"][b & counted])},
            "later_day_quartiles": {"within": q3(pr["day_b"][w & counted]), "between": q3(pr["day_b"][b & counted])},
            "estimate": None if est[k] is None else dict(zip(("within", "between", "difference"), est[k])),
            **ci[k]})
    cells = []
    for u in range(s["U"]):
        inu = pr["cell"] == u
        wu = inu & pr["within"]
        cells.append({"bin": int(s["bin_of_cell"][u]), "early_stage": int(s["early_of_cell"][u]),
                      "late_stage": int(s["late_of_cell"][u]), "within_pairs": int(wu.sum()),
                      "between_pairs": int((inu & ~pr["within"]).sum()), "within_pairs_excluded": int((wu & ~counted).sum()),
                      "anchor_patients": int(anchor[:, u].sum()),
                      "patients_excluded": len(set(pr["person_a"][wu].tolist())) - int(anchor[:, u].sum())})
    return {"delta_cuts_days": s["cuts"], "bin_merge": {str(k): v for k, v in s["merge"].items()},
            "stage_edges": s["stage_edges"], "between_pairs_without_bin": int(((pr["bin"] < 0) & ~pr["within"]).sum()),
            "bins": bins, "cells": cells}


# ------------------------------------------------------------------ frozen inputs and archives
def history_inputs(cohort, space, ids):
    """{patient: (history days, closed compositions, CLR)} from the frozen inputs; target visits are never read."""
    out = {}
    for k in ids:
        (days, x), = cohort.down[k].segments.values()
        hi = cohort.history_index(days)
        y = space.compose(np.asarray(x, float)[hi])
        c = np.log(y + space.eps)
        out[k] = (np.asarray(days)[hi].astype(int), y, c - c.mean(1, keepdims=True))
    return out


def check_archive(a, names, hist, seen):
    """One archive against the frozen inputs: features, history schedule and history CLR of every test patient.
    `seen` keeps the archived schedule of each patient across archives. Returns the archived test patients."""
    if [str(x) for x in a["features"]] != list(names):
        raise ValueError("The archive features are not the frozen ones")
    people, hp, hd, hc = [str(p) for p in a["people"]], a["history_person"], a["history_day"], a["history_clr"]
    for i, p in enumerate(people):
        rows = np.flatnonzero(hp == i)
        days = [int(d) for d in hd[rows]]
        if seen.setdefault(p, days) != days:
            raise ValueError(f"The history schedule of {p} differs between archives")
        mine_days, _, mine_clr = hist[p]
        if days != mine_days.tolist() or len(days) != len(set(days)):
            raise ValueError(f"The history schedule of {p} is not that of the frozen inputs")
        if hc[rows].shape != mine_clr.shape or not np.allclose(hc[rows], mine_clr, rtol=TOLERANCE, atol=TOLERANCE):
            raise ValueError(f"The history abundances of {p} are not those of the frozen inputs (columns or mapping)")
    return people


def collect(root):
    """{cohort: (person index, day, composition, patient ids, features)} after all archive checks."""
    from submission.unified_abc_v1 import common as C
    stats, DS, M = (C.module(x) for x in ("stats", "downstream", "models"))
    context = stats.Context(root)
    context.check_complete()
    out = {}
    for name in stats.COHORTS:
        cohort, space = context.cohort[name], context.space[name]
        ids = cohort.eligible()
        hist = history_inputs(cohort, space, ids)
        seen = {}
        for model in M.MODELS:
            for r in range(3):
                tested = []
                for f in range(5):
                    audit, _, _ = stats.load(context, name, model, r, f, "scratch_0")
                    data = (DS.folder_for(context.root, name, model, r, f, "scratch_0") / "predictions.npz").read_bytes()
                    if hashlib.sha256(data).hexdigest() != audit["archive_sha256"]:
                        raise ValueError("A prediction archive changed while it was read")
                    tested += check_archive(np.load(io.BytesIO(data)), space.names, hist, seen)
                if sorted(tested) != sorted(ids) or len(tested) != len(set(tested)):
                    raise ValueError(f"The test patients of {name} {model} r{r} are not the eligible patients, each once")
        index = {k: i for i, k in enumerate(ids)}
        person = np.concatenate([np.full(len(hist[k][0]), index[k]) for k in ids])
        day = np.concatenate([hist[k][0] for k in ids])
        comp = np.vstack([hist[k][1] for k in ids])
        out[name] = (person, day, comp, ids, list(space.names))
    return out


def analyse(inputs, boot=BOOT, seed=SEED):
    res = {"note": NOTE, "bootstrap": boot, "seed": seed, "min_patients_per_bin": MIN_PATIENTS}
    for name, (person, day, comp, ids, names) in inputs.items():
        s = build(person, day, comp, name)
        res[name] = {"patients": len(ids), "history_visits": int(len(person)), "features": len(names),
                     "history_day_range": [int(np.min(day)), int(np.max(day))], **summary(s, boot, seed)}
    return json.loads(json.dumps(res, allow_nan=False))


def run(root, out):
    from submission.unified_abc_v1_detection.decompose import publish, sha
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():
        raise FileExistsError(out)
    data = json.dumps(analyse(collect(root)), indent=1, allow_nan=False).encode("utf-8")
    publish(out, data)
    print(out, sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    from submission.unified_abc_v1 import common as C
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
