"""Patient-level pairing of the neural models with a linear reference (post hoc analysis plan v3, sections 10.3-10.4).

Neural error averaged over the 3 seeds within an outer repeat, minus the reference error of the same patient and outer
repeat, then the 3 outer repeats with equal weights: one difference per patient. Macro difference = mean over patients.
Relative difference = macro difference / reference patient-macro MSE of the same level. Share = fraction of patients with
a difference strictly below 0. Interval: 2,000 paired patient resamples, seed 2026120802, the same draws for every row of a
cohort (patients sorted by id); numerator and denominator of the relative difference recomputed on the same draw; with any
zero denominator the relative interval is not given. Rows: cohorts x models x levels x {Scratch, B.P1, B.P2}.
"""
import math

import numpy as np

BOOT, SEED, RTOL, ROW_TOLERANCE = 2000, 2026120802, 1e-9, 1e-4
TAGS = ("Scratch", "B.P1", "B.P2")


def close(got, want, rtol=RTOL):
    """Relative agreement; a zero reference must match exactly; non-finite values never agree."""
    if not (math.isfinite(got) and math.isfinite(want)):
        return False
    return got == want if want == 0 else abs(got - want) <= rtol * abs(want)


def pair(neural, reference):
    """neural {pid: {(r, seed): mse}} with all 3 x 3 records; reference {pid: {r: mse}} with all 3 outer repeats.
    Returns (patients sorted, difference, neural mean, reference mean)."""
    need = {(r, s) for r in range(3) for s in range(3)}
    if set(neural) != set(reference):
        raise ValueError("Neural and reference errors cover different patients")
    pids = sorted(neural)
    d, nm, rm = [], [], []
    for p in pids:
        if set(neural[p]) != need:
            raise ValueError(f"Missing neural records for {p}")
        if set(reference[p]) != {0, 1, 2}:
            raise ValueError(f"Missing reference records for {p}")
        values = list(neural[p].values()) + list(reference[p].values())
        if not all(math.isfinite(v) and v >= 0 for v in values):
            raise ValueError("Invalid patient error")
        seed_mean = {r: float(np.mean([neural[p][r, s] for s in range(3)])) for r in range(3)}
        d.append(float(np.mean([seed_mean[r] - reference[p][r] for r in range(3)])))
        nm.append(float(np.mean([seed_mean[r] for r in range(3)])))
        rm.append(float(np.mean([reference[p][r] for r in range(3)])))
    return pids, np.array(d), np.array(nm), np.array(rm)


def draws(n, boot=BOOT, seed=SEED):
    return np.random.default_rng(seed).integers(0, n, (boot, n))


def row_summary(d, nm, rm, idx):
    """Point estimates and paired bootstrap intervals of one row; idx (boot, n) fixed patient draws."""
    rmacro = float(rm.mean())
    out = {"patients": int(len(d)), "reference_macro_mse": rmacro, "neural_macro_mse": float(nm.mean()),
           "macro_difference": float(d.mean()), "relative_difference": None if rmacro == 0 else float(d.mean() / rmacro),
           "share_neural_lower": float(np.mean(d < 0))}
    num, den = d[idx].mean(1), rm[idx].mean(1)
    out["macro_difference_ci95"] = [float(np.quantile(num, q)) for q in (.025, .975)]
    defined = den != 0
    out["relative_undefined_resamples"] = int((~defined).sum())
    out["relative_difference_ci95"] = [float(np.quantile(num / den, q)) for q in (.025, .975)] if defined.all() else None
    return out


def table(neural_by_row, reference_by_level, name, boot=BOOT, seed=SEED):
    """neural_by_row {(cohort, model, tag, level): {pid: {(r, s): v}}}; reference_by_level {(cohort, level): {pid: {r: v}}}.
    Both models of a cohort and level are paired with the same reference errors."""
    rows, cache = [], {}
    for (c, m, tag, lv) in sorted(neural_by_row, key=lambda k: (k[0], k[1], k[3], TAGS.index(k[2]))):
        pids, d, nm, rm = pair(neural_by_row[c, m, tag, lv], reference_by_level[c, lv])
        if c not in cache:
            cache[c] = (pids, draws(len(pids), boot, seed))
        if cache[c][0] != pids:
            raise ValueError("Patients differ between rows of one cohort")
        rows.append({"cohort": c, "model": m, "comparison": f"{tag} - {name}", "level": int(lv),
                     **row_summary(d, nm, rm, cache[c][1])})
    return rows


def check_rows(archive, test, targets, names, tolerance=ROW_TOLERANCE):
    """Target rows of one fold against one frozen archive. targets {pid: (true CLR (t, F), target days (t,))}."""
    if [str(x) for x in archive["features"]] != list(names):
        raise ValueError("Feature order differs from the archive")
    if [str(p) for p in archive["people"]] != list(test):
        raise ValueError("Test patients differ from the archive")
    owner, day, obs = archive["row_person"], archive["row_day"], archive["observed"]
    if obs.shape != archive["truth_clr"].shape or not np.all(obs):
        raise ValueError("Archived target rows are not wholly observed")
    want_owner = np.concatenate([np.full(len(targets[k][0]), i) for i, k in enumerate(test)])
    want_day = np.concatenate([targets[k][1] for k in test])
    if not (np.array_equal(owner, want_owner) and np.array_equal(day, want_day)):
        raise ValueError("Target rows differ from the archive")
    pairs = list(zip(owner.tolist(), day.tolist()))
    if len(set(pairs)) != len(pairs):
        raise ValueError("Duplicate target rows")
    Y = np.concatenate([targets[k][0] for k in test])
    if Y.shape != archive["truth_clr"].shape or not np.allclose(archive["truth_clr"], Y, rtol=tolerance, atol=tolerance):
        raise ValueError("True values differ from the archive")


def check_roster(frozen, val, train, levels, digest):
    """frozen = manifest["report"]["rosters"]["fits"][f"{r}{f}"]."""
    if frozen["validation"] != digest(sorted(val)):
        raise ValueError("Validation roster differs from the frozen one")
    for lv in levels:
        if len(train[:lv]) != lv or frozen[str(lv)] != digest(train[:lv]):
            raise ValueError("Training roster differs from the frozen one")
