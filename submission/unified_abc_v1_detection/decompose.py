"""Descriptive decomposition of the downstream error by detection status (design amendment 10). Read-only; aggregates only.

Runs once, after all 900 downstream tasks are complete. Every task passes the frozen `stats.load`, and the results pass the
frozen `Results.check`, exactly as in the final report. Writes one JSON file outside the run folder and never overwrites it.

Detection is a positive value of the closed composition (`Space.compose`) before eps, rebuilt from the frozen inputs. The
reference of a patient is the last history visit. Each target cell falls into one of four classes (reference -> target); the
contribution of a class is its summed squared error over all target cells of the patient, so the four add up to the patient
MSE. Aggregation follows the main metric: training seeds within an outer repeat, then outer repeats, then patients equally.
Differences are formed per patient, outer fold and training seed before averaging. No tests, no intervals, no patient rows.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
import socket
import sys

import numpy as np

from submission.unified_abc_v1 import common as C

OUT = Path("benchmarks/unified_abc_v1_detection/decomposition.json")
CLASSES = ("not_detected->not_detected", "not_detected->detected", "detected->not_detected", "detected->detected")
SUM_TOLERANCE = 1e-9            # design amendment 10, implementation detail 2
BASELINE_TOLERANCE = 1e-4       # design amendment 10, implementation detail 5 (the formula of simple_baselines_20261201/baselines.py)
BASELINE_SOURCE = "9e9f60d133eec1bab7b6d16254a433da61bac1b3dfca8b9b5bf433f1e3164f02"     # sha256 of its aggregate.json
BASELINE_REFERENCE = {"HMP2": {"last_observation": 7.863284331523171, "history_mean": 5.818840368232016},
                      "MSK": {"last_observation": 9.03261980755797, "history_mean": 7.305991059166761}}
BASELINE_MODEL, BASELINE_KIND = "M2", "scratch_0"    # design amendment 10, implementation detail 5: one archive per fold, M2, Scratch, seed 0
NOTE = ("Descriptive analysis written before any model result was seen (design amendment 10). Detected: positive closed composition "
        "before eps. Reference: last history visit. Contributions are squared errors of a class divided by all target cells "
        "of the patient; the four classes add up to the patient-macro CLR MSE. No test, no interval.")


# ------------------------------------------------------------------ cells
def detection(cohort, space, r, f):
    """(digest, true CLR, history CLR, target detected, history detected) of one fold, built like the frozen `accept.sheet`."""
    K = C.module("core")
    people = cohort.roster(r, f)[2]
    (h0, h1), (t0, t1) = cohort.params.history, cohort.params.target
    cols, truth, past, seen, before = [[] for _ in range(5)], [], [], [], []
    for i, k in enumerate(people):
        (days, x), = cohort.down[k].segments.values()
        y = np.asarray(x, float) @ space.M
        c = np.log(y / y.sum(1, keepdims=True) + space.eps)
        c = c - c.mean(1, keepdims=True)
        found = space.compose(x) > 0
        for v, d in enumerate(int(d) for d in days):
            if h0 <= d <= h1:
                cols[3].append(i), cols[4].append(d), past.append(c[v]), before.append(found[v])
            if t0 <= d <= t1:
                cols[0].append(i), cols[1].append(d), cols[2].append(v), truth.append(c[v]), seen.append(found[v])
    n, width = len(truth), len(space.names)
    digest = K.digest([list(people), *cols, list(space.names), n * width, [n, width], space.digest()])
    return digest, np.array(truth), np.array(past), np.array(seen, bool).reshape(n, width), np.array(before, bool).reshape(-1, width)


def classes(archive, seen, before):
    """Class index 0..3 of every target cell: 2 x (detected at the last history visit) + (detected at the target)."""
    hp, rp, hd = archive["history_person"], archive["row_person"], archive["history_day"]
    last = []
    for i in range(len(archive["people"])):
        rows = np.flatnonzero(hp == i)
        if not len(rows) or np.any(np.diff(hd[rows]) <= 0):
            raise ValueError("A patient without an ordered history in the archive")
        last.append(rows[-1])
    if before.shape[0] != len(hp) or seen.shape[0] != len(rp):
        raise ValueError("The archive rows are not those of the frozen inputs")
    return 2 * before[np.array(last)][rp].astype(int) + seen.astype(int)


def split(err, code):
    """[four contributions] of one patient: squared errors of each class over all of the patient's target cells."""
    return np.array([err[code == k].sum() for k in range(4)]) / err.size


def share(code):
    return np.array([(code == k).sum() for k in range(4)]) / code.size


def baselines(archive, code):
    """{forecast: {patient: contributions}} of last observation and history mean on the archived values (float64)."""
    truth, past = archive["truth_clr"].astype(float), archive["history_clr"].astype(float)
    out = {"last_observation": {}, "history_mean": {}}
    for i, p in enumerate(str(p) for p in archive["people"]):
        h, rows = past[archive["history_person"] == i], archive["row_person"] == i
        for name, guess in (("last_observation", h[-1]), ("history_mean", h.mean(0))):
            out[name][p] = split((guess[None] - truth[rows]) ** 2, code[rows])
    return out


# ------------------------------------------------------------------ aggregation (as stats.patient_mean, for vectors)
def patient_mean(rows):
    """{patient: vector}: training seeds within an outer repeat first, then outer repeats, with equal weights."""
    return {p: np.mean([np.mean([v for (r, _), v in x.items() if r == q], axis=0) for q in sorted({r for r, _ in x})], axis=0)
            for p, x in rows.items()}


def macro(rows):
    m = patient_mean(rows)
    return np.mean([m[p] for p in sorted(m)], axis=0)


def within(contribution, shares):
    return [float(c / s) if s > 0 else None for c, s in zip(contribution, shares)]


def close(a, b, scale, tolerance=SUM_TOLERANCE):
    return abs(a - b) <= tolerance * max(1.0, scale)


# ------------------------------------------------------------------ the run
def sha(data):
    return hashlib.sha256(data).hexdigest()


def collect(root):
    """(frozen Results, parts[c, m, tag, level][patient][(r, seed)], shares[c][patient][r], base[c][forecast][patient][(r, 0)])."""
    stats, DS, K, M = (C.module(x) for x in ("stats", "downstream", "core", "models"))
    context = stats.Context(root)
    context.check_complete()
    res, parts, shares, base, sheets = stats.Results(), defaultdict(lambda: defaultdict(dict)), defaultdict(dict), {}, {}
    for cohort in stats.COHORTS:
        space = context.space[cohort]
        for model in M.MODELS:
            for r in range(3):
                for f in range(5):
                    if (cohort, r, f) not in sheets:
                        got = detection(context.cohort[cohort], space, r, f)
                        want = context.sheet(cohort, r, f)
                        if got[0] != want[0] or not np.array_equal(got[1], want[1]) or not np.array_equal(got[2], want[2]):
                            raise ValueError("The rebuilt cells are not those of the frozen sheet")
                        sheets[cohort, r, f] = got
                    digest, _, _, seen, before = sheets[cohort, r, f]
                    for s in range(3):
                        kinds = [f"scratch_{s}"] + [f"main_{c}_{s}" for c in K.COMPARISONS] + \
                            ([f"nonewborn_{c}_{s}" for c in "AB"] if cohort == "HMP2" else [])
                        for kind in kinds:
                            audit, mse, truth = stats.load(context, cohort, model, r, f, kind)
                            res.add(audit, mse, truth, s)
                            data = (DS.folder_for(context.root, cohort, model, r, f, kind) / "predictions.npz").read_bytes()
                            if sha(data) != audit["archive_sha256"]:
                                raise ValueError("A prediction archive changed while it was read")
                            a = np.load(io.BytesIO(data))
                            if [str(x) for x in a["features"]] != list(space.names) or DS.target_record(io.BytesIO(data))[0] != digest:
                                raise ValueError("The archive features or targets are not the frozen ones")
                            code = classes(a, seen, before)
                            people, owner, true = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
                            for i, p in enumerate(people):
                                one = share(code[owner == i])
                                if shares[cohort].setdefault(p, {}).setdefault(r, one).tolist() != one.tolist():
                                    raise ValueError("The cells of a patient differ between tasks")
                            if model == BASELINE_MODEL and kind == BASELINE_KIND:
                                if (cohort, r, f) in base:
                                    raise ValueError("Two baseline sources for one fold")
                                base[cohort, r, f] = baselines(a, code)
                            for name in a.files:
                                if not name.startswith("pred|"):
                                    continue
                                _, tag, level = name.split("|")
                                if tag != "Scratch" and tag.count(".") != 1:            # own step and newborn sensitivities
                                    continue
                                err = (a[name].astype(float) - true) ** 2
                                for i, p in enumerate(people):
                                    v = split(err[owner == i], code[owner == i])
                                    if not close(v.sum(), mse[tag][level][p], mse[tag][level][p]):
                                        raise ValueError("The four classes do not add up to the patient MSE")
                                    store = parts[cohort, model, tag, int(level)][p]
                                    if (r, s) in store:
                                        raise ValueError("Duplicate record")
                                    store[r, s] = v
    res.check()
    if set(base) != set(sheets):
        raise ValueError("A fold without its baseline source")
    folded = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    for (cohort, r, f), forecasts in base.items():
        for name, rows in forecasts.items():
            for p, v in rows.items():
                folded[cohort][name][p][r, 0] = v
    return res, parts, shares, folded


def summarise(res, parts, shares, base):
    stats, K, M = (C.module(x) for x in ("stats", "core", "models"))
    out = {"note": NOTE, "classes": list(CLASSES), "cohorts": {}}
    for cohort in stats.COHORTS:
        cells = shares[cohort]
        if any(len(set(map(tuple, (v.tolist() for v in x.values())))) != 1 or sorted(x) != [0, 1, 2] for x in cells.values()):
            raise ValueError("The cells of a patient differ between outer repeats")
        weight = np.mean([cells[p][0] for p in sorted(cells)], axis=0)
        entry = {"patients": len(cells), "cell_share": weight.tolist(), "baselines": {}, "models": {}}
        for name, rows in base[cohort].items():
            v = macro(rows)
            want = BASELINE_REFERENCE[cohort][name]
            if set(rows) != set(cells) or abs(v.sum() - want) > BASELINE_TOLERANCE * (1 + want):
                raise ValueError(f"The {name} baseline differs from its reference")
            entry["baselines"][name] = {"contribution": v.tolist(), "total": float(v.sum()), "within_class_mse": within(v, weight)}
        for model in M.MODELS:
            for level in stats.LEVELS[cohort]:
                scratch = float(np.mean(list(stats.scratch_mean(res, cohort, model, level).values())))
                cell = {"absolute": {}, "differences": []}
                for tag in ["Scratch"] + [f"{c}.{a}" for c, arms in K.COMPARISONS.items() for a in arms]:
                    rows = parts[cohort, model, tag, level]
                    if set(rows) != set(cells):
                        raise ValueError("An arm covers other patients")
                    v = macro(rows)
                    main = res.scratch[cohort, model, level] if tag == "Scratch" else res.arm[cohort, model, tag, level]
                    if not close(v.sum(), float(np.mean(list(stats.patient_mean(main).values()))), scratch):
                        raise ValueError("The four classes do not add up to the patient-macro MSE")
                    cell["absolute"][tag] = {"contribution": v.tolist(), "total": float(v.sum()), "within_class_mse": within(v, weight)}
                for c, (one, two) in K.COMPARISONS.items():
                    for a, b in ((one, "Scratch"), (two, "Scratch"), (one, two)):
                        x, y = parts[cohort, model, stats.tag(c, a), level], parts[cohort, model, stats.tag(c, b), level]
                        if any(set(x[p]) != set(y[p]) for p in x):
                            raise ValueError("Unpaired records")
                        v = macro({p: {k: x[p][k] - y[p][k] for k in x[p]} for p in x})
                        d = float(np.mean(list(stats.patient_mean(stats.paired(res, cohort, model, stats.tag(c, a), stats.tag(c, b),
                                                                               level)).values())))
                        if not close(v.sum(), d, scratch):
                            raise ValueError("The components do not add up to the difference of the main analysis")
                        cell["differences"].append({"comparison": c, "first": a, "second": b, "components": v.tolist(),
                                                    "mean_difference": d})
                entry["models"].setdefault(model, {})[str(level)] = cell
        out["cohorts"][cohort] = entry
    return json.loads(json.dumps(out, allow_nan=False))


def publish(out, data):
    """Exclusive and atomic: the complete file appears under its name only if no file of that name exists. A hard link fails
    on an existing name and never replaces it. Once the private temporary file exists, one cleanup covers writing, closing and
    linking; if the cleanup itself fails, the message says whether the output was published (a killed process can still
    leave a temporary file, never a changed output)."""
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{socket.gethostname()}.{os.getpid()}.{secrets.token_hex(8)}.tmp")
    h, linked = open(tmp, "xb"), False
    try:
        with h:
            h.write(data)
            h.flush()
            os.fsync(h.fileno())
        os.link(tmp, out)
        linked = True
    finally:
        try:
            tmp.unlink()
        except OSError as e:
            print(f"{'Output published' if linked else 'Nothing published'}; the temporary file {tmp} could not be removed: {e}",
                  file=sys.stderr)


def run(root, out):
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():                                # early refusal before anything is read; publish() is the real guard
        raise FileExistsError(out)
    data = json.dumps(summarise(*collect(root)), indent=1, ensure_ascii=False).encode("utf-8")
    publish(out, data)
    print(out, sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
