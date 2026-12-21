"""Validated patient-level loaders for the paper-1 strict A/B/C runs (HMP2 and MSK, M2 and TPG).

Every value is keyed by (patient, outer repeat, sampling seed). The loaders reject, instead of silently
intersecting: duplicate or missing (repeat, seed) records, arms whose patient set differs from the fold's test
roster, rosters that change between seeds / comparisons / archives (or, for MSK, cohort sizes), fold or
pretraining fingerprints that change between seeds, labelled-subset digests that differ between arms or
archives, transferred encoder digests that differ from the archived pretrained encoders, non-finite or negative
MSEs, and (where required) missing per-visit prediction archives.
"""
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.small_sample_stats_v1.run import read

SEEDS = (2026112511, 2026112512, 2026112513)
REPEATS, FOLDS = range(3), range(5)
REQUIRED = frozenset((r, s) for r in REPEATS for s in SEEDS)
HMP2_FORMAL, HMP2_SUPPLEMENT = ("0.1", "0.25", "1.0"), ("0.5", "0.75")
HMP2_LEVELS = ("0.1", "0.25", "0.5", "0.75", "1.0")
HMP2_ARMS = {"A": ("E-long-P1-L", "E-long-P1-U"), "B": ("E-eligible-P1", "E-eligible-P2"),
             "C": ("E-budget-P1-L", "E-budget-P1-U")}
MSK_ARMS = {"A": ("A-linked", "A-single"), "B": ("P1", "P2"), "C": ("C-linked", "C-single")}
MSK_SIZES = (20, 50, 100, 200)
PREDICTIONS = "forecast_predictions.json.gz"


def same(store, key, value, what):
    if store.setdefault(key, value) != value:
        raise ValueError(f"{what} differs for {key}")


def put(values, pid, key, mse):
    mse = float(mse)
    if not np.isfinite(mse) or mse < 0:
        raise ValueError(f"Invalid MSE for {pid}")
    if key in values[pid]:
        raise ValueError(f"Duplicate record for {pid} at (repeat, seed) {key}")
    values[pid][key] = mse


def averaged(per_arm):
    """per_arm: {arm: {pid: {(r, seed): mse}}} -> {arm: {pid: mean}} after full-coverage checks."""
    rosters = {arm: set(v) for arm, v in per_arm.items()}
    if len({frozenset(s) for s in rosters.values()}) != 1:
        raise ValueError("Arms cover different patients")
    out = {}
    for arm, patients in per_arm.items():
        for pid, keys in patients.items():
            if set(keys) != REQUIRED:
                raise ValueError(f"Patient {pid} lacks or has extra (repeat, seed) records in {arm}")
        out[arm] = {pid: float(np.mean(list(keys.values()))) for pid, keys in patients.items()}
    return out


def load_hmp2(formal, supplement, model, comparison, levels, require_archive, raw=False):
    """Return ({level: {arm: {pid: mean}}}, {level: [labelled training patients per fold]}).

    With raw=True also return the per-(repeat, seed) values and each patient's outer fold per repeat.
    """
    arms = ("Scratch", *HMP2_ARMS[comparison])
    blocks = [(Path(formal), [lv for lv in HMP2_FORMAL if lv in levels])]
    if supplement is not None:
        blocks.append((Path(supplement), [lv for lv in HMP2_SUPPLEMENT if lv in levels]))
    if set(levels) - {lv for _, lvs in blocks for lv in lvs}:
        raise ValueError("A requested label level has no archive")
    values = {(lv, arm): defaultdict(dict) for lv in levels for arm in arms}
    fingerprints, rosters, subsets, counts, fold_of = {}, {}, {}, defaultdict(list), {}
    for seed in SEEDS:
        encoders = {arm: read(Path(formal) / f"{model}_{comparison}_{seed}" / "external" / "fits" /
                              f"pretrain_{model}_{arm}.json")["encoder_sha256"] for arm in arms[1:]}
        for root, wanted in blocks:
            if not wanted:
                continue
            for r in REPEATS:
                for f in FOLDS:
                    folder = root / f"{model}_{comparison}_{seed}" / f"r{r}_f{f}"
                    audit = read(folder / "audit.json")
                    if not audit.get("test_evaluated"):
                        raise ValueError(f"Not evaluated: {folder}")
                    same(fingerprints, (r, f), audit["fold_fingerprint"], "Fold fingerprint")
                    table = read(folder / "private" / "test_results.json")["forecast"]
                    roster = frozenset(table["HistoryMean"])
                    same(rosters, (r, f), roster, "Test roster")
                    for pid in roster:
                        same(fold_of, (pid, r), f, "Outer fold of a patient")
                    # n_test counts every outer-test patient; only forecast-eligible ones are scored.
                    if "n_test" in audit and len(roster) > audit["n_test"]:
                        raise ValueError(f"More scored patients than audited test patients: {folder}")
                    if require_archive and not (folder / "private" / PREDICTIONS).exists():
                        raise ValueError(f"Missing prediction archive: {folder}")
                    if root != Path(formal):   # only the supplement audits record roster sizes (all five levels)
                        for lv in levels:
                            counts[lv].append(audit["subset_counts"][lv])
                    for lv in wanted:
                        for arm in arms:
                            rec = audit["fits"][f"{model}|forecast|{arm}|{lv}"]
                            same(subsets, (r, f, lv), rec["subset_sha256"], "Labelled subset")
                            if arm != "Scratch" and rec["encoder_init_sha256"] != encoders[arm]:
                                raise ValueError(f"Transferred encoder differs: {folder} {arm}")
                            rows = table[f"{model}|{arm}|{lv}"]
                            if frozenset(rows) != roster:
                                raise ValueError(f"Arm roster differs from the test roster: {folder} {arm}")
                            for pid, v in rows.items():
                                put(values[lv, arm], pid, (r, seed), v[0])
    out = {lv: averaged({arm: values[lv, arm] for arm in arms}) for lv in levels}
    if raw:
        rows = {key: {pid: dict(v) for pid, v in d.items()} for key, d in values.items()}
        return out, dict(counts), rows, fold_of
    return out, dict(counts)


def load_msk(api, data, root, model, comparison, sizes, require_archive, cache, raw=False):
    """Return ({size: {arm: {pid: mean}}}, {size: (train counts, validation counts)}).

    With raw=True also return {size: {arm: {pid: {(repeat, seed): mse}}}} and each patient's outer fold per repeat.
    """
    dev, aux, plan = data
    arms = ("Scratch", *MSK_ARMS[comparison])
    out, counts, raws = {}, {}, {}
    rosters = cache.setdefault("rosters", {})
    fold_of = cache.setdefault("fold_of", {})
    for n in sizes:
        values = {arm: defaultdict(dict) for arm in arms}
        fingerprints, train, val = {}, [], []
        for r in REPEATS:
            for f in FOLDS:
                if (r, f, n) not in cache:
                    inner, early, *_ = api.partitions(dev, aux, r, f, n, plan)
                    cache[r, f, n] = (len(inner), len(early))
                train.append(cache[r, f, n][0])
                val.append(cache[r, f, n][1])
                for seed in SEEDS:
                    job = (r, f, n, seed)
                    folder = api.job_root(Path(root), model, job)
                    pre = read(folder / "pretrain" / "audit.json")
                    down = read(folder / "downstream" / "audit.json")
                    if (pre["job"] != list(job) or down["job"] != list(job) or pre["model"] != model
                            or down["model"] != model or down["fingerprint"] != pre["fingerprint"]):
                        raise ValueError(f"Job, model or fingerprint provenance differs: {folder}")
                    same(fingerprints, (r, f), pre["fingerprint"], "Pretraining fingerprint")
                    for arm in arms[1:]:
                        if down["fits"][arm]["encoder_init_sha256"] != pre["digests"][arm]:
                            raise ValueError(f"Transferred encoder differs: {folder} {arm}")
                    if require_archive and not (folder / "downstream" / PREDICTIONS).exists():
                        raise ValueError(f"Missing prediction archive: {folder}")
                    private = read(folder / "downstream" / "private.json")
                    roster = frozenset(private["Scratch"])
                    same(rosters, (r, f), roster, "Test roster")
                    for pid in roster:
                        same(fold_of, (pid, r), f, "Outer fold of a patient")
                    for arm in arms:
                        if frozenset(private[arm]) != roster:
                            raise ValueError(f"Arm roster differs from the test roster: {folder} {arm}")
                        for pid, row in private[arm].items():
                            put(values[arm], pid, (r, seed), row["mse"])
        out[n] = averaged(values)
        counts[n] = (train, val)
        raws[n] = {arm: {pid: dict(v) for pid, v in d.items()} for arm, d in values.items()}
    if raw:
        return out, counts, raws, dict(fold_of)
    return out, counts
