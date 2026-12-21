"""HallAB panel. No model fitting or patient files are needed for the date gate."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from submission.unified_abc_v1 import common as frozen

BUILT = Path("data/hmp2_extpretrain_v2_20261122/built.npz")
CACHE_SHA = "fc3174d1c90707cc6ede39f93290d73284b92e8339d029d86c01887b2a287354"
MANIFEST_SHA = "38209cb531b93119ef6559638974a2f6d36a5986b978a381a1bdca0fb2cd061b"
LEVELS = (8, 16, 32, 48, 64)
MODELS = ("M2", "TPG")
TAGS = {"Scratch": "Scratch", "Ah15": "A.P1.Ah15", "As15": "A.P1.As15",
        "P1h15": "B.P1.P1h15", "P2p": "B.P2.P2p"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(path, expected):
    require(sha(path) == expected, f"Digest mismatch: {Path(path).name}")
    return Path(path)


def read(path):
    def unique(items):
        out = dict(items)
        require(len(out) == len(items), "Duplicate JSON keys")
        return out
    obj = json.loads(Path(path).read_bytes(), object_pairs_hook=unique)
    json.dumps(obj, allow_nan=False)
    return obj


def write(path, obj):
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    with Path(path).open("x", encoding="utf-8", newline="\n") as f:
        f.write(data)


def distribution(values):
    if not len(values):
        return None
    return dict(zip(("min", "q25", "median", "q75", "max"),
                    np.percentile(values, [0, 25, 50, 75, 100]).tolist()))


def calendar(cache, expected_n=31):
    # Keep this function independent of the rest of the NPZ, including identifiers.
    K = frozen.module("core")
    weeks, off = cache["hallab_w"], cache["hallab_off"]
    require(weeks.ndim == 1 and np.isfinite(weeks).all() and (weeks >= 0).all()
            and off.shape == (expected_n + 1,) and off.dtype.kind in "iu"
            and off[0] == 0 and off[-1] == len(weeks) and (off[1:] > off[:-1]).all(), "Invalid date arrays")
    days, histories, targets, gaps, late = [], [], [], [], []
    counts = dict(eligible=0, history_only_insufficient=0, target_only_insufficient=0, both_insufficient=0)
    for a, b in zip(off, off[1:]):
        w = weeks[a:b]
        require(w[0] == 0 and (np.diff(w) >= 0).all(), "Expected sorted weeks starting at zero")
        raw = np.array([K.rnd(7 * v) for v in w], dtype=np.int64)
        days.append(raw)
        d = np.unique(raw)
        require(d[-1] <= 10**6, "Date outside frozen index range")
        h, t = d[d <= 56], d[d >= 57]
        key = (("eligible", "target_only_insufficient"), ("history_only_insufficient", "both_insufficient"))
        counts[key[int(len(h) < 2)][int(not len(t))]] += 1
        if len(h) >= 2 and len(t):
            histories.append(len(h))
            targets.append(len(t))
            gaps.append(int(t[0] - h[-1]))
            late.extend(t.tolist())
    return days, dict(candidates=expected_n, **counts, history_visits=distribution(histories),
                      target_visits=distribution(targets), total_history_visits=sum(histories),
                      total_target_visits=len(late),
                      gap_days=distribution(gaps), latest_target_day=max(late, default=None),
                      targets_after_420=sum(d > 420 for d in late),
                      merged_duplicate_dates=sum(len(d) - len(np.unique(d)) for d in days))


def dates():
    with np.load(checked(BUILT, CACHE_SHA), allow_pickle=False) as z:
        return calendar(z)[1]


def validate_space(space, species, expected_species, digest, dimensions=(1674, 261)):
    n, f = dimensions
    require(len(species) == len(set(species)) == n and list(species) == list(expected_species),
            "Input species or their order differ")
    require(space.n_people == 1536 and space.digest() == digest and len(set(space.names)) == len(space.names) == f
            and space.M.shape == (n, f) and np.isin(space.M, [0, 1]).all()
            and (space.M.sum(1) == 1).all() and (space.M.sum(0) > 0).all(), "Frozen feature map differs")
    require(space.mean.shape == space.sd.shape == (f,) and np.isfinite(space.mean).all()
            and np.isfinite(space.sd).all() and (space.sd > 0).all()
            and np.isfinite(space.eps) and space.eps > 0, "Invalid frozen constants")


def compositions(x):
    require(x.ndim == 2 and np.isfinite(x).all() and (x >= 0).all() and (x.sum(1) > 0).all(),
            "Invalid composition before merging")


class External:
    """No access to fitting, partition assignment or HMP2 patients."""
    def __init__(self, params, people):
        self.params, self.down = params, people

    def history_index(self, d):
        return frozen.module("cohorts").Cohort.history_index(self, d)

    def target_index(self, d):
        return frozen.module("cohorts").Cohort.target_index(self, d)


@dataclass
class Panel:
    people: tuple
    features: tuple
    rows: list
    inputs: dict
    truth: list
    days: list

    def histories(self, space):
        for r, d in zip(self.rows, self.days, strict=True):
            yield d[r["inp"]], space.to_clr(self.inputs[r["pid"]].Z[r["inp"]]), d[r["query"]]


def make_panel(cache, params, space, report, expected_n=31):
    C, DS = frozen.module("cohorts"), frozen.module("downstream")
    days, rec = calendar(cache, expected_n)
    require(rec == report and rec["eligible"] > 0, "Date gate inconsistent or empty")
    keys, x, off = cache["hallab_pid"].tolist(), cache["hallab_X"].astype(float), cache["hallab_off"]
    require(len(set(keys)) == len(keys) == expected_n and x.shape == (off[-1], len(space.M))
            and all(k.startswith("HallAB|") for k in keys), "Invalid HallAB panel")
    compositions(x)
    people = {}
    for i, k in enumerate(keys):
        d, z = C.merge_days(days[i], x[off[i]:off[i+1]])
        if (d <= 56).sum() >= 2 and (d > 56).any():
            people[k] = C.Person(k, "HallAB_2017", {k: (d, z)})
    ext = External(params, people)
    ids = tuple(sorted(people))
    rows = [DS.example(ext, k) for k in ids]
    enc = C.encode(ext, space, [people[k] for k in ids])
    truth, schedules = [], []
    for row in rows:
        k, h, q = row["pid"], row["inp"], row["query"]
        day = people[k].segments[k][0]
        require(np.array_equal(h, np.flatnonzero(day <= 56)) and np.array_equal(q, np.flatnonzero(day >= 57))
                and np.isfinite(enc[k].Z).all(), "Invalid history or query")
        truth.append(space.to_clr(enc[k].Z[q]))
        enc[k].Z[q] = 0  # The frozen collator can copy only placeholders into its targets field.
        schedules.append(day)
    require(len(ids) == rec["eligible"] and sum(map(len, truth)) == rec["total_target_visits"], "Panel mismatch")
    return Panel(ids, tuple(space.names), rows, enc, truth, schedules)


def score_archive(path, panel, space, predictions):
    """One archive per task. Score raw inverse-standardized output, then verify saved float32 values."""
    require(len(predictions) == len(panel.people), "Incomplete prediction batch")
    q = [d[r["query"]] for d, r in zip(panel.days, panel.rows, strict=True)]
    out = dict(people=np.asarray(panel.people), features=np.asarray(panel.features), day=np.concatenate(q),
               offsets=np.cumsum([0] + list(map(len, q))), truth=np.concatenate(panel.truth).astype("f4"))
    y = [space.to_clr(z) for z in predictions]
    require(all(t.shape == v.shape and np.isfinite(v).all() for t, v in zip(panel.truth, y, strict=True)),
            "Invalid forecast")
    out["pred"] = np.concatenate(y).astype("f4")
    with Path(path).open("xb") as fh:
        np.savez(fh, **out)
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(out) and all(np.array_equal(z[k], v) for k, v in out.items()), "Archive mismatch")
        se = ((z["pred"].astype(float) - z["truth"].astype(float)) ** 2).mean(1)
        stored = np.array([se[a:b].mean() for a, b in zip(out["offsets"], out["offsets"][1:])])
    direct = np.array([np.square(t - v).mean() for t, v in zip(panel.truth, y, strict=True)])
    require(np.isfinite(stored).all() and np.isfinite(direct).all()
            and (abs(stored-direct) <= 1e-5*np.maximum(1, direct)).all(), "Stored and direct scores differ")
    return stored
