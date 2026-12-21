"""Patient-disjoint planning and matched sampling."""
from collections import Counter, defaultdict, deque
import hashlib
import json

import numpy as np

from benchmarks.hmp2_pretrain_v1_batch2.run import bind
from benchmarks.msk_validation_v1 import data as D, run as R

SEEDS = (2026112511, 2026112512, 2026112513)
MIN_GAP = 3
GAPS = ((1, 7), (8, 28), (29, 56))
DAY_BINS = (-30, -14, 0, 7, 14, 21, 29, 43, 57, 85)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def all_visits(dates, counts):
    # The locked assembler averages normalized profiles on each distinct day.
    # Give it one patient's actual rows at a time via an equivalent unfiltered aggregation.
    rows = defaultdict(lambda: defaultdict(list))
    for sid, (pid, day) in dates.items():
        composition = counts.get(sid, {})
        total = sum(composition.values())
        if total > 0:
            rows["MSK|" + pid][day].append({g: v / total for g, v in composition.items()})
    output = {}
    for pid, days in sorted(rows.items()):
        output[pid] = []
        for day, samples in sorted(days.items()):
            avg = defaultdict(float)
            for sample in samples:
                for genus, value in sample.items():
                    avg[genus] += value / len(samples)
            output[pid].append((day, dict(avg)))
    return output


read_all = bind(D.read_msk, make_cohort=all_visits)


def days(sequence):
    return [day for day, _ in sequence]


def separate(raw):
    valid = {p for p, seq in raw.items() if sum(d <= 28 for d in days(seq)) >= 2
             and any(d > 28 for d in days(seq))}
    return ({p: raw[p] for p in sorted(valid)}, {p: raw[p] for p in raw if p not in valid})


def pool(aux, dev, inner, early, test, r, f, n):
    if set(aux) & set(dev) or set(inner) & (set(early) | set(test)):
        raise ValueError("Pool or downstream partition overlap")
    if len(inner) != 4 * n // 5 or len(early) != n - len(inner):
        raise ValueError("Unexpected downstream split size")
    candidates = aux | {p: dev[p] for p in inner}
    source = {p: ("A" if p in dev else "B") for p in candidates}
    eligible = set().union(*pair_index(candidates))
    rng = np.random.default_rng([2026112510, r, f, n])
    for _ in range(128):
        val = set()
        for label in ("A", "B"):
            ids = sorted(p for p in eligible if source[p] == label)
            nominal = round(sum(s == label for s in source.values()) * .1)
            val.update(rng.permutation(ids)[:nominal].tolist())
        training = {p: seq for p, seq in candidates.items() if p not in val}
        validation = {p: candidates[p] for p in sorted(val)}
        if all(all(pair_index(part)) for part in (training, validation)):
            return training, validation, source
    raise ValueError("No fixed validation split with all P2 gap strata in both partitions")


def four(sequence, rng):
    times = days(sequence)
    selected = []
    available = list(range(len(times)))
    while available and len(selected) < 4:
        need = 4 - len(selected)
        feasible = []
        for idx in available:
            last, count = times[idx], 1
            for d in times[idx + 1:]:
                if d >= last + MIN_GAP:
                    last, count = d, count + 1
            if count >= need:
                feasible.append(idx)
        if not feasible:
            return None
        idx = int(rng.choice(feasible))
        selected.append(idx)
        available = [j for j in available if times[j] >= times[idx] + MIN_GAP]
    return selected if len(selected) == 4 else None


def stratum(p, i, raw, source):
    day = raw[p][i][0]
    return source[p], int(np.searchsorted(DAY_BINS, day, side="right") - 1)


def match_single(raw, source, demand, rng):
    options = defaultdict(dict)
    for p in sorted(raw):
        for i in rng.permutation(len(raw[p])):
            options[stratum(p, i, raw, source)].setdefault(p, int(i))
    slots = [key for key in sorted(demand) for _ in range(demand[key])]
    choices = {key: rng.permutation(sorted(options[key])).tolist() for key in demand}
    owner, assigned = {}, {}
    for start in range(len(slots)):
        queue, seen, via = deque([start]), {start}, {}
        while queue:
            slot = queue.popleft()
            for p in choices[slots[slot]]:
                previous = owner.get(p)
                if previous is None:
                    while True:
                        owner[p], assigned[slot] = slot, p
                        if slot == start:
                            break
                        slot, p = via[slot]
                    queue.clear()
                    break
                if previous not in seen:
                    seen.add(previous)
                    via[previous] = slot, p
                    queue.append(previous)
        if start not in assigned:
            return None
    return {p: [options[slots[slot]][p]] for slot, p in assigned.items()}


def budget(raw, source, seed, k=None):
    rng = np.random.default_rng(seed)
    order = rng.permutation(sorted(raw))
    longitudinal = {p: indices for p in order if (indices := four(raw[p], rng)) is not None}
    upper = 4 * min(len(raw) // 4, len(longitudinal))
    sizes = range(upper, 0, -4) if k is None else (k,)
    for size in sizes:
        if not 0 < size <= upper or size % 4:
            continue
        linked = dict(list(longitudinal.items())[:size // 4])
        demand = Counter(stratum(p, i, raw, source) for p, indices in linked.items() for i in indices)
        single = match_single(raw, source, demand, np.random.default_rng(seed))
        if single is not None:
            return linked, single, {"K": size, "four_visit_candidates": len(longitudinal), "upper": upper,
                                    "joint_counts": {f"{s}:{b}": n for (s, b), n in sorted(demand.items())},
                                    "intervals_days": dict(Counter(raw[p][j][0] - raw[p][i][0]
                                        for p, indices in linked.items() for i, j in zip(indices, indices[1:])))}
    raise ValueError("No exact source-by-time match for C at the requested budget")


def pair_index(raw):
    strata = tuple(defaultdict(list) for _ in GAPS)
    for p, seq in raw.items():
        t = days(seq)
        for cut, day in enumerate(t):
            history = tuple(i for i in range(cut + 1) if day - t[i] <= 58)
            if len(history) < 2:
                continue
            for target in range(cut + 1, len(t)):
                gap = t[target] - day
                for slot, (lo, hi) in zip(strata, GAPS):
                    if lo <= gap <= hi:
                        slot[p].append((history, target))
                        break
    return strata


def pair_counts(index, source):
    return {f"{lo}-{hi}": {label: {"patients": sum(source[p] == label for p in slot),
                                  "pairs": sum(len(pairs) for p, pairs in slot.items() if source[p] == label)}
                           for label in ("A", "B")}
            for (lo, hi), slot in zip(GAPS, index)}


def model_space(training):
    genera = sorted({g for seq in training.values() for _, row in seq for g in row})
    index = {g: i for i, g in enumerate(genera)}
    sequences = []
    for p, seq in training.items():
        values = np.zeros((len(seq), len(genera)))
        for i, (_, row) in enumerate(seq):
            for g, value in row.items():
                values[i, index[g]] = value
        sequences.append({"Y": values, "subject": p})
    return D.GenusSpace().fit_external({"genera": genera, "sequences": sequences})
