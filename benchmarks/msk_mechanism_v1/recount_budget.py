"""Read-only sampling-budget feasibility audit. Emit aggregate JSON to stdout."""
import argparse
from collections import Counter, defaultdict, deque
import json
from pathlib import Path

import numpy as np

from . import design as D

WEEK_BINS = (-30, -28, *range(-21, 85, 7), 85)
BOTTLENECK = (1, 4, 20)


def match_block(demand, choices, owner, slots):
    """Augment four slots, rolling back the entire block if it cannot be matched."""
    owner, slots = owner.copy(), slots.copy()
    for label in demand:
        start = len(slots)
        slots.append([label, None])
        queue, seen, via, searched = deque([start]), {start}, {}, set()
        while queue:
            slot = queue.popleft()
            bin_id = slots[slot][0]
            if bin_id in searched:
                continue
            searched.add(bin_id)
            for patient in choices[bin_id]:
                old = owner.get(patient)
                if old is None:
                    while True:
                        owner[patient] = slot
                        slots[slot] = [slots[slot][0], patient]
                        if slot == start:
                            break
                        slot, patient = via[slot]
                    queue.clear()
                    break
                if old not in seen:
                    seen.add(old)
                    via[old] = slot, patient
                    queue.append(old)
        if slots[start][1] is None:
            return None
    return owner, slots


def by_source(raw, source, seed, bins):
    rng = np.random.default_rng(seed)
    result = {}
    for origin in ("A", "B"):
        ids = sorted(p for p in raw if source[p] == origin)
        options = defaultdict(dict)
        for p in ids:
            for day, _ in raw[p]:
                label = int(np.searchsorted(bins, day, side="right") - 1)
                options[label].setdefault(p, []).append(day)
        choices = {b: rng.permutation(sorted(values)).tolist() for b, values in options.items()}
        candidates, linked, linked_rows, owner, slots = 0, [], [], {}, []
        for p in rng.permutation(ids).tolist():
            indices = D.four(raw[p], rng)
            if indices is None:
                continue
            candidates += 1
            if len(slots) + 4 > len(ids):
                continue
            days = [raw[p][i][0] for i in indices]
            labels = [int(np.searchsorted(bins, day, side="right") - 1) for day in days]
            match = match_block(labels, choices, owner, slots)
            if match is not None:
                owner, slots = match
                linked.append(days)
                linked_rows.append((p, indices))
        single = [int(rng.choice(options[label][p])) for label, p in slots]
        single_rows = [(p, [next(i for i, (day, _) in enumerate(raw[p]) if day == selected)])
                       for (_, p), selected in zip(slots, single, strict=True)]
        result[origin] = {"available": len(ids), "candidates": candidates, "linked": linked, "single": single,
                          "linked_rows": linked_rows, "single_rows": single_rows}
    return result


def quotas(groups, blocks, auxiliary_only):
    ca, cb = (len(groups[g]["linked"]) for g in ("A", "B"))
    if auxiliary_only:
        if blocks > cb:
            raise ValueError("Insufficient auxiliary capacity")
        return 0, blocks
    lower, upper = max(0, blocks - cb), min(ca, blocks)
    if lower > upper:
        raise ValueError("Insufficient matched capacity")
    a, b = (groups[g]["available"] for g in ("A", "B"))
    q = min(upper, max(lower, round(blocks * a / (a + b))))
    return q, blocks - q


def summary(groups, blocks, auxiliary_only, bins):
    counts = quotas(groups, blocks, auxiliary_only)
    linked, single, joint = [], [], {}
    for source, count in zip(("A", "B"), counts, strict=True):
        a = [d for visits in groups[source]["linked"][:count] for d in visits]
        b = groups[source]["single"][:4 * count]
        def histogram(days):
            return Counter(int(np.searchsorted(bins, d, side="right") - 1) for d in days)
        if histogram(a) != histogram(b):
            raise ValueError("Unequal time-bin counts")
        joint[source] = dict(histogram(a))
        linked.extend(a)
        single.extend(b)
    if not linked:
        return {"K": 0}

    def stats(days):
        return {"min": min(days), "q1_median_q3": np.quantile(days, [.25, .5, .75]).tolist(), "max": max(days)}

    return {"K": 4 * blocks, "source_visits": dict(zip(("A", "B"), (4 * c for c in counts))),
            "joint_counts": joint, "linked": stats(linked), "single": stats(single),
            "mean_absolute_sorted_day_difference": float(np.mean(np.abs(np.sort(linked) - np.sort(single)))),
            "max_absolute_sorted_day_difference": int(np.max(np.abs(np.sort(linked) - np.sort(single))))}


def recount(cells):
    output = {}
    for name, bins in (("weekly", WEEK_BINS), ("original_bins", D.DAY_BINS)):
        all_rows = {}
        for key, (raw, source) in cells.items():
            for seed in D.SEEDS:
                all_rows[f"{key}:{seed}"] = by_source(raw, source, seed, bins)
        schemes = {}
        for mode in ("quota", "auxiliary_only"):
            aux = mode == "auxiliary_only"
            origins = ("B",) if aux else ("A", "B")
            capacity = {key: sum(len(row[g]["linked"]) for g in origins) for key, row in all_rows.items()}
            common = min(capacity.values())
            rows = {key: summary(group, common, aux, bins) for key, group in all_rows.items()}
            worst = max(rows, key=lambda k: rows[k].get("mean_absolute_sorted_day_difference", 0))
            schemes[mode] = {"common_K": 4 * common, "range_K": [4 * common, 4 * max(capacity.values())],
                             "limiting": [k for k, v in capacity.items() if v == common],
                             "worst_time_match": worst, "rows": rows}
        output[name] = {"bins": bins, "schemes": schemes}
    return output


def auxiliary_weekly_budget(raw, source, seed, k=None):
    # Keep both source streams in the same order used by the approved recount.
    groups = by_source(raw, source, seed, WEEK_BINS)
    auxiliary = groups["B"]
    ceiling = 4 * len(auxiliary["linked_rows"])
    k = ceiling if k is None else k
    if not 0 < k <= ceiling or k % 4:
        raise ValueError("No feasible auxiliary-only weekly match at the requested K")
    report = summary(groups, k // 4, True, WEEK_BINS)
    report.update(upper=ceiling, four_visit_candidates=auxiliary["candidates"],
                  bins=WEEK_BINS, policy="auxiliary_only_weekly")
    return dict(auxiliary["linked_rows"][:k // 4]), dict(auxiliary["single_rows"][:k]), report


def main():
    from . import run as R

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--msk", type=Path, required=True)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    raw, _, _ = D.read_all(args.msk)
    dev, aux = D.separate(raw)
    if (len(dev), len(aux)) != (423, 806):
        raise ValueError("Unexpected MSK cohort size")
    cells = {}
    keys = tuple(dict.fromkeys(job[:3] for job in R.JOBS)) if args.all else (BOTTLENECK,)
    for r, f, n in keys:
        _, _, _, training, _, source = R.setup(dev, aux, r, f, n)
        cells[f"{r}:{f}:{n}"] = training, source
    print(json.dumps(recount(cells), allow_nan=False))


if __name__ == "__main__":
    main()
