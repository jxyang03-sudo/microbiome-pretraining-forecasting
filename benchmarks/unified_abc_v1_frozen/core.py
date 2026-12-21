"""Cohort-independent rules of the unified A/B/C design (design v1.5). Pure functions, no I/O."""
from collections import Counter
import hashlib
import json

import numpy as np

SEEDS = (2026112511, 2026112512, 2026112513)   # sampling seeds of the three paired repeats
TARGETS, MASK, BLOCKS, MIN_GAP = 16, 0.15, 179, 3
COMPARISONS = {"A": ("linked", "single"), "B": ("P2", "P1"), "C": ("linked", "single")}  # (arm 1, arm 2)


def rnd(x):
    return int(np.floor(x + 0.5))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prefix(ids, stratum, rng):
    """Complete nested order: one per stratum first, then always the largest cumulative quota deficit.

    Ties (in share or deficit) go to the stratum whose name sorts last.
    """
    pools = {}
    for s in sorted({stratum[p] for p in ids}):
        m = sorted(p for p in ids if stratum[p] == s)
        pools[s] = [m[j] for j in rng.permutation(len(m))]
    share = {s: len(v) / len(ids) for s, v in pools.items()}
    taken, out = Counter(), []
    while len(out) < len(ids):
        open_ = [s for s in pools if taken[s] < len(pools[s])]
        new = [s for s in open_ if not taken[s]]
        if new:
            s = max(new, key=lambda k: (share[k], k))
        else:
            s = max(open_, key=lambda k: (share[k] * (len(out) + 1) - taken[k], k))
        out.append(pools[s][taken[s]])
        taken[s] += 1
    return out


def roster(eligible, test, stratum, r, f, nval, largest):
    """Downstream roster of one outer fold: (validation, ordered training list)."""
    pool = sorted(set(eligible) - set(test))
    full = prefix(pool, stratum, np.random.default_rng([2026112920, r, f]))
    val, rest = full[:nval], full[nval:]
    train = prefix(rest, stratum, np.random.default_rng([2026112921, r, f]))
    if len(train) < largest:
        raise ValueError("Too few eligible training patients for the largest label level")
    return val, train


def holdout(sources, fraction):
    """sources: {person: source} -> set of pretraining-validation people (a fixed fraction per source)."""
    rng, out = np.random.default_rng([20261129, rnd(100 * fraction)]), set()
    for s in sorted(set(sources.values())):
        ids = sorted(p for p in sources if sources[p] == s)
        out |= {ids[j] for j in rng.permutation(len(ids))[:rnd(fraction * len(ids))]}
    return out


def weighted_quantile(values, weights, q):
    o = np.argsort(values, kind="stable")
    c = np.cumsum(np.asarray(weights, float)[o])
    return float(np.asarray(values, float)[o][np.searchsorted(c, q * c[-1] - 1e-12)])


def gap_window(rows):
    """rows: [(last history day, [target days])] -> closed integer window of the patient-equal 10-90% gaps."""
    v, w = [], []
    for last, targets in rows:
        v += [t - last for t in targets]
        w += [1 / len(targets)] * len(targets)
    return int(np.floor(weighted_quantile(v, w, .1))), int(np.ceil(weighted_quantile(v, w, .9)))


def pairs(days, window):
    """{target index: [cut indices]}: at least two history days up to the cut, gap inside the closed window."""
    lo, hi = window
    out = {}
    for j in range(len(days)):
        cuts = [k for k in range(1, j) if lo <= days[j] - days[k] <= hi]
        if cuts:
            out[j] = cuts
    return out


def quotas(total, weight, cap):
    """Capacity-limited largest remainder allocation; raises if the capacity is insufficient."""
    if sum(cap.values()) < total:
        raise ValueError("Insufficient capacity for C")
    q, open_, left = dict.fromkeys(cap, 0), {s for s in cap if cap[s] > 0}, total
    while open_:
        tw = sum(weight[s] for s in open_)
        over = {s for s in open_ if left * weight[s] / tw >= cap[s]}
        if not over:
            break
        for s in over:
            q[s] = cap[s]
        left -= sum(cap[s] for s in over)
        open_ -= over
    if open_:
        tw = sum(weight[s] for s in open_)
        exact = {s: left * weight[s] / tw for s in open_}
        for s in open_:
            q[s] = int(np.floor(exact[s]))
        rest = left - sum(q[s] for s in open_)
        for s in sorted(open_, key=lambda k: (-(exact[k] - np.floor(exact[k])), k)):
            if rest and q[s] < cap[s]:
                q[s] += 1
                rest -= 1
        if rest:
            raise ValueError("Quota rounding left unassigned blocks")
    return q


def steps_per_pass(n):
    return -(-n // TARGETS)


def paired_blocks(first, second, rng):
    """Blocks of two different target lists with identical block sizes at every step of the pass."""
    a, b = blocks(first, rng), blocks(second, rng)
    if sorted(map(len, a)) != sorted(map(len, b)):
        raise ValueError("The arms need the same block sizes")
    waiting = {}
    for x in b:
        waiting.setdefault(len(x), []).append(x)
    return a, [waiting[len(x)].pop() for x in a]


def blocks(groups, rng):
    """Split every target of one pass into S blocks with at most one target per person and block.

    groups: {person: [targets]}. Block sizes differ by at most one and never exceed TARGETS.
    """
    n = sum(map(len, groups.values()))
    s = steps_per_pass(n)
    if not n or max(map(len, groups.values())) > s:
        raise ValueError("A person has more targets than the pass has steps")
    flat = []
    people = sorted(groups)
    for j in rng.permutation(len(people)):
        t = groups[people[j]]
        flat += [(people[j], t[k]) for k in rng.permutation(len(t))]
    out = [flat[b::s] for b in range(s)]
    return [out[b] for b in rng.permutation(s)]


def mask_columns(width, rng):
    if width < 3:
        raise ValueError("At least three features are required")
    count = min(width - 1, max(2, rnd(width * MASK)))
    return np.sort(rng.choice(width, count, replace=False))
