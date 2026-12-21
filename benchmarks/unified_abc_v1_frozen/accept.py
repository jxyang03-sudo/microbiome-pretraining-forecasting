"""Acceptance of the actual inputs (design v1.5, section 12.1).

The expected tensors are rebuilt from the raw compositions of the cohort, not from the plan's own encodings, and are
compared with the parts that the networks receive after grouping and trimming. Aggregates only; violations raise.
"""
from collections import Counter

import numpy as np

from . import cohorts as CO, core as K, models as M, pretrain as PT, tasks


# ------------------------------------------------------------------ identity
def near_duplicates(a, b, threshold):
    """Pairs (i, j) of rows with L1 distance below the threshold."""
    a, b, out = np.asarray(a, np.float32), np.asarray(b, np.float32), []
    for s in range(0, len(a), 16):
        d = np.abs(a[s:s + 16, None, :] - b[None, :, :]).sum(-1)
        out += [(s + int(i), int(j)) for i, j in np.argwhere(d < threshold)]
    return out


def identity(cohort, accessions=None, threshold=0.01, dominated=0.95, fine=None):
    """accessions: {person: set of run accessions} or None. fine(person, day) -> {feature: share} at a finer level.

    A near-identical pair (L1 < threshold) is taken as a possible shared sample unless one taxon makes up at least
    `dominated` of both samples (communities taken over by one taxon look alike in different people; listed, exactly
    equal ones separately). All other pairs, exactly equal or not, are judged at the finer level if there is one and are
    rejected otherwise. Shared run accessions are always rejected.
    """
    parts = {"training": cohort.train, "validation": cohort.val, "downstream": set(cohort.down)}
    names, out = list(parts), {n: len(p) for n, p in parts.items()}
    seg = [s for p in (*cohort.pool.values(), *cohort.down.values()) for s in p.segments]
    if len(seg) != len(set(seg)):
        raise ValueError("A segment belongs to two people")
    rows = {}
    for n, people in parts.items():
        x, who = [], []
        for k in sorted(people):
            for d, v in (cohort.pool.get(k) or cohort.down[k]).segments.values():
                x.append(v)
                who += [(k, int(t)) for t in d]
        rows[n] = np.concatenate(x), who
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if parts[a] & parts[b]:
                raise ValueError(f"{a} and {b} share people")
            listed = resolved = single = 0
            for x, y in near_duplicates(rows[a][0], rows[b][0], threshold):
                p, q = rows[a][0][x], rows[b][0][y]
                if min(p.max(), q.max()) >= dominated:
                    listed += 1
                    single += int(np.array_equal(p, q))
                    continue
                if fine is None or l1(fine(*rows[a][1][x]), fine(*rows[b][1][y])) < threshold:
                    raise ValueError(f"{a} and {b} share near-identical samples")
                resolved += 1
            out[f"{a}/{b} near-identical pairs dominated by one taxon (listed only)"] = listed
            out[f"{a}/{b} near-identical pairs told apart at the finer level"] = resolved
            out[f"{a}/{b} of which exactly equal profiles (listed only)"] = single
            if accessions:
                acc = lambda n: {r for k in parts[n] for r in accessions.get(k, ())}  # noqa: E731
                if acc(a) & acc(b):
                    raise ValueError(f"{a} and {b} share run accessions")
    if accessions is not None:
        for n in names:
            missing = [k for k in parts[n] if not accessions.get(k)]
            out[f"{n} people without run accession"] = len(missing)
            out[f"{n} sources without run accession"] = sorted({(cohort.pool.get(k) or cohort.down[k]).source for k in missing})
    return out


def l1(p, q):
    return sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


# ------------------------------------------------------------------ independent expectation
class Truth:
    """Standardised CLR, days and model time of every segment, recomputed from the raw compositions."""

    def __init__(self, cohort, space):
        self.cohort, self.p = cohort, cohort.params
        self.rows, self.owner = {}, {}
        for p in cohort.pool.values():
            for s, (d, x) in p.segments.items():
                y = np.asarray(x, float) @ space.M
                y = y / y.sum(1, keepdims=True)
                c = np.log(y + space.eps)
                z = ((c - c.mean(1, keepdims=True)) - space.mean) / space.sd
                self.rows[s], self.owner[s] = (np.asarray(d, int), z.astype(np.float32)), p.key

    def time(self, days):
        return ((np.asarray(days, float) + self.p.offset) / self.p.denominator * 60.0).astype(np.float32)


def parts_of(batch):
    """The trimmed parts exactly as `train_step` feeds them, mapped back to batch positions."""
    seen = []
    for part, idx in tasks.uniform_parts(batch, PT.MICRO):
        if not bool(part["visit_mask"].all()):
            raise ValueError("A part contains padding")
        for j, i in enumerate(idx):
            seen.append(i)
            yield i, part, j
    if sorted(seen) != list(range(len(batch["pids"]))):
        raise ValueError("The parts do not cover the batch exactly once")


def expect_p1(truth, batch, rows, context):
    """rows: [(person, segment, target index, columns)]; context(segment, target) -> visible visit indices."""
    for i, part, j in parts_of(batch):
        k, s, t, cols = rows[i]
        d, z = truth.rows[s]
        if truth.owner[s] != k:
            raise ValueError("A segment is attributed to another person")
        vis = list(context(s, t))
        pos = vis.index(t)
        values, mask, target = z[vis].copy(), np.zeros((len(vis), z.shape[1]), np.float32), z[vis]
        mask[pos, cols] = 1
        values[pos, cols] = 0
        got = {n: part[n][j].numpy() for n in ("values", "cell_mask", "target_mask", "targets", "times")}
        if got["values"].shape != values.shape:
            raise ValueError("The number of visible visits differs from the arm's view")
        if not (np.array_equal(got["target_mask"], mask) and np.array_equal(got["cell_mask"], 1 - mask)):
            raise ValueError("Masked or visible cells differ from the declared view")
        if not (np.allclose(got["values"], values, atol=1e-4) and np.allclose(got["targets"], target, atol=1e-4)):
            raise ValueError("Abundances differ from the person's samples")
        if not np.allclose(got["times"], truth.time(d[vis]), atol=1e-4):
            raise ValueError("Times differ from the person's sampling days")
        if not bool(part["visit_mask"][j].all()) or int(mask.sum()) < 2 or int(mask.sum()) >= mask.shape[1]:
            raise ValueError("Invalid mask")


def expect_p2(truth, batch, rows):
    """rows: [(person, segment, target, cut)]."""
    lo, hi = truth.p.b_window
    for i, part, j in parts_of(batch):
        k, s, t, cut = rows[i]
        d, z = truth.rows[s]
        if truth.owner[s] != k or not lo <= d[t] - d[cut] <= hi or cut < 1:
            raise ValueError("B: history, cut or gap outside the frozen rule")
        got = {n: part[n][j].numpy() for n in ("values", "cell_mask", "times", "q_times", "targets")}
        if got["values"].shape != (cut + 1, z.shape[1]) or got["targets"].shape != (1, z.shape[1]):
            raise ValueError("B: the history or the query has the wrong length")
        if not np.allclose(got["values"], z[:cut + 1], atol=1e-4) or not np.all(got["cell_mask"] == 1):
            raise ValueError("B: the history differs from the person's samples")
        if not np.allclose(got["targets"][0], z[t], atol=1e-4) or not bool(part["q_mask"][j].all()):
            raise ValueError("B: the target differs from the person's sample")
        if not np.allclose(got["times"], truth.time(d[:cut + 1]), atol=1e-4) or not np.allclose(got["q_times"], truth.time(d[t:t + 1]), atol=1e-4):
            raise ValueError("B: times differ from the person's sampling days")


def step_check(truth, plan, step, lists=None):
    """Check one update; returns per arm the (person, segment, target) triples."""
    batches, ids, audits = plan.step(step)
    used = [[(a[0], a[1], int(a[2])) for a in audit] for audit in audits]
    for u, b in zip(used, batches):
        if len({k for k, _, _ in u}) != len(u) or not 0 < len(u) <= K.TARGETS or len(b["pids"]) != len(u):
            raise ValueError("A person appears twice in one update, or the batch size is wrong")
    if len(used[0]) != len(used[1]):
        raise ValueError("The arms use different batch sizes")
    everything = lambda s, t: range(len(truth.rows[s][0]))  # noqa: E731
    alone = lambda s, t: [t]  # noqa: E731
    if plan.comparison == "B":
        if audits[0] != audits[1]:
            raise ValueError("B: the arms follow different schedules")
        expect_p2(truth, batches[0], [(k, s, t, c) for k, s, t, c, _ in audits[0]])
        expect_p1(truth, batches[1], [(k, s, t, cols) for k, s, t, _, cols in audits[1]], everything)
        return used
    rows = [[(k, s, t, cols) for k, s, t, cols in a] for a in audits]
    if len({len(c) for r in rows for *_, c in r}) != 1:
        raise ValueError("Masked cell counts differ")
    if plan.comparison == "A":
        if audits[0] != audits[1]:
            raise ValueError("A: the arms follow different schedules")
        expect_p1(truth, batches[0], rows[0], everything)
    else:
        linked, single = lists
        for k, s, t, _ in rows[0]:
            if k not in linked or linked[k][0] != s or t not in linked[k][1]:
                raise ValueError("C: a linked target is not in the frozen list")
        for k, s, t, _ in rows[1]:
            if single.get(k) != (s, t):
                raise ValueError("C: a single target is not in the frozen list")
        chosen = {s: v for s, v in linked.values()}
        expect_p1(truth, batches[0], rows[0], lambda s, t: chosen[s])
    expect_p1(truth, batches[1], rows[1], alone)
    return used


def cells(truth, plan, used):
    """Source x week composition of targets, from the raw days."""
    p, pool = truth.p, truth.cohort.pool
    bins = p.week_bins
    week = (lambda d: int(np.searchsorted(bins, d, side="right") - 1)) if bins else (lambda d: int(d) // 7)
    return Counter((pool[k].source, week(truth.rows[s][0][t])) for k, s, t in used)


def schedule(cohort, space, enc, comparison, repeat, variant="main", passes=300, lists=None):
    """Check every batch of the first `passes` passes and the exact coverage of each pass."""
    train, _ = PT.people_for(cohort, variant)
    if variant == "nonewborn" and any(cohort.pool[k].newborn for k in train):
        raise ValueError("A newborn is in the sensitivity analysis")
    truth = Truth(cohort, space)
    pair = lists[K.SEEDS[repeat]] if lists else None
    plan = tasks.Plan(comparison, cohort, enc, train, K.SEEDS[repeat], pair)
    for number in range(passes):
        got = [Counter(), Counter()]
        for s in range(plan.S):
            used = step_check(truth, plan, number * plan.S + s + 1, pair)
            for a in (0, 1):
                if any(k not in train for k, _, _ in used[a]):
                    raise ValueError("A person outside pretraining training was used")
                got[a].update([u[0] for u in used[a]] if comparison == "B" else used[a])
        for a in (0, 1):
            if len(got[a]) != plan.full[a] or set(got[a].values()) != {1}:
                raise ValueError("A pass does not use every target exactly once")
        if comparison == "C" and (cells(truth, plan, got[0]) != cells(truth, plan, got[1]) or sum(got[0].values()) != 716
                                  and passes == 300):
            raise ValueError("C: the arms differ in source x week composition")
    out = {"S": plan.S, "targets per pass": plan.full, "updates checked": passes * plan.S}
    if comparison == "C":
        linked, single = pair
        days = lambda v: [truth.rows[s][0][i] for s, i in v]  # noqa: E731
        a = np.sort(days([(s, i) for s, v in linked.values() for i in v]))
        b = np.sort(days(list(single.values())))
        span = [truth.rows[s][0][v[-1]] - truth.rows[s][0][v[0]] for s, v in linked.values()]
        out.update({"people in both arms": len(set(linked) & set(single)), "four-visit span days 10/50/90": np.quantile(span, [.1, .5, .9]).tolist(),
                    "mean |sorted day difference|": float(np.mean(np.abs(a - b))), "max |sorted day difference|": int(np.max(np.abs(a - b))),
                    "newborns linked/single": [sum(cohort.pool[k].newborn for k in x) for x in (linked, single)],
                    "sources linked": dict(Counter(cohort.pool[k].source for k in linked))})
    return out


def panel_check(cohort, space, enc, comparison, variant="main"):
    _, val = PT.people_for(cohort, variant)
    panel, again = (tasks.Panel(comparison, cohort, enc, val) for _ in range(2))
    if panel.audit != again.audit or abs(panel.weights.sum() - 1) > 1e-9:
        raise ValueError("The validation panel is not frozen or its weights do not sum to one")
    half = len(panel.audit) // tasks.PANELS
    for i in range(half):
        a, b = panel.audit[i], panel.audit[i + half]
        if a[:4] != b[:4] or a[4] == b[4]:
            raise ValueError("The two panels must share targets and use different masks")
    check_panel_tensors(Truth(cohort, space), panel, val)
    return {"people": panel.people, "targets": panel.targets, "sources": len(panel.sources), "sha256": K.digest(panel.audit)}


def check_panel_tensors(truth, panel, val):
    chosen = {}
    for k, s, t, _, _ in panel.audit:
        chosen.setdefault(s, set()).add(t)
        if k not in val or truth.owner[s] != k:
            raise ValueError("A person outside pretraining validation is in the panel")
    everything = lambda s, t: range(len(truth.rows[s][0]))  # noqa: E731
    sub = lambda s, t: sorted(chosen[s])  # noqa: E731
    for arm in (0, 1):
        covered = []
        for idx, batch in panel.batches(arm, PT.VAL_MICRO):
            covered += idx
            rows = [panel.audit[i] for i in idx]
            if tasks.is_p2(panel.comparison, arm):
                expect_p2(truth, batch, [(k, s, t, c) for k, s, t, c, _ in rows])
            else:
                view = (lambda s, t: [t]) if arm == 1 and panel.comparison != "B" else (sub if panel.comparison == "C" else everything)
                expect_p1(truth, batch, [(k, s, t, cols) for k, s, t, _, cols in rows], view)
        if sorted(covered) != list(range(len(panel.audit))):
            raise ValueError("The panel batches do not cover the panel exactly once")


# ------------------------------------------------------------------ rosters and targets
def sheet(cohort, space, r, f):
    """Expected archive of one fold from the raw inputs: (target digest, true CLR, history CLR). See downstream.archive."""
    people = cohort.roster(r, f)[2]
    (h0, h1), (t0, t1) = cohort.params.history, cohort.params.target
    cols, truth, past = [[] for _ in range(5)], [], []
    for i, k in enumerate(people):
        (days, x), = cohort.down[k].segments.values()
        y = np.asarray(x, float) @ space.M
        c = np.log(y / y.sum(1, keepdims=True) + space.eps)
        c = c - c.mean(1, keepdims=True)
        for v, d in enumerate(int(d) for d in days):
            if h0 <= d <= h1:
                cols[3].append(i), cols[4].append(d), past.append(c[v])
            if t0 <= d <= t1:
                cols[0].append(i), cols[1].append(d), cols[2].append(v), truth.append(c[v])
    n, width = len(truth), len(space.names)
    return K.digest([list(people), *cols, list(space.names), n * width, [n, width], space.digest()]), np.array(truth), np.array(past)


def rosters(cohort, space):
    out, frozen, tests, targets, fits = [], {}, {}, {}, {}
    for r in range(3):
        for f in range(5):
            val, train, test = cohort.roster(r, f)
            top = max(cohort.params.levels)
            if len(val) != cohort.params.nval or len(train) < top or set(val) & set(train) or (set(val) | set(train)) & set(test):
                raise ValueError("Downstream roster violates the design")
            mix = lambda ids: dict(sorted(Counter(cohort.down[k].stratum for k in ids).items()))  # noqa: E731
            out.append({"r": r, "f": f, "training": len(train), "test": len(test), "validation strata": mix(val),
                        "level strata": {n: mix(train[:n]) for n in cohort.params.levels}})
            frozen[f"{r}{f}"] = K.digest([sorted(val), train, sorted(test), space.digest()])      # = Fold.fingerprint
            tests[f"{r}{f}"] = K.digest(sorted(test))
            targets[f"{r}{f}"] = sheet(cohort, space, r, f)[0]
            fits[f"{r}{f}"] = {"validation": K.digest(sorted(val)), **{str(n): K.digest(train[:n]) for n in cohort.params.levels}}
    return {"eligible": len(cohort.eligible()), "folds": out, "fingerprint": frozen, "test": tests, "targets": targets, "fits": fits}


def full(cohort, space, enc, passes=300, accessions=None, fine=None):
    out = {"derived": cohort.check_derived(), "identity": identity(cohort, accessions, fine=fine), "rosters": rosters(cohort, space),
           "features": space.width, "transform": space.digest()}
    lists, quota = tasks.c_lists(cohort, cohort.train)
    out["C quota"] = {s: n for s, n in quota.items() if n}
    out["C lists"] = {str(s): K.digest([sorted(a.items()), sorted(b.items())]) for s, (a, b) in lists.items()}
    for c in K.COMPARISONS:
        out[f"panel {c}"] = panel_check(cohort, space, enc, c)
        for repeat in range(3):
            out[f"schedule {c} {repeat}"] = schedule(cohort, space, enc, c, repeat, passes=passes, lists=lists if c == "C" else None)
    if cohort.params.name == "HMP2":
        for c in "AB":
            out[f"panel {c} nonewborn"] = panel_check(cohort, space, enc, c, "nonewborn")
            for repeat in range(3):
                out[f"schedule {c} nonewborn {repeat}"] = schedule(cohort, space, enc, c, repeat, "nonewborn", passes=passes)
    out["parameters"] = {m: M.parameter_counts(M.make(m, space.width, M.pretrain_seeds(m, 0), CO.patch_width(cohort.params)))
                         for m in M.MODELS}
    return out
