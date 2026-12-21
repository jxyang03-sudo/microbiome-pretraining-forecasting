"""Paired pretraining schedules and frozen validation panels for A, B and C (design v1.5, sections 1-6).

A plan yields, for every update step, the paired batches of the two arms plus an audit record, as a pure function of
(people, sampling seed, step): resuming needs no sampler state. Arm order follows core.COMPARISONS.
"""
from collections import Counter

import numpy as np

from benchmarks.hmp2_pretrain_v1.data import Encoded
from benchmarks.hmp2_pretrain_v1 import training as T
from benchmarks.msk_mechanism_v1 import recount_budget as Q
from . import core as K

PANELS = 2


# ------------------------------------------------------------------ views
def p1_example(enc, sid, visits, target, cols, single):
    """P1 example masking `cols` of one target visit. The single view keeps the visit's own time coordinate."""
    e = enc[sid]
    if single:
        key = f"{sid}|visit:{target}"
        mask = np.zeros((1, e.Z.shape[1]), bool)
        mask[0, cols] = True
        return Encoded(key, e.weeks[target:target + 1], e.Z[target:target + 1]), \
            {"pid": key, "inp": np.array([0]), "target_mask": mask}
    if target not in visits:
        raise ValueError("The target visit is missing from its own context")
    mask = np.zeros_like(e.Z, dtype=bool)
    mask[target, cols] = True
    return e, {"pid": sid, "inp": np.array(sorted(visits)), "target_mask": mask}


def collate(items):
    """items: [(Encoded, example)] -> batch. Examples may repeat a sequence, so keys are made unique."""
    enc, examples = {}, []
    for i, (e, ex) in enumerate(items):
        key = f"{i}|{ex['pid']}"
        enc[key] = e
        examples.append(dict(ex, pid=key))
    return T.collate(examples, enc)


def p2_example(enc, sid, target, cut):
    return enc[sid], {"pid": sid, "inp": np.arange(cut + 1), "query": np.array([target])}


# ------------------------------------------------------------------ C sampling
def bins_for(params, rows):
    if params.week_bins is not None:
        return params.week_bins
    latest = max(d for part in rows.values() for v in part.values() for d in v)
    return tuple(range(0, latest + 14, 7))


def c_lists(cohort, people, seeds=K.SEEDS, total=K.BLOCKS):
    """{seed: (linked {person: (sid, visits)}, single {person: (sid, visit)})}; raises unless every list is exact."""
    longest, rows = {}, {}
    for k in sorted(people):
        p = cohort.pool[k]
        longest[k] = p.longest()
        rows.setdefault(p.source, {})[k] = [int(d) for d in p.segments[longest[k]][0]]
    bins = bins_for(cohort.params, rows)
    cell = lambda d: int(np.searchsorted(bins, d, side="right") - 1)  # noqa: E731
    groups = {(seed, s): Q.by_source({k: [(d, None) for d in v] for k, v in part.items()},
                                     dict.fromkeys(part, "B"), seed, bins)["B"]
              for seed in seeds for s, part in sorted(rows.items())}
    cap = {s: min(len(groups[seed, s]["linked_rows"]) for seed in seeds) for s in rows}
    q = K.quotas(total, {s: len(v) for s, v in rows.items()}, cap)
    out = {}
    for seed in seeds:
        linked, single = {}, {}
        for s in sorted(q):
            g = groups[seed, s]
            left, right = g["linked_rows"][:q[s]], g["single_rows"][:4 * q[s]]
            a = Counter(cell(rows[s][k][i]) for k, v in left for i in v)
            b = Counter(cell(rows[s][k][v[0]]) for k, v in right)
            if a != b or len(left) != q[s] or len(right) != 4 * q[s]:
                raise ValueError(f"C is not matched by source and week in {s}")
            for k, v in left:
                if len(v) != 4 or min(np.diff([rows[s][k][i] for i in v])) < K.MIN_GAP:
                    raise ValueError("A linked C person violates the four-visit rule")
                linked[k] = (longest[k], tuple(int(i) for i in v))
            for k, v in right:
                single[k] = (longest[k], int(v[0]))
        if len(linked) != total or len(single) != 4 * total:
            raise ValueError("C does not reach the fixed visit budget")
        out[seed] = linked, single
    return out, q


# ------------------------------------------------------------------ plans
class Plan:
    """people: training people of the comparison. enc: encodings of their segments. index: comparison number."""

    def __init__(self, comparison, cohort, enc, people, seed, c=None):
        self.comparison, self.cohort, self.enc, self.seed = comparison, cohort, enc, int(seed)
        self.width = next(iter(enc.values())).Z.shape[1]
        self.index = "ABC".index(comparison)
        pool = cohort.pool
        people = sorted(people)
        if comparison == "A":
            groups = {k: [(s, i) for s, (d, _) in sorted(pool[k].segments.items()) if len(d) >= 2 for i in range(len(d))]
                      for k in people}
            self.groups = [groups, groups]
            self.context = {s: tuple(range(len(d))) for k in people for s, (d, _) in pool[k].segments.items()}
        elif comparison == "B":
            self.cand = {}
            for k in people:
                c_ = {(s, j): cuts for s, (d, _) in sorted(pool[k].segments.items())
                      for j, cuts in K.pairs([int(x) for x in d], cohort.params.b_window).items()}
                if c_:
                    self.cand[k] = c_
            self.groups = [{k: [k] for k in self.cand}] * 2
            self.context = {s: tuple(range(len(d))) for k in self.cand for s, (d, _) in pool[k].segments.items()}
        else:
            linked, single = c
            self.groups = [{k: [(s, i) for i in v] for k, (s, v) in linked.items()},
                           {k: [(s, i)] for k, (s, i) in single.items()}]
            self.context = {s: v for s, v in linked.values()}
            self.single_context = {s: i for s, i in single.values()}
        sizes = [K.steps_per_pass(sum(map(len, g.values()))) for g in self.groups]
        self.S = max(sizes)
        if sizes[0] != sizes[1]:
            raise ValueError("The two arms need the same number of steps per pass")
        self.full = [len({t for g in (grp,) for v in g.values() for t in v}) for grp in self.groups]
        self._cache = (None, None)

    def _pass(self, number):
        if self._cache[0] != number:
            rng = np.random.default_rng([self.seed, self.index, number])
            if self.comparison == "C":
                pair = K.paired_blocks(*self.groups, rng)
            else:
                first = K.blocks(self.groups[0], rng)
                pair = first, first
            self._cache = (number, pair)
        return self._cache[1]

    def step(self, step):
        """(batches, targets, audit): batches and target ids per arm (arm 1 first)."""
        number, b = divmod(step - 1, self.S)
        first, second = (x[b] for x in self._pass(number))
        rng = np.random.default_rng([self.seed, self.index, 1000003, step])
        if self.comparison == "B":
            rows = []
            for k, _ in first:
                keys = sorted(self.cand[k])
                sid, j = keys[int(rng.integers(len(keys)))]
                cuts = self.cand[k][sid, j]
                rows.append((k, sid, j, cuts[int(rng.integers(len(cuts)))], K.mask_columns(self.width, rng)))
            p2 = collate([p2_example(self.enc, s, j, c) for _, s, j, c, _ in rows])
            p1 = collate([p1_example(self.enc, s, self.context[s], j, cols, False) for _, s, j, _, cols in rows])
            audit = [[k, s, int(j), int(c), cols.tolist()] for k, s, j, c, cols in rows]
            ids = [[k for k, *_ in rows]] * 2
            return (p2, p1), ids, (audit, audit)
        if self.comparison == "A":
            cols = [K.mask_columns(self.width, rng) for _ in first]
            rows = [(k, s, i, c) for (k, (s, i)), c in zip(first, cols, strict=True)]
            linked = collate([p1_example(self.enc, s, self.context[s], i, c, False) for _, s, i, c in rows])
            single = collate([p1_example(self.enc, s, None, i, c, True) for _, s, i, c in rows])
            audit = [[k, s, int(i), c.tolist()] for k, s, i, c in rows]
            ids = [[(s, i) for _, s, i, _ in rows]] * 2
            return (linked, single), ids, (audit, audit)
        out, ids, audits = [], [], []
        for arm, block in enumerate((first, second)):
            rows = [(k, s, i, K.mask_columns(self.width, rng)) for k, (s, i) in block]
            out.append(collate([p1_example(self.enc, s, self.context[s] if arm == 0 else None, i, c, arm == 1)
                                for _, s, i, c in rows]))
            ids.append([(s, i) for _, s, i, _ in rows])
            audits.append([[k, s, int(i), c.tolist()] for k, s, i, c in rows])
        return tuple(out), ids, tuple(audits)


def objective(net, batch, p2):
    """Per-example losses in the standardised CLR space."""
    if p2:
        m = batch["q_mask"].float().unsqueeze(-1)
        se = ((net.p2(batch) - batch["targets"]) ** 2 * m).sum((1, 2))
        return se / (m.sum((1, 2)) * batch["targets"].shape[-1])
    m = batch["target_mask"]
    return ((net.p1(batch) - batch["targets"]) ** 2 * m).sum((1, 2)) / m.sum((1, 2))


def uniform_parts(batch, size):
    """Parts of up to `size` examples with identical visit and query counts, hence without any padding.

    The frozen M2 encoder scales one attention term by the padded length, so padding by other patients would leak
    into a patient's output. Losses are per example, so regrouping does not change the batch loss.
    """
    visits = batch["visit_mask"].sum(1).tolist()
    queries = batch["q_mask"].sum(1).tolist() if "q_mask" in batch else [0] * len(visits)
    groups = {}
    for i, key in enumerate(zip(visits, queries)):
        groups.setdefault(key, []).append(i)
    for key in sorted(groups):
        for s in range(0, len(groups[key]), size):
            idx = groups[key][s:s + size]
            yield T.chunk(batch, idx), idx


def is_p2(comparison, arm):
    return K.COMPARISONS[comparison][arm] == "P2"


# ------------------------------------------------------------------ validation panels
class Panel:
    """Frozen targets, masks and weights shared by both arms; identical for all seeds, repeats and models."""

    def __init__(self, comparison, cohort, enc, people):
        self.comparison = comparison
        width = next(iter(enc.values())).Z.shape[1]
        rows = []                                        # (person, sid, context, target, cut)
        for k in sorted(people):
            p = cohort.pool[k]
            rng = np.random.default_rng([2026112925, "ABC".index(comparison), int(K.digest(k)[:8], 16)])
            if comparison == "B":
                c = {(s, j): cuts for s, (d, _) in sorted(p.segments.items())
                     for j, cuts in K.pairs([int(x) for x in d], cohort.params.b_window).items()}
                if c:
                    keys = sorted(c)
                    s, j = keys[int(rng.integers(len(keys)))]
                    rows.append((k, s, tuple(range(len(p.segments[s][0]))), j, c[s, j][int(rng.integers(len(c[s, j])))]))
                continue
            s = p.longest()
            n = len(p.segments[s][0])
            chosen = tuple(sorted(rng.choice(n, min(4, n), replace=False).tolist()))
            context = tuple(range(n)) if comparison == "A" else chosen
            rows += [(k, s, context, i, None) for i in chosen]
        if not rows:
            raise ValueError("Empty validation panel")
        count = Counter(k for k, *_ in rows)
        self.items, self.weights, self.audit = ([], []), [], []
        used = [[] for _ in rows]
        for panel in range(PANELS):
            for n, (k, s, context, i, cut) in enumerate(rows):
                cols, again = None, 0
                while cols is None or any(np.array_equal(cols, c) for c in used[n]):
                    cols = K.mask_columns(width, np.random.default_rng([2026112926, "ABC".index(comparison), panel, n, again]))
                    again += 1
                    if again > 1000:
                        raise ValueError("Two different masks are not possible at this feature width")
                used[n].append(cols)
                if comparison == "B":
                    self.items[0].append(p2_example(enc, s, i, cut))
                    self.items[1].append(p1_example(enc, s, context, i, cols, False))
                else:
                    self.items[0].append(p1_example(enc, s, context, i, cols, False))
                    self.items[1].append(p1_example(enc, s, context, i, cols, True))
                self.weights.append(1 / (count[k] * len(count) * PANELS))
                self.audit.append([k, s, int(i), -1 if cut is None else int(cut), cols.tolist()])
        self.weights = np.array(self.weights)
        self.people, self.targets, self.sources = len(count), len(rows), Counter(cohort.pool[k].source for k in count)

    def batches(self, arm, size):
        items, groups = self.items[arm], {}
        for i, (_, ex) in enumerate(items):                         # equal lengths only: no padding
            groups.setdefault(len(ex["inp"]), []).append(i)
        for n in sorted(groups):
            for s in range(0, len(groups[n]), size):
                idx = groups[n][s:s + size]
                yield idx, collate([items[i] for i in idx])

    def loss(self, predict, arm, size):
        """predict(batch) -> per-example losses as a 1-D numpy array."""
        values = np.full(len(self.weights), np.nan)
        for idx, batch in self.batches(arm, size):
            values[idx] = predict(batch)
        return float(np.sum(values * self.weights))

    def baselines(self, arm, space):
        """Losses of two training-free references on this arm's targets: training mean and the CLR zero-sum line."""
        p2 = is_p2(self.comparison, arm)
        mean, line = np.empty(len(self.weights)), np.empty(len(self.weights))
        for n, (e, ex) in enumerate(self.items[arm]):
            if p2:
                z = e.Z[ex["query"][0]].astype(float)
                mean[n], line[n] = float((z ** 2).mean()), np.nan
                continue
            row = int(np.flatnonzero(ex["target_mask"].any(1))[0])
            cols, z = ex["target_mask"][row], e.Z[row].astype(float)
            clr = space.to_clr(z)
            guess = (np.full(cols.sum(), -clr[~cols].sum() / cols.sum()) - space.mean[cols]) / space.sd[cols]
            mean[n], line[n] = float((z[cols] ** 2).mean()), float(((guess - z[cols]) ** 2).mean())
        w = self.weights
        return {"training_mean": float((mean * w).sum()), "zero_sum": None if p2 else float((line * w).sum())}
