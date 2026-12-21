"""Cohort readers. Everything after `Cohort` is cohort-independent."""
from collections import defaultdict
from dataclasses import dataclass, field, replace
import hashlib
from pathlib import Path

import numpy as np

from benchmarks.hmp2_pretrain_v1.data import Encoded, genus_of
from . import core as K


@dataclass(frozen=True)
class Params:
    name: str
    history: tuple          # closed day window of the downstream history
    target: tuple           # closed day window of the downstream targets
    offset: int             # days added before normalisation
    denominator: int        # days
    block: int              # TPG patch width in days
    b_window: tuple         # closed gap window of comparison B (frozen, DESIGN section 3)
    levels: tuple           # labelled training patients (effective)
    nval: int               # labelled validation patients: floor(20% of the smallest eligible outer-training set)
    holdout: float          # pretraining validation: 15% per source, or 10% if C cannot be built with 15%
    week_bins: tuple = None  # None: weekly bins from day 0


HMP2 = Params("HMP2", (0, 56), (57, 10**6), 0, 420, 14, (28, 224), (8, 16, 32, 48, 64), 16, .10)
HMP2_WIDE = replace(HMP2, block=28)      # 4-week exception, TPG only
MSK = Params("MSK", (-30, 28), (29, 84), 30, 120, 15, (6, 57), (8, 16, 32, 64, 128), 33, .15,
             (-30, -28, *range(-21, 85, 7), 85))


@dataclass
class Person:
    key: str
    source: str
    segments: dict                 # {segment id: (days int array, compositions)}
    stratum: str = "all"
    newborn: bool = False

    def longest(self):
        return max(sorted(self.segments), key=lambda s: len(self.segments[s][0]))


@dataclass
class Cohort:
    params: Params
    features: list                 # raw taxon names
    pool: dict                     # {person key: Person} pretraining pool (>= 2 sampling days in one segment)
    down: dict                     # {person key: Person} downstream cohort
    test_fold: dict                # {(repeat, fold): tuple of downstream keys}
    force_other: frozenset = frozenset()
    val: set = field(default_factory=set)

    def __post_init__(self):
        self.val = K.holdout({p: x.source for p, x in self.pool.items()}, self.params.holdout)
        self.check()

    @property
    def train(self):
        return set(self.pool) - self.val

    def check(self):
        if set(self.pool) & set(self.down):
            raise ValueError("A downstream patient is in the pretraining pool")
        for p in (*self.pool.values(), *self.down.values()):
            for days, x in p.segments.values():
                if len(days) != len(x) or np.any(np.diff(days) <= 0) or not np.all(np.isfinite(x)) or np.any(x < 0):
                    raise ValueError("Sampling days must be unique, ordered and finite")
        if any(max(len(d) for d, _ in p.segments.values()) < 2 for p in self.pool.values()):
            raise ValueError("The pool holds a person with fewer than two sampling days")
        for r in range(3):
            parts = [set(self.test_fold[r, f]) for f in range(5)]
            if set().union(*parts) != set(self.down) or sum(map(len, parts)) != len(self.down):
                raise ValueError("Outer folds do not partition the downstream cohort")

    def eligible(self):
        out = []
        for k, p in sorted(self.down.items()):
            d = next(iter(p.segments.values()))[0]
            if self.history_index(d).size >= 2 and self.target_index(d).size:
                out.append(k)
        return out

    def check_derived(self):
        """Frozen cohort parameters must equal what the shared rules give on the visit times."""
        rows = []
        for k in self.eligible():
            d = next(iter(self.down[k].segments.values()))[0]
            rows.append((int(d[self.history_index(d)].max()), [int(x) for x in d[self.target_index(d)]]))
        if K.gap_window(rows) != tuple(self.params.b_window):
            raise ValueError(f"B window {K.gap_window(rows)} differs from the frozen {self.params.b_window}")
        # Time denominator: downstream observation window in native units, rounded up to a multiple of 10.
        # Patch width: a quarter of the history window in native units, rounded up (the registered wide width doubles it).
        lo, hi = self.params.history
        if self.params.name == "MSK":
            unit, window, history = 1, self.params.target[1] - lo, hi - lo
        else:
            latest = max(int(d[-1]) for d, _ in (next(iter(p.segments.values())) for p in self.down.values()))
            unit, window, history = 7, -(-latest // 7) - lo // 7, (hi - lo) // 7
        block = -(-history // 4) * unit
        if self.params.denominator != -(-window // 10) * 10 * unit or self.params.offset != -lo or \
                self.params.block not in (block, 2 * block if self.params.name == "HMP2" else block):
            raise ValueError("The time scale or the patch width does not follow the rule")
        elig = set(self.eligible())
        smallest = min(len(elig - set(t)) for t in self.test_fold.values())
        if int(np.floor(.2 * smallest)) != self.params.nval or smallest - self.params.nval < max(self.params.levels):
            raise ValueError("The validation size or the largest label level does not follow the rule")
        return {"b_window": list(K.gap_window(rows)), "smallest outer training set": smallest, "validation": self.params.nval,
                "denominator": self.params.denominator, "block": self.params.block}

    def content_digest(self):
        """Digest of everything a task reads: people, days, compositions, strata, sources, flags, folds, partition."""
        h = hashlib.sha256()
        for kind, people in (("pool", self.pool), ("down", self.down)):
            for k in sorted(people):
                p = people[k]
                h.update(K.digest([kind, k, p.source, p.stratum, p.newborn, k in self.val]).encode())
                for s in sorted(p.segments):
                    d, x = p.segments[s]
                    h.update(s.encode())
                    h.update(np.asarray(d, np.int64).tobytes())
                    h.update(np.ascontiguousarray(x, np.float64).tobytes())
        h.update(K.digest([list(self.features), sorted(self.force_other),
                           {f"{r}{f}": sorted(v) for (r, f), v in self.test_fold.items()}]).encode())
        return h.hexdigest()

    def history_index(self, days):
        lo, hi = self.params.history
        return np.flatnonzero((days >= lo) & (days <= hi))

    def target_index(self, days):
        lo, hi = self.params.target
        return np.flatnonzero((days >= lo) & (days <= hi))

    def roster(self, r, f):
        elig = self.eligible()
        test = [p for p in elig if p in set(self.test_fold[r, f])]
        others = [p for p in elig if p not in set(self.test_fold[r, f])]
        val, train = K.roster(others, (), {p: self.down[p].stratum for p in elig}, r, f,
                              self.params.nval, max(self.params.levels))
        if set(test) & (set(val) | set(train)):
            raise ValueError("Outer test patients in training")
        return val, train, test


def model_time(params, days):
    """The only place where time is normalised; both architectures divide by 60 internally."""
    return (np.asarray(days, float) + params.offset) / params.denominator * 60.0


def patch_width(params):
    return params.block / params.denominator * 60.0


def merge_days(days, rows):
    """Average same-day compositions and renormalise; days sorted and unique."""
    groups = defaultdict(list)
    for d, x in zip(days, rows):
        groups[int(d)].append(x)
    ds = sorted(groups)
    x = np.stack([np.mean(groups[d], 0) for d in ds])
    return np.array(ds, int), x / x.sum(1, keepdims=True)


class Space:
    """Feature space fitted once on the pretraining-training people (same rules as the frozen Preprocessor).

    Kept: taxa detected in >= 10% of people; rarer taxa summed to their genus when that genus sum reaches 10%;
    everything else (and the taxa in force_other) in `other`. eps = half the smallest positive value; CLR;
    mean and SD over samples (SD <= 1e-6 -> 1).
    """
    PREVALENCE = 0.10

    def fit(self, people, features, force_other=()):
        features = list(features)
        allowed = np.array([f not in force_other for f in features])
        det = np.stack([np.any([np.any(x > 0, axis=0) for _, x in p.segments.values()], axis=0) for p in people])
        keep = (det.mean(0) >= self.PREVALENCE) & allowed
        cols, names, rest = [[j] for j in np.flatnonzero(keep)], [features[j] for j in np.flatnonzero(keep)], []
        genera = defaultdict(list)
        for j in np.flatnonzero(~keep):
            if allowed[j]:
                genera[genus_of(features[j])].append(int(j))
            else:
                rest.append(int(j))
        for g in sorted(genera):
            js = genera[g]
            if det[:, js].any(1).mean() >= self.PREVALENCE:
                cols.append(js)
                names.append(g + "|aggregated_rare")
            else:
                rest += js
        cols.append(rest)
        names.append("other")
        self.M = np.zeros((len(features), len(cols)))
        for c, js in enumerate(cols):
            self.M[js, c] = 1.0
        self.names, self.n_people = names, len(people)
        y = np.concatenate([self.compose(x) for p in people for _, x in p.segments.values()])
        self.eps = 0.5 * float(y[y > 0].min())
        c = self.clr(y)
        self.mean, sd = c.mean(0), c.std(0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)
        return self

    def compose(self, x):
        y = np.asarray(x, float) @ self.M
        return y / y.sum(1, keepdims=True)

    def clr(self, y):
        z = np.log(y + self.eps)
        return z - z.mean(1, keepdims=True)

    def transform(self, x):
        return (self.clr(self.compose(x)) - self.mean) / self.sd

    def to_clr(self, z):
        return np.asarray(z, float) * self.sd + self.mean

    @property
    def width(self):
        return len(self.names)

    def digest(self):
        return K.digest([self.names, self.eps, self.mean.tolist(), self.sd.tolist(), self.M.tolist()])

    def save(self, path):
        with open(path, "xb") as f:
            np.savez_compressed(f, names=np.array(self.names), eps=self.eps, mean=self.mean, sd=self.sd, M=self.M,
                                n_people=self.n_people, digest=self.digest())

    @classmethod
    def load(cls, path):
        a, s = np.load(path), cls()
        s.names, s.eps = [str(n) for n in a["names"]], float(a["eps"])
        s.mean, s.sd, s.M, s.n_people = a["mean"], a["sd"], a["M"], int(a["n_people"])
        if s.digest() != str(a["digest"]):
            raise ValueError("Transformation file does not match its digest")
        return s


def fit_space(cohort):
    return Space().fit([cohort.pool[k] for k in sorted(cohort.train)], cohort.features, cohort.force_other)


def encode(cohort, space, people):
    """{segment id: Encoded} in model time; raw days stay available through the Person objects."""
    out = {}
    for p in people:
        for sid, (days, x) in p.segments.items():
            if sid in out:
                raise ValueError("Duplicate segment id")
            out[sid] = Encoded(sid, model_time(cohort.params, days), space.transform(x).astype(np.float32))
    return out


def attach_tail(parts):
    """Chunks of one person: [(id, days, compositions)] in time order.

    Days of different chunks may not repeat. A one-day tail has no context of its own and joins the previous chunk.
    """
    out = []
    for sid, d, x in parts:
        d = np.asarray(d, int)
        if out and d[0] <= out[-1][1][-1]:
            raise ValueError("Chunks of one person overlap in time")
        if out and len(d) == 1:
            p, pd, px = out[-1]
            out[-1] = (p, np.concatenate([pd, d]), np.concatenate([px, x]))
        else:
            out.append((sid, d, x))
    return {sid: (d, x) for sid, d, x in out if len(d) >= 2}


# ------------------------------------------------------------------ readers
DAYS_FILE = Path("benchmarks/unified_abc_v1_inputs/cmd_days_v2.json")
DAYS_SHA256 = "52e5b3b085b62fe0f1075709b302395958f00c4c3ef0bd164d72f114024f07a0"           # output of cmd_days, which replays every composition of the cache


def dated_chunks(parts, owners, days):
    """{owner: [(chunk number, segment id, [days], compositions)]}; rejects any deviation from the cached sequences."""
    ids = [p.pid for p in parts]
    if len(ids) != len(set(ids)) or set(ids) != set(days):
        raise ValueError("The frozen days do not list exactly the cached sequences")
    chunks, numbers = defaultdict(list), defaultdict(list)
    for part, owner in zip(parts, owners, strict=True):
        d, number = days[part.pid], int(part.pid.rsplit("|", 1)[1])
        numbers[owner].append(number)
        if d is None:
            if len(part.weeks) != 1:
                raise ValueError("An undated sequence has several visits")
            continue
        if len(d) != len(part.weeks) or any(int(v) != v for v in d) or any(b <= a for a, b in zip(d, d[1:])):
            raise ValueError("Frozen days do not match the cached visits")
        if not np.allclose((np.array(d, float) - d[0]) / 7, part.weeks, atol=1e-9):
            raise ValueError("Frozen days differ from the cached relative times")
        chunks[owner].append((number, part.pid, [int(v) for v in d], part.X))
    if any(sorted(v) != list(range(len(v))) for v in numbers.values()):
        raise ValueError("A chunk of a person is missing")
    return chunks


def load_hmp2(params=HMP2, days_file=DAYS_FILE):
    import json

    from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
    from benchmarks.hmp2_pretrain_v1.data import outer_split

    built = D.load(D.BUILT)
    newborn = {f"{m['study_name']}|{m['subject_id']}" for m in D.read_cmd_metadata(D.CMD / "metadata.tsv")
               if m["body_site"] == "stool" and m["age_category"] == "newborn"}
    if hashlib.sha256(Path(days_file).read_bytes()).hexdigest() != DAYS_SHA256:
        raise ValueError("The sampling days are not the replayed file")
    frozen = json.loads(Path(days_file).read_text(encoding="utf-8"))
    if frozen["cache"] != built["report"]["built_npz_sha256"]:
        raise ValueError("The frozen sampling days belong to another cache")
    chunks, pool = dated_chunks(built["pool"], built["pool_subject"], frozen["days"]), {}
    for owner, parts in sorted(chunks.items()):
        days = [d for _, _, v, _ in parts for d in v]
        if len(days) != len(set(days)):
            raise ValueError("A sampling day of one person appears twice")
        if len(days) < 2:
            continue
        study = owner.split("|", 1)[0]
        if study in (D.HMP2_STUDY, D.HOLDOUT):
            raise ValueError("A held-out study is in the pretraining pool")
        segments = attach_tail([(sid, v, x / x.sum(1, keepdims=True)) for _, sid, v, x in sorted(parts, key=lambda p: p[0])])
        pool[owner] = Person(owner, study, segments, newborn=owner in newborn)
    cohort = {p.pid: p for p in built["hmp2"]}
    down = {}
    for pid, p in cohort.items():
        key = f"{D.HMP2_STUDY}|{pid}"
        down[key] = Person(key, D.HMP2_STUDY, {key: merge_days([K.rnd(w * 7) for w in p.weeks], p.X)}, p.diagnosis)
    folds = {(r, f): tuple(f"{D.HMP2_STUDY}|{p}" for p in outer_split(cohort, r, f)[1]) for r in range(3) for f in range(5)}
    return Cohort(params, built["species"], pool, down, folds)


DOWNSTREAM_SEED, MSK_FOLD_SEED = 2026112999, 2026112922
# Taxonomy entries of the study that name no genus (empty assignment, environmental or host sequences).
UNANNOTATED = ("<not present>", "gut metagenome", "metagenome", "mouse gut metagenome", "incertae sedis",
               "mangifera indica (mango)", "brassica napus (rape)")


def load_msk(root=Path("data/msk_allohct_16s_20261124"), params=MSK):
    from benchmarks.msk_mechanism_v1 import design
    from benchmarks.msk_validation_v1.data import UNKNOWN

    raw, _, taxonomy = design.read_all(root)
    dev, aux = design.separate(raw)
    if (len(dev), len(aux)) != (423, 806):
        raise ValueError("MSK input counts differ")
    genera = sorted(set(taxonomy.values()) | {UNKNOWN})                # the study's taxonomy table, not patient data
    names = ["g__" + g for g in genera]
    index = {g: j for j, g in enumerate(genera)}

    def person(key, source):
        days, x = [], np.zeros((len(raw[key]), len(genera)))
        for i, (d, row) in enumerate(raw[key]):
            days.append(int(d))
            for g, v in row.items():
                x[i, index[g]] = v
        return Person(key, source, {key: merge_days(days, x)})

    order = np.random.default_rng(DOWNSTREAM_SEED).permutation(sorted(dev)).tolist()
    down = {k: person(k, "downstream") for k in order[:210]}
    pool = {}
    for k, source in [(k, "dev") for k in order[210:]] + [(k, "aux") for k in sorted(aux)]:
        p = person(k, source)
        if len(p.segments[k][0]) >= 2:
            pool[k] = p
    folds = {}
    for r in range(3):
        parts = np.array_split(np.random.default_rng([MSK_FOLD_SEED, r]).permutation(sorted(down)), 5)
        for f in range(5):
            folds[r, f] = tuple(sorted(parts[f].tolist()))
    return Cohort(params, names, pool, down, folds, frozenset("g__" + g for g in (UNKNOWN, *UNANNOTATED)))


def load(name, wide=False):
    if name == "HMP2":
        return load_hmp2(HMP2_WIDE if wide else HMP2)
    if name == "MSK":
        return load_msk()
    raise ValueError(name)
