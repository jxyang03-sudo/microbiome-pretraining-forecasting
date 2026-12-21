"""HMP2 full cohort: load the processed bioBakery-3 species table, clean, split, and in-fold preprocessing.

Only microbial abundances enter models. Metadata are used for participant, week_num, visit_num and diagnosis.
"""
import csv
import gzip
from pathlib import Path

import numpy as np

ROOT = Path('/path/to/microbiome-pretraining-forecasting')
RAW = ROOT / 'data/hmp2_ibdmdb_20261121'
PROCESSED = RAW / 'processed/species_relab_v3_metaphlan3.csv.gz'
META = RAW / 'hmp2_metadata_2018-08-20.csv'
LANDMARK = 8.0
PREVALENCE = 0.10
DIAG = ('CD', 'UC', 'nonIBD')


class Participant:
    __slots__ = ('pid', 'diagnosis', 'weeks', 'X')

    def __init__(self, pid, diagnosis, weeks, X):
        self.pid, self.diagnosis, self.weeks, self.X = pid, diagnosis, np.asarray(weeks, float), np.asarray(X, float)

    @property
    def label(self):
        return int(self.diagnosis != 'nonIBD')            # 1 = IBD


def load_cohort(processed=PROCESSED, meta=META):
    visit = {}
    with open(meta, newline='', encoding='utf-8', errors='replace') as f:
        for r in csv.DictReader(f):
            if r['data_type'] == 'metagenomics':
                visit[r['External ID']] = r['visit_num']
    rows = {}
    with gzip.open(processed, 'rt', encoding='utf-8', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        if header[:4] != ['external_id', 'participant_id', 'week_num', 'diagnosis']:
            raise ValueError('unexpected processed header')
        species = header[4:]
        for r in reader:
            x = np.array([float(v) for v in r[4:]])
            if x.sum() <= 0:
                continue                                     # zero species mass: excluded (pre-registered)
            rows.setdefault(r[1], []).append((float(r[2]), visit.get(r[0], ''), r[3], x))
    cohort = {}
    for pid, recs in rows.items():
        dx = {d for _, _, d, _ in recs}
        if len(dx) != 1:
            raise ValueError('conflicting diagnosis for a participant')
        groups = {}
        for w, v, _, x in recs:
            groups.setdefault((w, v), []).append(x)
        keys = sorted(groups, key=lambda k: (k[0], k[1]))
        X = np.stack([np.mean(groups[k], 0) for k in keys])
        X = X / X.sum(1, keepdims=True)
        cohort[pid] = Participant(pid, dx.pop(), [k[0] for k in keys], X)
    return species, cohort


def stratified_assign(ids, strata, n_groups, seed):
    """Round-robin assignment after shuffling within each stratum (deterministic given seed)."""
    rng = np.random.default_rng(seed)
    out = {}
    for s in sorted(set(strata[i] for i in ids)):
        members = sorted(i for i in ids if strata[i] == s)
        order = rng.permutation(len(members))
        offset = int(rng.integers(n_groups))
        for pos, j in enumerate(order):
            out[members[j]] = (pos + offset) % n_groups
    return out


def outer_split(cohort, repeat, fold, k=5):
    ids = sorted(cohort)
    strata = {i: cohort[i].diagnosis for i in ids}
    a = stratified_assign(ids, strata, k, 2026112100 + repeat)
    test = tuple(i for i in ids if a[i] == fold)
    train = tuple(i for i in ids if a[i] != fold)
    return train, test


def inner_split(train, cohort, repeat, fold, frac=0.2):
    rng = np.random.default_rng([2026112200, repeat, fold])
    val = []
    for s in DIAG:
        members = sorted(i for i in train if cohort[i].diagnosis == s)
        n = max(1, int(round(frac * len(members)))) if len(members) >= 2 else 0
        val += [members[j] for j in rng.permutation(len(members))[:n]]
    val = tuple(sorted(val))
    return tuple(i for i in train if i not in set(val)), val


def label_subset(inner_train, cohort, fraction, repeat, fold):
    if fraction >= 1:
        return tuple(inner_train)
    rng = np.random.default_rng([2026112300, repeat, fold, int(round(fraction * 100))])
    keep = []
    for s in DIAG:
        members = sorted(i for i in inner_train if cohort[i].diagnosis == s)
        n = max(1, int(round(fraction * len(members)))) if members else 0
        keep += [members[j] for j in rng.permutation(len(members))[:n]]
    return tuple(sorted(keep))


def genus_of(name):
    for part in name.split('|'):
        if part.startswith('g__'):
            return part
    return 'g__unknown'


class Preprocessor:
    """Fitted on training participants only: feature set, pseudocount and standardisation."""

    def fit(self, participants, species):
        species = list(species)
        n = len(participants)
        det = np.stack([(p.X > 0).any(0) for p in participants])               # participant-level detection
        keep = det.mean(0) >= PREVALENCE
        cols, names = [], []
        for j in np.flatnonzero(keep):
            cols.append([j])
            names.append(species[j])
        rare = [j for j in range(len(species)) if not keep[j]]
        genera = {}
        for j in rare:
            genera.setdefault(genus_of(species[j]), []).append(j)
        other = []
        for g in sorted(genera):
            js = genera[g]
            if det[:, js].any(1).mean() >= PREVALENCE:
                cols.append(js)
                names.append(g + '|aggregated_rare')
            else:
                other += js
        cols.append(other)
        names.append('other')
        M = np.zeros((len(species), len(cols)))
        for c, js in enumerate(cols):
            M[js, c] = 1.0
        self.M, self.names, self.n_fit_participants = M, names, n
        Y = np.concatenate([self._compose(p.X) for p in participants])
        positive = Y[Y > 0]
        self.eps = 0.5 * float(positive.min())
        C = self._clr(Y)
        self.mean, sd = C.mean(0), C.std(0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)
        return self

    def _compose(self, X):
        Y = X @ self.M
        return Y / Y.sum(1, keepdims=True)

    def _clr(self, Y):
        L = np.log(Y + self.eps)
        return L - L.mean(1, keepdims=True)

    def transform(self, X):
        return (self._clr(self._compose(X)) - self.mean) / self.sd

    def to_clr(self, Z):
        return Z * self.sd + self.mean

    @property
    def n_features(self):
        return self.M.shape[1]


class Encoded:
    """Label-free encoded participant (pretraining never sees diagnosis)."""
    __slots__ = ('pid', 'weeks', 'Z')

    def __init__(self, pid, weeks, Z):
        self.pid, self.weeks, self.Z = pid, weeks, Z


def encode(cohort, ids, pre):
    return {i: Encoded(i, cohort[i].weeks.copy(), pre.transform(cohort[i].X).astype(np.float32)) for i in ids}
