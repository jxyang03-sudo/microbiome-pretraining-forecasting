"""Synthetic tests of the post hoc v3 scripts (stability.py, pairing.py, lme_paired.py). No frozen run, no patient data.

Run from the project root:  python -B -m unittest submission.unified_abc_v1_posthoc3.test_posthoc3
"""
import copy
import hashlib
import io
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from submission.unified_abc_v1_posthoc3 import lme_paired as LP
from submission.unified_abc_v1_posthoc3 import pairing as PA
from submission.unified_abc_v1_posthoc3 import stability as ST

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def two(p):
    """Closed two-feature compositions [p, 1 - p]: Bray-Curtis = |p1 - p2|."""
    p = np.asarray(p, float)
    return np.c_[p, 1 - p]


def brute(person, day, comp, name, mult, min_patients):
    """Independent loop implementation of section 9.4/9.5 (bins and stages from the tested rule functions)."""
    s = ST.build(person, day, comp, name, min_patients)
    st, _ = ST.stages(day, name)
    V = len(person)
    pairs = []
    for a, b in itertools.product(range(V), range(V)):
        if day[a] < day[b]:
            raw = int(ST.assign([day[b] - day[a]], s["cuts"])[0])
            if raw in s["merge"]:
                pairs.append((a, b, (s["merge"][raw], st[a], st[b])))
    bc = lambda a, b: 0.5 * np.abs(comp[a] - comp[b]).sum()          # noqa: E731
    out = []
    for k in range(s["K"]):
        Wi, Bi, wt = [], [], []
        for i in range(s["P"]):
            if mult[i] == 0:
                continue
            nw = sw = sb = 0.0
            for u in {c for _, _, c in pairs if c[0] == k}:
                win = [(a, b) for a, b, c in pairs if c == u and person[a] == i and person[b] == i]
                btw = [(a, b) for a, b, c in pairs if c == u and person[a] == i and person[b] != i and mult[person[b]] > 0]
                starts = {a for a, _ in win}
                if not win or not any(a in starts for a, _ in btw):
                    continue
                W = np.mean([bc(a, b) for a, b in win])
                B = sum(mult[person[b]] * bc(a, b) for a, b in btw) / sum(mult[person[b]] for _, b in btw)
                nw += len(win)
                sw += len(win) * W
                sb += len(win) * B
            if nw:
                Wi.append(sw / nw), Bi.append(sb / nw), wt.append(mult[i])
        if not wt:
            out.append(None)
        else:
            W, B = np.average(Wi, weights=wt), np.average(Bi, weights=wt)
            out.append((W, B, B - W))
    return out


def random_cohort(rng, P=7, name="MSK"):
    person, day = [], []
    for i in range(P):
        d = np.sort(rng.choice(np.arange(-30, 29), rng.integers(2, 6), replace=False))
        person += [i] * len(d)
        day += d.tolist()
    comp = rng.dirichlet(np.ones(4), len(person))
    return np.array(person), np.array(day), comp


class StabilityRules(unittest.TestCase):
    def test_cuts_ties_and_bins(self):
        x = [1, 1, 1, 1, 1, 2, 3]
        c = ST.cuts(x, [0.2, 0.4, 0.6, 0.8])
        self.assertEqual(c.tolist(), [1.0, 2.0])
        self.assertEqual(ST.assign([1, 1, 2, 3], c).tolist(), [0, 0, 1, 2])         # equal values never split

    def test_merge_direction_and_ties(self):
        def make(sizes, medians):
            bins, pats, delta, pid = [], [], [], 0
            for b, (n, m) in enumerate(zip(sizes, medians)):
                for _ in range(n):
                    bins.append(b), pats.append(pid), delta.append(m)
                    pid += 1
            return bins, pats, delta
        self.assertEqual(ST.merge_bins(*make([12, 3, 12], [5, 9, 20])), {0: 0, 1: 0, 2: 1})      # closer median: lower
        self.assertEqual(ST.merge_bins(*make([12, 3, 12], [5, 16, 20])), {0: 0, 1: 1, 2: 1})     # closer median: upper
        self.assertEqual(ST.merge_bins(*make([12, 3, 12], [5, 10, 15])), {0: 0, 1: 0, 2: 1})     # tie: lower index
        self.assertEqual(ST.merge_bins(*make([3, 12, 12], [5, 10, 15])), {0: 0, 1: 0, 2: 1})     # edge bin: only neighbour
        self.assertEqual(ST.merge_bins(*make([3, 12, 3], [5, 10, 15])), {0: 0, 1: 0, 2: 0})      # repeated until all >= 10
        # first failing bin first: bin 1 joins bin 0 (closer); the merged bin's median then decides bin 2's direction
        self.assertEqual(ST.merge_bins(*make([12, 4, 4, 12], [5, 6, 14, 30])), {0: 0, 1: 0, 2: 0, 3: 1})
        self.assertEqual(ST.merge_bins(*make([3, 3], [5, 10])), {0: 0, 1: 0})                     # down to one bin
        b, p, d = make([5, 5], [5, 10])                                                          # distinct patients count
        self.assertEqual(ST.merge_bins(b, [0] * 10, d), {0: 0, 1: 0})

    def test_stages(self):
        st, edges = ST.stages([-20, -10, -1, 0, 5, 20], "MSK")
        self.assertTrue(all(s < edges[1]["first_stage"] for s in st[:3]) and all(s >= edges[1]["first_stage"] for s in st[3:]))
        st, edges = ST.stages([1, 2, 3], "MSK")                                                  # one side only
        self.assertEqual(len(edges), 1)

    def test_cross_transplant_pairs_in_different_cells(self):
        person = np.array([0, 0, 1, 1, 2, 2])
        day = np.array([-10, -3, -20, -12, -6, 1])             # P0: -10 -> -3 (pre, pre); P2: -6 -> 1 (pre, post); both Delta 7
        comp = two([.1, .2, .3, .4, .5, .6])
        s = ST.build(person, day, comp, "MSK", min_patients=1)
        pr = s["pairs"]
        c0 = pr["cell"][(pr["person_a"] == 0) & pr["within"]][0]
        c2 = pr["cell"][(pr["person_a"] == 2) & pr["within"]][0]
        self.assertEqual(pr["bin"][(pr["person_a"] == 0) & pr["within"]][0], pr["bin"][(pr["person_a"] == 2) & pr["within"]][0])
        self.assertEqual(s["early_of_cell"][c0], s["early_of_cell"][c2])
        self.assertNotEqual(c0, c2)

    def test_equal_day_between_pairs_excluded_and_support(self):
        person = np.array([0, 0, 1, 1])
        day = np.array([0, 10, 0, 30])
        s = ST.build(person, day, two([.1, .2, .3, .4]), "HMP2", min_patients=1)
        self.assertTrue(np.all(s["pairs"]["delta"] > 0))
        self.assertFalse(np.any((s["pairs"]["day_a"] == 0) & (s["pairs"]["day_b"] == 0)))
        alone = ST.build(np.array([0, 0, 0]), np.array([0, 5, 9]), two([.1, .2, .3]), "HMP2", min_patients=1)
        self.assertTrue(all(e is None for e in ST.estimate(alone)[0]))                           # no donors: no support

    def test_same_day_and_closure_refused(self):
        with self.assertRaises(ValueError):
            ST.build(np.array([0, 0, 1, 1]), np.array([0, 0, 1, 2]), two([.1, .2, .3, .4]), "HMP2")
        with self.assertRaises(ValueError):
            ST.build(np.array([0, 0]), np.array([0, 1]), np.array([[.5, .6], [.5, .5]]), "HMP2")


class StabilityEstimates(unittest.TestCase):
    P = np.array([0, 0, 0, 1, 1, 2, 2])
    D = np.array([0, 10, 20, 0, 10, 5, 15])
    C = two([.1, .2, .4, .5, .6, .3, .9])

    def test_hand_computed(self):
        """One bin; stages (0, 5] / (5, 10] / > 10. A: three cells (1 pair each), B and C one cell each."""
        s = ST.build(self.P, self.D, self.C, "HMP2", min_patients=100)
        self.assertEqual(s["K"], 1)
        (W, B, Dd), = ST.estimate(s)[0]
        self.assertAlmostEqual(W, (0.2 + 0.1 + 0.6) / 3)
        self.assertAlmostEqual(B, (2 / 3 + 0.3 + 0.1) / 3)
        self.assertAlmostEqual(Dd, B - W)
        (W, B, _), = ST.estimate(s, [2, 1, 0])[0]       # A twice, B once, C absent: A keeps only its cell with donor B
        self.assertAlmostEqual(W, (2 * 0.1 + 0.1) / 3)
        self.assertAlmostEqual(B, (2 * 0.5 + 0.3) / 3)

    def test_against_brute_force(self):
        rng = np.random.default_rng(1)
        for trial in range(6):
            name = "MSK" if trial % 2 else "HMP2"
            person, day, comp = random_cohort(rng, 7, name)
            s = ST.build(person, day, comp, name, min_patients=2)
            for mult in (np.ones(7, int), rng.multinomial(7, np.ones(7) / 7), np.array([3, 0, 0, 2, 1, 1, 0])):
                got, want = ST.estimate(s, mult)[0], brute(person, day, comp, name, mult, 2)
                self.assertEqual([g is None for g in got], [w is None for w in want])
                for g, w in zip(got, want):
                    if g is not None:
                        np.testing.assert_allclose(g, w, rtol=1e-12, atol=1e-12)

    def test_patient_equal_weighting(self):
        """A patient with many pairs counts as one patient, its pairs n_iu-weighted inside."""
        rng = np.random.default_rng(2)
        person, day, comp = random_cohort(rng, 6, "HMP2")
        many = np.arange(-30, 29, 3)
        person = np.r_[person, np.full(len(many), 6)]
        day = np.r_[day, many]
        comp = np.r_[comp, rng.dirichlet(np.ones(4), len(many))]
        s = ST.build(person, day, comp, "HMP2", min_patients=2)
        for g, w in zip(ST.estimate(s)[0], brute(person, day, comp, "HMP2", np.ones(7, int), 2)):
            if g is not None:
                np.testing.assert_allclose(g, w, rtol=1e-12)

    def test_too_few_valid_resamples(self):
        person = [0, 0, 1, 1, 1] + [i for i in range(2, 20) for _ in range(2)]
        day = [0, 100, 0, 2, 100] + [0, 2] * 18
        comp = np.random.default_rng(3).dirichlet(np.ones(3), len(person))
        s = ST.build(np.array(person), np.array(day), comp, "HMP2", min_patients=1)
        self.assertEqual(s["K"], 2)
        ci = ST.bootstrap(s, boot=200, seed=5)
        self.assertGreaterEqual(ci[0]["valid_resamples"], 190)
        self.assertIsNotNone(ci[0]["interval"])
        self.assertLess(ci[1]["valid_resamples"], 190)
        self.assertIsNone(ci[1]["interval"])

    def test_valid_share_boundary(self):
        """Exactly 95%: 190 of 200 valid resamples give an interval, 189 do not."""
        rng = np.random.default_rng(5)
        person, day, comp = random_cohort(rng, 8, "HMP2")
        s = ST.build(person, day, comp, "HMP2", min_patients=100)
        real = ST.estimate
        for invalid, has in ((10, True), (11, False)):
            calls = {"n": 0}

            def fake(st, mult=None, invalid=invalid):
                calls["n"] += 1
                return ([None] * st["K"], None) if calls["n"] <= invalid else real(st, mult)
            with mock.patch.object(ST, "estimate", fake):
                ci = ST.bootstrap(s, boot=200, seed=1)
            self.assertEqual(ci[0]["valid_resamples"], 200 - invalid)
            self.assertEqual(ci[0]["interval"] is not None, has)

    def test_summary_is_aggregate_only(self):
        rng = np.random.default_rng(4)
        person, day, comp = random_cohort(rng, 12, "MSK")
        out = ST.analyse({"MSK": (person, day, comp, [f"pid{i:03d}" for i in range(12)], ["a", "b", "c", "other"])}, boot=50)
        self.assertNotIn("pid0", json.dumps(out))


class FakeSpace:
    names, eps = ["a", "b", "c", "other"], 1e-6

    def compose(self, x):
        x = np.asarray(x, float)
        return x / x.sum(1, keepdims=True)


class FakeCohort:
    def __init__(self, data):
        self.down = {k: SimpleNamespace(segments={0: v}) for k, v in data.items()}

    def history_index(self, days):
        return np.flatnonzero((days >= -30) & (days <= 28))


def fake_data(seed=6, P=12):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(P):
        days = np.r_[np.sort(rng.choice(np.arange(-30, 29), 3, replace=False)), [40, 60]]
        out[f"p{i:02d}"] = (days, rng.dirichlet(np.ones(4), len(days)) * 1000)
    return out


def fake_archive(hist, ids, names):
    hp, hd, hc = [], [], []
    for i, k in enumerate(ids):
        d, _, c = hist[k]
        hp += [i] * len(d)
        hd += d.tolist()
        hc.append(c)
    return {"features": np.array(names), "people": np.array(ids), "history_person": np.array(hp),
            "history_day": np.array(hd), "history_clr": np.vstack(hc).astype(np.float32)}


class StabilityInputs(unittest.TestCase):
    def test_target_mutation_changes_nothing(self):
        data = fake_data()
        ids = sorted(data)
        space = FakeSpace()

        def result(d):
            hist = ST.history_inputs(FakeCohort(d), space, ids)
            person = np.concatenate([np.full(3, i) for i in range(len(ids))])
            day = np.concatenate([hist[k][0] for k in ids])
            comp = np.vstack([hist[k][1] for k in ids])
            return ST.analyse({"MSK": (person, day, comp, ids, space.names)}, boot=50)

        base = result(data)
        mutated = {k: (d, np.r_[x[:3], np.random.default_rng(9).dirichlet(np.ones(4), 2) * 1000]) for k, (d, x) in data.items()}
        self.assertEqual(base, result(mutated))

    def test_archive_checks(self):
        data = fake_data()
        ids = sorted(data)
        space = FakeSpace()
        hist = ST.history_inputs(FakeCohort(data), space, ids)
        good = fake_archive(hist, ids, space.names)
        self.assertEqual(ST.check_archive(good, space.names, hist, {}), ids)
        bad = dict(good, features=np.array(space.names[::-1]))                     # column names reversed
        with self.assertRaises(ValueError):
            ST.check_archive(bad, space.names, hist, {})
        bad = dict(good, history_clr=good["history_clr"][:, ::-1])                 # values in another column order
        with self.assertRaises(ValueError):
            ST.check_archive(bad, space.names, hist, {})
        bad = dict(good, history_day=good["history_day"] + 1)                      # schedule differs from the inputs
        with self.assertRaises(ValueError):
            ST.check_archive(bad, space.names, hist, {})
        seen = {}
        ST.check_archive(good, space.names, hist, seen)
        seen[ids[0]] = [0]                                                          # schedule differs between archives
        with self.assertRaises(ValueError):
            ST.check_archive(good, space.names, hist, seen)


# ====================================================================== LME and pairing
def lme_patient(rng, F=3, h=None, t=None, scale=100.0):
    h = h or int(rng.integers(2, 5))
    t = t or int(rng.integers(1, 3))
    d = np.sort(rng.choice(np.arange(0, 120), h + t, replace=False)).astype(float)
    s = d / scale
    Y = rng.normal(size=(1, F)) + np.outer(s, rng.normal(size=F)) + 0.3 * rng.normal(size=(h + t, F))
    return s[:h], Y[:h], s[h:], Y[h:]


class LMEModel(unittest.TestCase):
    def test_gls_and_blup_against_full_matrices(self):
        rng = np.random.default_rng(11)
        pts = [lme_patient(rng) for _ in range(6)]
        train = [(np.r_[a, c], np.r_[b, d]) for a, b, c, d in pts]
        for lam in ((0.5, 0.0), (2.0, 3.0), (0.01, 100.0)):
            beta = LP.fit(train, lam)
            X = np.vstack([LP.design(s) for s, _ in train])
            Y = np.vstack([y for _, y in train])
            blocks = [LP.design(s) @ np.diag(lam) @ LP.design(s).T + np.eye(len(s)) for s, _ in train]
            V = np.zeros((len(X), len(X)))
            o = 0
            for B in blocks:
                V[o:o + len(B), o:o + len(B)] = B
                o += len(B)
            Vi = np.linalg.inv(V)
            want = np.linalg.inv(X.T @ Vi @ X) @ X.T @ Vi @ Y
            np.testing.assert_allclose(beta, want, rtol=1e-9, atol=1e-12)
            sh, Yh, st, _ = lme_patient(rng)
            Zh, Zt = LP.design(sh), LP.design(st)
            cov_th = Zt @ np.diag(lam) @ Zh.T                                  # Cov(y_t, y_h)
            cov_hh = Zh @ np.diag(lam) @ Zh.T + np.eye(len(sh))
            cond = Zt @ want + cov_th @ np.linalg.inv(cov_hh) @ (Yh - Zh @ want)
            np.testing.assert_allclose(LP.predict(beta, lam, sh, Yh, st), cond, rtol=1e-9, atol=1e-12)

    def test_random_intercept_limit(self):
        rng = np.random.default_rng(12)
        beta = rng.normal(size=(2, 3))
        sh, Yh, st, _ = lme_patient(rng, h=4, t=2)
        got = LP.predict(beta, (1e8, 0.0), sh, Yh, st)
        want = LP.design(st) @ beta + (Yh - LP.design(sh) @ beta).mean(0)
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)
        no_random = LP.predict(beta, (0.0, 0.0), sh, Yh, st)                   # no random effects: fixed part only
        np.testing.assert_allclose(no_random, LP.design(st) @ beta)

    def test_features_are_separate(self):
        rng = np.random.default_rng(13)
        pts = [lme_patient(rng) for _ in range(5)]
        train = [(np.r_[a, c], np.r_[b, d]) for a, b, c, d in pts]
        beta = LP.fit(train, (1.0, 1.0))
        one = LP.fit([(s, y[:, :1]) for s, y in train], (1.0, 1.0))
        np.testing.assert_allclose(beta[:, :1], one)
        sh, Yh, st, _ = lme_patient(rng)
        Y2 = Yh.copy()
        Y2[:, 1:] += 5.0                                                        # other features change
        np.testing.assert_allclose(LP.predict(beta, (1.0, 1.0), sh, Yh, st)[:, 0], LP.predict(beta, (1.0, 1.0), sh, Y2, st)[:, 0])

    def test_targets_used_only_for_training_patients(self):
        rng = np.random.default_rng(14)
        pts = [lme_patient(rng) for _ in range(5)]
        train = [(np.r_[a, c], np.r_[b, d]) for a, b, c, d in pts]
        beta = LP.fit(train, (1.0, 1.0))
        moved = [(s, y + (np.arange(len(s)) >= len(s) - 1)[:, None] * 3.0) for s, y in train]   # last (target) visit moved
        self.assertFalse(np.allclose(beta, LP.fit(moved, (1.0, 1.0))))
        sh, Yh, st, Yt = lme_patient(rng)
        p1 = LP.predict(beta, (1.0, 1.0), sh, Yh, st)
        p2 = LP.predict(beta, (1.0, 1.0), sh, Yh.copy(), st.copy())             # test targets never passed in
        np.testing.assert_array_equal(p1, p2)

    def test_selection_and_ties(self):
        rng = np.random.default_rng(15)
        pts = [lme_patient(rng) for _ in range(6)]
        train = [(np.r_[a, c], np.r_[b, d]) for a, b, c, d in pts[:4]]
        with mock.patch.object(LP, "score", lambda beta, lam, val: 1.0):
            self.assertEqual(LP.select(train, pts[4:])[0], (0.01, 0.0))         # all tied: smallest lam1, then lam0
        with mock.patch.object(LP, "score", lambda beta, lam, val: 1.0 - (lam == (10.0, 0.1)) * 0.5):
            self.assertEqual(LP.select(train, pts[4:])[0], (10.0, 0.1))
        tied = {(100.0, 0.0), (0.01, 0.01)}                                     # lam1 decides before lam0
        with mock.patch.object(LP, "score", lambda beta, lam, val: 0.5 if lam in tied else 1.0):
            self.assertEqual(LP.select(train, pts[4:])[0], (100.0, 0.0))
        with mock.patch.object(LP, "score", lambda beta, lam, val: 1.0 if lam[1] < 1 else 0.5):
            self.assertEqual(LP.select(train, pts[4:])[0], (0.01, 1.0))
        lam, beta = LP.select(train, pts[4:])
        want = min(((LP.score(LP.fit(train, (a, b)), (a, b), pts[4:]), b, a) for b in LP.GRID1 for a in LP.GRID0))
        self.assertEqual(lam, (want[2], want[1]))

    def test_nonfinite_refused(self):
        rng = np.random.default_rng(16)
        pts = [lme_patient(rng) for _ in range(3)]
        train = [(np.r_[a, c], np.r_[b, d]) for a, b, c, d in pts]
        train[0][1][0, 0] = np.nan
        with self.assertRaises(ValueError):
            LP.fit(train, (1.0, 1.0))
        with self.assertRaises(ValueError):                                     # one time point only: singular
            LP.fit([(np.array([0.1, 0.1]), np.ones((2, 2)))], (1.0, 0.0))
        with self.assertRaises(ValueError):                                     # nearly one time point: refused too
            LP.fit([(np.array([0.1, 0.1 + 1e-7]), np.array([[1.0, 2.0], [1.5, 2.5]]))], (1.0, 0.0))


class LMEGate(unittest.TestCase):
    def test_reference_is_the_aggregate(self):
        raw = (ROOT / LP.REFERENCE_FILE).read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), LP.REFERENCE_SHA256)
        d = json.loads(raw)
        self.assertEqual(LP.REFERENCE_HISTORY_MEAN, {c: d[c]["history_mean_check"] for c in ("HMP2", "MSK")})

    def test_history_mean_gate(self):
        ref = dict(LP.REFERENCE_HISTORY_MEAN)
        LP.check_history_mean(ref)
        LP.check_history_mean(dict(ref, HMP2=ref["HMP2"] * (1 + 1e-12)))
        for bad in (dict(ref, HMP2=ref["HMP2"] * (1 + 1e-6)), dict(ref, MSK=float("nan")),
                    {"HMP2": ref["HMP2"]}, dict(ref, extra=1.0)):                # a missing or extra cohort is refused
            with self.assertRaises(ValueError):
                LP.check_history_mean(bad)
        self.assertFalse(PA.close(1e-300, 0.0))
        self.assertTrue(PA.close(0.0, 0.0))


class FakeLinearSpace:
    names = ["a", "b", "other"]

    def transform(self, x):
        return np.asarray(x, float)

    def to_clr(self, z):
        return np.asarray(z, float)


class FakeLinearCohort:
    def __init__(self, data, n_val=3, levels=(2, 4)):
        self.down = {k: SimpleNamespace(segments={0: v}) for k, v in data.items()}
        self.params = SimpleNamespace(levels=levels)
        self.n_val = n_val

    def eligible(self):
        return sorted(self.down)

    def history_index(self, days):
        return np.flatnonzero(days <= 56)

    def target_index(self, days):
        return np.flatnonzero(days >= 57)

    def roster(self, r, f):
        ids = self.eligible()
        test = [k for i, k in enumerate(ids) if i % 5 == f]
        rest = [k for k in ids if k not in test]
        rest = rest[r:] + rest[:r]
        return rest[:self.n_val], rest[self.n_val:], test


def linear_data(seed=17, P=15):
    rng = np.random.default_rng(seed)
    out = {}
    for i in range(P):
        d = np.r_[np.sort(rng.choice(np.arange(0, 57), 3, replace=False)), np.sort(rng.choice(np.arange(57, 200), 2, replace=False))]
        out[f"k{i:02d}"] = (d, rng.normal(size=(5, 3)))
    return out


class LMERefit(unittest.TestCase):
    def setUp(self):
        self.data = linear_data()
        self.cohort, self.space = FakeLinearCohort(self.data), FakeLinearSpace()
        self.digest = lambda x: hashlib.sha256(json.dumps(list(x)).encode()).hexdigest()  # noqa: E731
        self.fits = {}
        for r in range(3):
            for f in range(5):
                val, train, _ = self.cohort.roster(r, f)
                self.fits[f"{r}{f}"] = {"validation": self.digest(sorted(val)),
                                        **{str(n): self.digest(train[:n]) for n in self.cohort.params.levels}}

    def archive(self, r, f, data=None):
        cohort = FakeLinearCohort(data or self.data)
        rows = LP.patient_rows(cohort, self.space)
        test = cohort.roster(r, f)[2]
        return {"features": np.array(self.space.names), "people": np.array(test),
                "row_person": np.concatenate([np.full(len(rows[k][3]), i) for i, k in enumerate(test)]),
                "row_day": np.concatenate([rows[k][4] for k in test]),
                "observed": np.ones((sum(len(rows[k][3]) for k in test), 3), bool),
                "truth_clr": np.concatenate([rows[k][3] for k in test]).astype(np.float32)}

    def sheet(self, name, r, f):
        rows = LP.patient_rows(self.cohort, self.space)
        return None, np.concatenate([rows[k][3] for k in self.cohort.roster(r, f)[2]]), None

    def prep(self, cohort=None, archive=None):
        return LP.prepare(cohort or self.cohort, self.space, self.fits, self.sheet,
                          archive or (lambda n, m, r, f: self.archive(r, f)), self.digest, "HMP2")

    def run_refit(self, cohort=None, archive=None):
        return LP.fit_errors(self.prep(cohort, archive))

    def test_refit_shapes_and_history_mean(self):
        err, record = self.run_refit()
        self.assertEqual(set(err), {2, 4})
        self.assertEqual(set(err[2]), set(self.data))
        self.assertTrue(all(set(v) == {0, 1, 2} for v in err[2].values()))
        rows = LP.patient_rows(self.cohort, self.space)
        hm = np.mean([LP.patient_mse(np.broadcast_to(rows[k][1].mean(0), rows[k][3].shape), rows[k][3])
                      for r in range(3) for f in range(5) for k in self.cohort.roster(r, f)[2]])
        self.assertAlmostEqual(record["history_mean_check"], hm, places=12)
        self.assertEqual(sum(record["lme"]["2"]["variance_ratios_lam0_lam1"].values()), 15)

    def test_test_targets_do_not_change_predictions(self):
        """Moving the target values of the test patients changes their errors only through the truth, not the fits."""
        err, _ = self.run_refit()
        r, f = 0, 0
        test = self.cohort.roster(r, f)[2]
        moved = {k: (d, x.copy()) for k, (d, x) in self.data.items()}
        k = test[0]
        moved[k][1][3:] += 1.0
        cohort = FakeLinearCohort(moved)
        rows0, rows1 = LP.patient_rows(self.cohort, self.space), LP.patient_rows(cohort, self.space)
        val, train, _ = self.cohort.roster(r, f)
        tr = [(np.r_[rows0[j][0], rows0[j][2]], np.r_[rows0[j][1], rows0[j][3]]) for j in train[:2]]
        lam, beta = LP.select(tr, [rows0[j][:4] for j in val])
        p0 = LP.predict(beta, lam, *rows0[k][:3])
        p1 = LP.predict(beta, lam, *rows1[k][:3])
        np.testing.assert_array_equal(p0, p1)
        self.assertAlmostEqual(err[2][k][0], LP.patient_mse(p0, rows0[k][3]))

    def test_row_and_roster_checks_refuse(self):
        def shifted(n, m, r, f):
            a = self.archive(r, f)
            return dict(a, row_day=a["row_day"] + 1)
        with self.assertRaises(ValueError):
            self.run_refit(archive=shifted)
        self.fits["00"]["2"] = "x"
        with self.assertRaises(ValueError):
            self.run_refit()

    def test_gate_runs_before_any_fit(self):
        prep = self.prep()
        good = {"HMP2": dict(prep, history_mean=LP.REFERENCE_HISTORY_MEAN["HMP2"]),
                "MSK": dict(prep, history_mean=LP.REFERENCE_HISTORY_MEAN["MSK"])}
        bad = {"HMP2": dict(prep, history_mean=LP.REFERENCE_HISTORY_MEAN["HMP2"] * 1.001), "MSK": good["MSK"]}
        calls = {"n": 0}
        real = LP.fit

        def counted(*a, **k):
            calls["n"] += 1
            return real(*a, **k)
        with mock.patch.object(LP, "fit", counted):
            with self.assertRaises(ValueError):
                LP.fit_all(bad)
            self.assertEqual(calls["n"], 0)
            with self.assertRaises(ValueError):
                LP.fit_all({"HMP2": good["HMP2"]})                                # one cohort missing
            self.assertEqual(calls["n"], 0)
            out = LP.fit_all(good)
            self.assertGreater(calls["n"], 0)
        self.assertEqual(set(out), {"HMP2", "MSK"})

    def test_prepare_fits_nothing(self):
        with mock.patch.object(LP, "fit", side_effect=AssertionError("fit called")):
            self.prep()

    def test_nonfinite_inputs_and_errors_refused(self):
        data = {k: (d, x.copy()) for k, (d, x) in self.data.items()}
        data["k03"][1][4, 1] = np.inf                                               # a target value
        with self.assertRaises(ValueError):
            LP.patient_rows(FakeLinearCohort(data), self.space)
        prep = self.prep()
        with mock.patch.object(LP, "score", lambda beta, lam, val: 1.0), \
                mock.patch.object(LP, "patient_mse", lambda pred, Y: float("nan")):
            with self.assertRaisesRegex(ValueError, "Non-finite test error"):
                LP.fit_errors(prep)


class LMEEntry(unittest.TestCase):
    """The whole LME entry (collect, analyse, run) on interface-shaped synthetic archives in a temporary run folder."""
    LEVELS = (2, 3, 4, 5, 6)

    def setUp(self):
        import tempfile
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name) / "run"
        self.digest = lambda x: hashlib.sha256(json.dumps(list(x)).encode()).hexdigest()  # noqa: E731
        self.space = FakeLinearSpace()
        self.cohorts = {"HMP2": FakeLinearCohort(linear_data(21), levels=self.LEVELS),
                        "MSK": FakeLinearCohort(linear_data(22), levels=self.LEVELS)}
        self.fits, self.hm = {}, {}
        rng = np.random.default_rng(23)
        self.res = SimpleNamespace(scratch={}, arm={})
        for name, cohort in self.cohorts.items():
            rows = LP.patient_rows(cohort, self.space)
            fits = {}
            for r in range(3):
                for f in range(5):
                    val, train, test = cohort.roster(r, f)
                    fits[f"{r}{f}"] = {"validation": self.digest(sorted(val)), **{str(n): self.digest(train[:n]) for n in self.LEVELS}}
                    for model in ("M2", "TPG"):
                        folder = self.root / "downstream" / f"{name}_{model}_r{r}_f{f}_scratch_0"
                        folder.mkdir(parents=True)
                        buf = io.BytesIO()
                        np.savez(buf, features=np.array(self.space.names), people=np.array(test),
                                 row_person=np.concatenate([np.full(len(rows[k][3]), i) for i, k in enumerate(test)]),
                                 row_day=np.concatenate([rows[k][4] for k in test]),
                                 observed=np.ones((sum(len(rows[k][3]) for k in test), 3), bool),
                                 truth_clr=np.concatenate([rows[k][3] for k in test]).astype(np.float32))
                        (folder / "predictions.npz").write_bytes(buf.getvalue())
                        (folder / "audit.json").write_text(json.dumps({"archive_sha256": hashlib.sha256(buf.getvalue()).hexdigest()}))
            self.fits[name] = fits
            self.hm[name] = float(np.mean([LP.patient_mse(np.broadcast_to(rows[k][1].mean(0), rows[k][3].shape), rows[k][3])
                                           for r in range(3) for f in range(5) for k in cohort.roster(r, f)[2]]))
            for model in ("M2", "TPG"):
                for lv in self.LEVELS:
                    self.res.scratch[name, model, lv] = neural_records(rng, cohort.eligible())
                    for tag in PA.TAGS[1:]:
                        self.res.arm[name, model, tag, lv] = neural_records(rng, cohort.eligible())

    def tearDown(self):
        self.tmp.cleanup()

    def modules(self):
        def sheet(name, r, f):
            rows = LP.patient_rows(self.cohorts[name], self.space)
            return None, np.concatenate([rows[k][3] for k in self.cohorts[name].roster(r, f)[2]]), None
        ctx = SimpleNamespace(root=self.root, cohort=self.cohorts, space={n: self.space for n in self.cohorts},
                              manifest={n: {"report": {"rosters": {"fits": self.fits[n]}}} for n in self.cohorts}, sheet=sheet)
        fake = {"stats": SimpleNamespace(COHORTS=("HMP2", "MSK"), LEVELS={n: self.LEVELS for n in self.cohorts},
                                         Context=lambda root: ctx, load_all=lambda c, sensitivity: self.res),
                "downstream": SimpleNamespace(folder_for=lambda root, n, m, r, f, kind: Path(root) / "downstream" / f"{n}_{m}_r{r}_f{f}_{kind}"),
                "core": SimpleNamespace(digest=self.digest)}
        return mock.patch("submission.unified_abc_v1.common.module", side_effect=lambda n: fake[n])

    def test_entry_writes_once(self):
        out = Path(self.tmp.name) / "out" / "lme.json"
        with self.modules(), mock.patch.object(LP, "REFERENCE_HISTORY_MEAN", dict(self.hm)):
            LP.run(self.root, out)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(len(data["rows"]), 60)
            self.assertNotIn("k00", out.read_text(encoding="utf-8"))
            with self.assertRaises(FileExistsError):
                LP.run(self.root, out)
            with self.assertRaises(ValueError):
                LP.run(self.root, self.root / "inside.json")                    # never inside the run folder

    def test_entry_gate_before_fits(self):
        calls = {"n": 0}
        real = LP.fit

        def counted(*a, **k):
            calls["n"] += 1
            return real(*a, **k)
        wrong = dict(self.hm, MSK=self.hm["MSK"] * 1.01)
        with self.modules(), mock.patch.object(LP, "REFERENCE_HISTORY_MEAN", wrong), mock.patch.object(LP, "fit", counted):
            with self.assertRaisesRegex(ValueError, "History Mean"):
                LP.collect(self.root)
        self.assertEqual(calls["n"], 0)

    def test_entry_refuses_changed_archive(self):
        path = self.root / "downstream" / "MSK_TPG_r1_f2_scratch_0" / "predictions.npz"
        path.write_bytes(path.read_bytes() + b"x")
        with self.modules(), mock.patch.object(LP, "REFERENCE_HISTORY_MEAN", dict(self.hm)):
            with self.assertRaisesRegex(ValueError, "archive changed"):
                LP.collect(self.root)


class PairingRows(unittest.TestCase):
    names = ["a", "b", "other"]

    def setUp(self):
        rng = np.random.default_rng(0)
        self.targets = {k: (rng.normal(size=(2, 3)), np.sort(rng.choice(np.arange(60, 90), 2, replace=False))) for k in ("p1", "p2", "p3")}
        self.test = ["p1", "p2", "p3"]
        t = self.targets
        self.good = {"features": np.array(self.names), "people": np.array(self.test),
                     "row_person": np.concatenate([np.full(2, i) for i in range(3)]),
                     "row_day": np.concatenate([t[k][1] for k in self.test]),
                     "observed": np.ones((6, 3), bool),
                     "truth_clr": np.concatenate([t[k][0] for k in self.test]).astype(np.float32)}

    def test_rows(self):
        PA.check_rows(self.good, self.test, self.targets, self.names)
        tr = self.good["truth_clr"].copy()
        tr[[2, 3]] = tr[[3, 2]]                                                     # same rows, values swapped
        for bad in (dict(self.good, truth_clr=tr), dict(self.good, people=np.array(["p2", "p1", "p3"])),
                    dict(self.good, features=np.array(self.names[::-1])), dict(self.good, row_day=self.good["row_day"] + 1)):
            with self.assertRaises(ValueError):
                PA.check_rows(bad, self.test, self.targets, self.names)
        obs = self.good["observed"].copy()
        obs[0, 1] = False
        with self.assertRaises(ValueError):
            PA.check_rows(dict(self.good, observed=obs), self.test, self.targets, self.names)

    def test_roster(self):
        digest = lambda x: hashlib.sha256(json.dumps(list(x)).encode()).hexdigest()  # noqa: E731
        val, train = ["v2", "v1"], [f"t{i}" for i in range(10)]
        frozen = {"validation": digest(sorted(val)), "4": digest(train[:4]), "8": digest(train[:8])}
        PA.check_roster(frozen, val, train, [4, 8], digest)
        with self.assertRaises(ValueError):
            PA.check_roster(frozen, val, train[::-1], [4, 8], digest)
        with self.assertRaises(ValueError):
            PA.check_roster(frozen, ["v1", "v3"], train, [4, 8], digest)


def neural_records(rng, pids):
    return {p: {(r, s): float(rng.gamma(5.0)) for r in range(3) for s in range(3)} for p in pids}


def reference_records(rng, pids):
    return {p: {r: float(rng.gamma(5.0)) for r in range(3)} for p in pids}


class Pairing(unittest.TestCase):
    def test_algebra(self):
        rng = np.random.default_rng(7)
        pids = [f"q{i}" for i in range(5)]
        n, r = neural_records(rng, pids), reference_records(rng, pids)
        got, d, nm, rm = PA.pair(n, r)
        self.assertEqual(got, sorted(pids))
        for i, p in enumerate(got):
            per_seed = np.mean([n[p][rr, s] - r[p][rr] for rr in range(3) for s in range(3)])
            repeats = np.mean([np.mean([n[p][rr, s] for s in range(3)]) - r[p][rr] for rr in range(3)])
            self.assertAlmostEqual(d[i], per_seed)
            self.assertAlmostEqual(d[i], repeats)
            self.assertAlmostEqual(nm[i] - rm[i], d[i])

    def test_missing_records_refused(self):
        rng = np.random.default_rng(8)
        pids = ["a", "b"]
        n, r = neural_records(rng, pids), reference_records(rng, pids)
        bad = copy.deepcopy(n)
        del bad["a"][2, 1]
        with self.assertRaises(ValueError):
            PA.pair(bad, r)
        bad = copy.deepcopy(r)
        del bad["b"][0]
        with self.assertRaises(ValueError):
            PA.pair(n, bad)
        with self.assertRaises(ValueError):
            PA.pair(n, reference_records(rng, ["a", "c"]))
        bad = copy.deepcopy(n)
        bad["a"][0, 0] = float("inf")
        with self.assertRaises(ValueError):
            PA.pair(bad, r)

    def synthetic(self, zero=None):
        rng = np.random.default_rng(9)
        levels = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}
        pids = {"HMP2": [f"h{i:02d}" for i in range(20)], "MSK": [f"m{i:02d}" for i in range(25)]}
        neural, ref = {}, {}
        for c in levels:
            for lv in levels[c]:
                ref[c, lv] = reference_records(rng, pids[c])
                if zero == (c, lv):
                    ref[c, lv] = {p: {r: 0.0 for r in range(3)} for p in pids[c]}
                for m in ("M2", "TPG"):
                    for tag in PA.TAGS:
                        neural[c, m, tag, lv] = neural_records(rng, pids[c])
        return neural, ref

    def test_table(self):
        neural, ref = self.synthetic()
        out = LP.analyse(neural, ref, {"stub": True}, boot=300)
        rows = out["rows"]
        self.assertEqual(len(rows), 60)
        self.assertEqual(len({(r["cohort"], r["model"], r["comparison"], r["level"]) for r in rows}), 60)
        by = {(r["cohort"], r["model"], r["comparison"], r["level"]): r for r in rows}
        for (c, m, comp, lv), r in by.items():                                    # one LME for both architectures
            self.assertEqual(r["reference_macro_mse"], by[c, "TPG" if m == "M2" else "M2", comp, lv]["reference_macro_mse"])
        text = json.dumps(out)
        self.assertNotIn("h00", text)
        self.assertNotIn("m00", text)
        pids, d, nm, rm = PA.pair(neural["MSK", "M2", "B.P2", 32], ref["MSK", 32])
        idx = PA.draws(len(pids), 300, PA.SEED)
        want = [float(np.quantile(d[idx].mean(1) / rm[idx].mean(1), q)) for q in (.025, .975)]
        row = by["MSK", "M2", "B.P2 - LME", 32]
        self.assertEqual(row["relative_difference_ci95"], want)
        self.assertNotEqual(want, [float(np.quantile(d[idx].mean(1) / rm.mean(), q)) for q in (.025, .975)])
        self.assertAlmostEqual(row["share_neural_lower"], float(np.mean(d < 0)))
        self.assertAlmostEqual(row["relative_difference"], d.mean() / rm.mean())
        self.assertAlmostEqual(row["macro_difference"], row["neural_macro_mse"] - row["reference_macro_mse"])

    def test_share_is_strict(self):
        rng = np.random.default_rng(10)
        pids = [f"z{i}" for i in range(4)]
        n, r = neural_records(rng, pids), reference_records(rng, pids)
        r["z0"] = {rr: 2.0 for rr in range(3)}
        n["z0"] = {(rr, s): 2.0 for rr in range(3) for s in range(3)}
        n["z1"] = {(rr, s): 0.0 for rr in range(3) for s in range(3)}
        n["z2"] = {(rr, s): r["z2"][rr] + 1 for rr in range(3) for s in range(3)}
        n["z3"] = {(rr, s): r["z3"][rr] + 1 for rr in range(3) for s in range(3)}
        _, d, nm, rm = PA.pair(n, r)
        self.assertEqual(d[0], 0.0)
        self.assertEqual(PA.row_summary(d, nm, rm, PA.draws(4, 50))["share_neural_lower"], 0.25)

    def test_zero_denominator(self):
        neural, ref = self.synthetic(zero=("HMP2", 16))
        rows = {(r["cohort"], r["model"], r["comparison"], r["level"]): r for r in PA.table(neural, ref, "LME", boot=100)}
        r = rows["HMP2", "M2", "Scratch - LME", 16]
        self.assertIsNone(r["relative_difference"])
        self.assertIsNone(r["relative_difference_ci95"])
        self.assertEqual(r["relative_undefined_resamples"], 100)


if __name__ == "__main__":
    unittest.main()
