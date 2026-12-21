"""Synthetic tests of strata7 (no real data): python -B -m unittest submission.unified_abc_v1_posthoc7.test_strata7"""
from types import SimpleNamespace
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc7 import strata7 as S


class Groups(unittest.TestCase):
    def test_tertiles_and_ties(self):
        v = np.r_[np.arange(30), np.arange(30, 60), np.arange(60, 90)].astype(float)
        lab, _ = S.tertile_groups(v)
        self.assertEqual(np.bincount(lab).tolist(), [30, 30, 30])
        self.assertTrue(np.all(np.diff(lab[np.argsort(v)]) >= 0))
        tied = np.r_[np.full(20, 3.0), np.full(60, 4.0), np.full(20, 5.0)]
        lab, _ = S.tertile_groups(tied)
        for x in (3.0, 4.0, 5.0):
            self.assertEqual(len(set(lab[tied == x].tolist())), 1)      # tied values share a stratum

    def test_small_stratum_merges(self):
        v = np.r_[np.full(10, 1.0), np.full(80, 2.0), np.full(10, 9.0)]
        lab, _ = S.tertile_groups(v)
        self.assertGreaterEqual(np.bincount(lab).min(), S.MIN_GROUP)
        self.assertEqual(lab[0], 0)

    def test_single_value_one_stratum(self):
        lab, _ = S.tertile_groups(np.ones(40))
        self.assertEqual(set(lab.tolist()), {0})


class Characteristics(unittest.TestCase):
    def fake(self):
        params = SimpleNamespace(history=(0, 10), target=(11, 100))
        days = np.array([0, 4, 10, 20, 30])
        x = np.array([[1., 0.], [1., 1.], [0., 1.], [1., 1.], [1., 0.]])
        people = {"a": SimpleNamespace(segments={"a": (days, x)}, stratum="CD")}
        cohort = SimpleNamespace(eligible=lambda: ["a"], down=people,
                                 history_index=lambda d: np.flatnonzero((d >= 0) & (d <= 10)),
                                 target_index=lambda d: np.flatnonzero((d >= 11) & (d <= 100)), params=params)
        space = SimpleNamespace(compose=lambda x: x / x.sum(1, keepdims=True))
        return cohort, space

    def test_definitions(self):
        c = S.characteristics(*self.fake())["a"]
        self.assertEqual(c["history_visits"], 3.0)
        self.assertEqual(c["history_interval_median"], 5.0)
        # consecutive: (1,0)->(.5,.5): 0.5; (.5,.5)->(0,1): 0.5
        self.assertAlmostEqual(c["bc_consecutive_history"], 0.5)
        # last history (0,1) to targets (.5,.5) and (1,0): 0.5 and 1.0
        self.assertAlmostEqual(c["bc_last_history_to_target"], 0.75)
        self.assertEqual(c["diagnosis"], "CD")

    def test_gate(self):
        chars = {f"p{i}": {**{f: S.REFERENCE_MEANS["MSK"][f] for f in S.FEATURES}, "diagnosis": "all"} for i in range(210)}
        S.check_characteristics("MSK", chars)
        chars["p0"] = dict(chars["p0"], history_visits=99.0)
        with self.assertRaises(ValueError):
            S.check_characteristics("MSK", chars)


class Summaries(unittest.TestCase):
    def test_rows(self):
        rng = np.random.default_rng(0)
        ids = [f"p{i:02d}" for i in range(60)]
        base = {p: 5 + rng.normal() ** 2 for p in ids}
        effect = {p: -0.1 if i < 30 else -0.5 for i, p in enumerate(ids)}       # larger benefit in the upper half
        data = {}
        for arm in S.ALL7:
            for lv in S.LEVELS7:
                data[arm, lv] = {p: {(r, s): base[p] + (0 if arm == "Scratch" else effect[p]) for r in range(3) for s in range(3)}
                                 for p in ids}
        chars = {p: {"history_visits": float(i), "history_interval_median": 1.0, "bc_consecutive_history": float(i % 7),
                     "bc_last_history_to_target": float(i), "diagnosis": "CD" if i % 2 else "UC"} for i, p in enumerate(ids)}
        strata = S.stratifications(ids, chars, "HMP2")
        out = S.summarise_setting(data, ids, strata, "HMP2", boot=300)
        row = out["8"]["P2p - Scratch"]
        self.assertAlmostEqual(row["all"]["mean_difference"], -0.3)
        hv = row["history_visits"]
        self.assertEqual([g["patients"] for g in hv["strata"]], [20, 20, 20])
        self.assertAlmostEqual(hv["strata"][0]["mean_difference"], -0.1)
        self.assertAlmostEqual(hv["strata"][2]["mean_difference"], -0.5)
        self.assertAlmostEqual(hv["last_minus_first_stratum"]["last_minus_first"], -0.4)
        self.assertEqual(len(row["history_interval_median"]["strata"]), 1)
        self.assertIsNone(row["history_interval_median"]["last_minus_first_stratum"])
        self.assertEqual([g["label"] for g in row["diagnosis"]["strata"]], ["CD", "UC"])
        self.assertIsNone(row["diagnosis"]["last_minus_first_stratum"])
        self.assertAlmostEqual(out["64"]["Ah15 - As15"]["all"]["mean_difference"], 0.0)
        again = S.summarise_setting(data, ids, strata, "HMP2", boot=300)
        self.assertEqual(again, out)                                           # deterministic draws


if __name__ == "__main__":
    unittest.main()
