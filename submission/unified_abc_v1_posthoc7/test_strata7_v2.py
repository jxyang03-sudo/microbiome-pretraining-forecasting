"""Synthetic tests of strata7_v2: python -B -m unittest submission.unified_abc_v1_posthoc7.test_strata7_v2"""
import json
from types import SimpleNamespace
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc7 import strata7 as S7, strata7_v2 as V


def fake_cohort():
    days = np.array([0, 5, 10, 20])
    x = np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 1.0], [1.0, 1.0]])
    people = {"a": SimpleNamespace(segments={"a": (days, x)}, stratum="all")}
    return SimpleNamespace(eligible=lambda: ["a"], down=people,
                           history_index=lambda d: np.flatnonzero(d <= 10), target_index=lambda d: np.flatnonzero(d > 10))


IDENTITY = SimpleNamespace(transform=lambda x: x, to_clr=lambda z: np.log(z) - np.log(z).mean(1, keepdims=True))


class Simple(unittest.TestCase):
    def test_errors(self):
        e = V.simple_errors(fake_cohort(), IDENTITY)["a"]
        c = IDENTITY.to_clr(np.array([[1.0, 1.0], [1.0, 3.0], [3.0, 1.0], [1.0, 1.0]]))
        self.assertAlmostEqual(e["history_mean"], float(((c[:3].mean(0) - c[3]) ** 2).mean()))
        self.assertAlmostEqual(e["last_observation"], float(((c[2] - c[3]) ** 2).mean()))

    def test_gate(self):
        err = {f"p{i}": {"history_mean": V.P6.LP.REFERENCE_HISTORY_MEAN["MSK"],
                         "last_observation": V.REFERENCE_LAST_OBSERVATION["MSK"]} for i in range(5)}
        V.check_simple("MSK", err)
        err["p0"] = {"history_mean": 1.0, "last_observation": 1.0}
        with self.assertRaises(ValueError):
            V.check_simple("MSK", err)


class Summaries(unittest.TestCase):
    def setUp(self):
        self.ids = [f"p{i:02d}" for i in range(45)]
        rng = np.random.default_rng(2)
        base = {p: 5 + rng.normal() ** 2 for p in self.ids}
        self.data = {(arm, lv): {p: {(r, s): base[p] - (0.3 if arm != "Scratch" else 0) for r in range(3) for s in range(3)}
                                 for p in self.ids} for arm in V.ARMS for lv in S7.LEVELS7}
        ref = {lv: {p: {r: base[p] - 0.1 for r in range(3)} for p in self.ids} for lv in S7.LEVELS7}
        self.lme, self.ridge = ref, ref
        self.simple = {p: {"history_mean": base[p] + 1.0, "last_observation": base[p] + 2.0} for p in self.ids}
        chars = {p: {"history_visits": float(i), "history_interval_median": float(i % 5), "bc_consecutive_history": float(i),
                     "bc_last_history_to_target": float(i), "diagnosis": "all"} for i, p in enumerate(self.ids)}
        self.strata = S7.stratifications(self.ids, chars, "MSK")

    def test_rows(self):
        err = {lv: V.errors_by_patient(self.ids, self.data, self.lme, self.ridge, self.simple, lv) for lv in S7.LEVELS7}
        out = V.summarise(self.ids, self.strata, err, "MSK", boot=200)
        g = out["8"]["bc_last_history_to_target"][0]
        self.assertEqual(g["patients"], 15)
        self.assertAlmostEqual(g["differences"]["P2p - history_mean"]["mean_difference"], -1.3)
        self.assertAlmostEqual(g["differences"]["Scratch - lme"]["mean_difference"], 0.1)
        self.assertEqual(g["differences"]["P2p - last_observation"]["share_arm_lower"], 1.0)
        a = out["64"]["all"]["absolute"]
        self.assertAlmostEqual(a["history_mean"]["mean"] - a["Scratch"]["mean"], 1.0)
        self.assertEqual(out, V.summarise(self.ids, self.strata, err, "MSK", boot=200))

    def test_incomplete_reference_stops(self):
        bad = {lv: dict(v) for lv, v in self.lme.items()}
        bad[8] = {p: v for p, v in bad[8].items() if p != "p00"}
        with self.assertRaises(ValueError):
            V.errors_by_patient(self.ids, self.data, bad, self.ridge, self.simple, 8)

    def test_strata_gate(self):
        published = json.loads(json.dumps({"cohorts": {"MSK": {"characteristics": {
            f: {"strata": info, **extra} for f, (_, info, extra) in self.strata.items()}}}}))   # an independent copy
        V.check_strata("MSK", self.strata, published)
        published["cohorts"]["MSK"]["characteristics"]["history_visits"]["strata"][0]["patients"] += 1
        with self.assertRaises(ValueError):
            V.check_strata("MSK", self.strata, published)


if __name__ == "__main__":
    unittest.main()
