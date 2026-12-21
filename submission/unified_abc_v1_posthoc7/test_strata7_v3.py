"""Synthetic tests of strata7_v3: python -B -m unittest submission.unified_abc_v1_posthoc7.test_strata7_v3"""
import json
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc7 import strata7 as S7, strata7_v2 as V2, strata7_v3 as V

OFFSET = {"Scratch": 0.0, "Ah15": -0.2, "As15": 0.15, "P2p": -0.3, "P1h15": -0.1}


class Summaries(unittest.TestCase):
    def setUp(self):
        self.ids = [f"p{i:02d}" for i in range(45)]
        rng = np.random.default_rng(3)
        base = {p: 5 + rng.normal() ** 2 for p in self.ids}
        noise = {(arm, p): rng.normal(0, 0.05) for arm in V.ARMS for p in self.ids}
        self.data = {(arm, lv): {p: {(r, s): base[p] + OFFSET[arm] + noise[arm, p] for r in range(3) for s in range(3)}
                                 for p in self.ids} for arm in V.ARMS for lv in S7.LEVELS7}
        ref = {lv: {p: {r: base[p] - 0.1 for r in range(3)} for p in self.ids} for lv in S7.LEVELS7}
        self.lme, self.ridge = ref, ref
        self.simple = {p: {"history_mean": base[p] + 1.0, "last_observation": base[p] + 2.0} for p in self.ids}
        chars = {p: {"history_visits": float(i), "history_interval_median": float(i % 5), "bc_consecutive_history": float(i),
                     "bc_last_history_to_target": float(i), "diagnosis": "all"} for i, p in enumerate(self.ids)}
        self.strata = S7.stratifications(self.ids, chars, "MSK")
        self.err = {lv: V.errors_by_patient(self.ids, self.data, self.lme, self.ridge, self.simple, lv)
                    for lv in S7.LEVELS7}
        self.out = {"M2": V.summarise(self.ids, self.strata, self.err, "MSK", boot=200)}

    def test_as15_rows(self):
        g = self.out["M2"]["8"]["bc_last_history_to_target"][0]
        self.assertEqual(g["patients"], 15)
        self.assertIn("As15", g["absolute"])
        sel = self.strata["bc_last_history_to_target"][0] == 0
        want = float((self.err[8]["As15"][sel] - self.err[8]["history_mean"][sel]).mean())
        self.assertAlmostEqual(g["differences"]["As15 - history_mean"]["mean_difference"], want)
        self.assertEqual(len(g["differences"]), len(V.ARMS) * len(V.REFS))

    def test_reproduces_v2(self):
        v2 = {lv: V2.errors_by_patient(self.ids, self.data, self.lme, self.ridge, self.simple, lv) for lv in S7.LEVELS7}
        published = json.loads(json.dumps({"cohorts": {"MSK": {"models": {
            "M2": V2.summarise(self.ids, self.strata, v2, "MSK", boot=200)}}}}))
        V.check_v2("MSK", self.out, published)
        published["cohorts"]["MSK"]["models"]["M2"]["8"]["all"]["differences"]["P2p - lme"]["mean_difference"] += 1e-3
        with self.assertRaises(ValueError):
            V.check_v2("MSK", self.out, published)

    def test_as15_gate(self):
        v1 = json.loads(json.dumps({"cohorts": {"MSK": {"models": {
            "M2": S7.summarise_setting(self.data, self.ids, self.strata, "MSK", boot=50)}}}}))
        V.check_as15("MSK", {"M2": self.err}, self.strata, v1)
        v1["cohorts"]["MSK"]["models"]["M2"]["64"]["As15 - Scratch"]["history_visits"]["strata"][1]["mean_difference"] += 1e-4
        with self.assertRaises(ValueError):
            V.check_as15("MSK", {"M2": self.err}, self.strata, v1)

    def test_strip_leaves_input(self):
        before = json.dumps(self.out, sort_keys=True)
        stripped = V.strip(self.out)
        self.assertEqual(before, json.dumps(self.out, sort_keys=True))
        self.assertNotIn("As15", json.dumps(stripped))

    def test_incomplete_arm_stops(self):
        bad = dict(self.data)
        bad["As15", 8] = {p: v for p, v in bad["As15", 8].items() if p != "p00"}
        with self.assertRaises(KeyError):
            V.errors_by_patient(self.ids, bad, self.lme, self.ridge, self.simple, 8)

    def test_deterministic(self):
        self.assertEqual(self.out["M2"], V.summarise(self.ids, self.strata, self.err, "MSK", boot=200))


if __name__ == "__main__":
    unittest.main()
