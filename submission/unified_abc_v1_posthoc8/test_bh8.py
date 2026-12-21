"""Synthetic tests of bh8: python -B -m unittest submission.unified_abc_v1_posthoc8.test_bh8"""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.paper1_results_v1.build import bh
from submission.unified_abc_v1 import common as C
try:                                                     # the frozen copy (U1_PACKAGE) on the cluster, the development copy locally
    sign_flip = C.module("stats").sign_flip
except ModuleNotFoundError:
    from benchmarks.unified_abc_v1.stats import sign_flip
from submission.unified_abc_v1_posthoc6.paired6 import patient_mean
from submission.unified_abc_v1_posthoc8 import bh8 as B

OFFSET = {"Scratch": 0.0, "Ah15": -0.2, "As15": 0.15, "P2p": -0.3, "P1h15": 0.0}
N = {"HMP2": 12, "MSK": 15}


def fake_data(cohort, model, seed=0):
    rng = np.random.default_rng([seed, B.COHORTS.index(cohort), B.MODELS.index(model)])
    ids = [f"{cohort}{i:02d}" for i in range(N[cohort])]
    base = {p: 5 + rng.normal() ** 2 for p in ids}
    return {(arm, lv): {p: {(r, s): base[p] + OFFSET[arm] + rng.normal(0, .1) for r in range(3) for s in range(3)}
                        for p in ids} for arm in OFFSET for lv in B.LEVELS[cohort]}


def fake_checked(data):
    """checked_v2 layout built from the same data."""
    out = {}
    for line in B.LINES:
        for c in B.COHORTS:
            for m in B.MODELS:
                levels = {}
                for lv in B.LEVELS[c]:
                    rows = []
                    for a, b in B.LINES[line]:
                        d = B.differences(data[c, m], lv, a, b, patient_mean)
                        rows.append({"first": a, "second": b, "mean_difference": float(d.mean()), "ci95": [-1.0, 1.0],
                                     "relative_pct_of_scratch": 0.0, "share_first_better": float(np.mean(d < 0))})
                    levels[str(lv)] = {"n_test_patients": N[c], "contrasts": rows}
                out[line, c, m] = {"levels": levels}
    return out


class Family(unittest.TestCase):
    def test_size_and_order(self):
        rows = B.family()
        self.assertEqual(len(rows), 120)
        self.assertEqual(rows[0], ("HMP2", "A", 8, "M2", "Ah15", "As15"))
        self.assertEqual(rows[-1], ("MSK", "B", 128, "TPG", "P1h15", "Scratch"))
        self.assertEqual(sum(r[1] == "A" for r in rows), 60)


class Build(unittest.TestCase):
    def setUp(self):
        self.data = {(c, m): fake_data(c, m) for c in B.COHORTS for m in B.MODELS}
        self.checked = fake_checked(self.data)
        self.rows = B.build(lambda c, m: self.data[c, m], self.checked, sign_flip, bh, patient_mean)

    def test_p_and_q(self):
        self.assertEqual(len(self.rows), 120)
        p = np.array([r["p"] for r in self.rows])
        q = np.array([r["q_bh"] for r in self.rows])
        self.assertTrue(np.all((p >= 1 / 20001) & (p <= 1)))
        self.assertTrue(np.all(q >= p - 1e-15))
        np.testing.assert_allclose(q, bh(p))
        # a large shift gives p near the attainable floor (2 / 2**n for n patients); no shift gives a large p on average
        big = [r for r in self.rows if (r["first"], r["second"]) == ("P2p", "Scratch")]
        self.assertTrue(all(r["p"] < .005 for r in big))
        null = [r["p"] for r in self.rows if (r["first"], r["second"]) == ("P1h15", "Scratch")]
        self.assertGreater(np.mean(null), .2)

    def test_reproducible_and_row_seeded(self):
        again = B.build(lambda c, m: self.data[c, m], self.checked, sign_flip, bh, patient_mean)
        self.assertEqual(json.dumps(self.rows), json.dumps(again))
        r = self.rows[5]
        d = B.differences(self.data[r["cohort"], r["model"]], r["level"], r["first"], r["second"], patient_mean)
        self.assertEqual(r["p"], sign_flip(d, np.random.default_rng([B.SEED, 5])))

    def test_difference_is_patient_mean_difference(self):
        r = self.rows[0]
        data = self.data["HMP2", "M2"]
        want = np.mean([patient_mean(data["Ah15", 8][p]) - patient_mean(data["As15", 8][p]) for p in sorted(data["Scratch", 8])])
        self.assertAlmostEqual(r["mean_difference"], want, places=12)

    def test_gate_mean(self):
        bad = copy.deepcopy(self.checked)
        bad["B", "MSK", "TPG"]["levels"]["64"]["contrasts"][1]["mean_difference"] += 1e-6
        with self.assertRaises(ValueError):
            B.build(lambda c, m: self.data[c, m], bad, sign_flip, bh, patient_mean)

    def test_gate_share_and_count(self):
        bad = copy.deepcopy(self.checked)
        bad["A", "HMP2", "M2"]["levels"]["8"]["contrasts"][0]["share_first_better"] += 1 / 12
        with self.assertRaises(ValueError):
            B.build(lambda c, m: self.data[c, m], bad, sign_flip, bh, patient_mean)
        bad = copy.deepcopy(self.checked)
        bad["A", "HMP2", "M2"]["levels"]["8"]["n_test_patients"] = 11
        with self.assertRaises(ValueError):
            B.build(lambda c, m: self.data[c, m], bad, sign_flip, bh, patient_mean)

    def test_missing_or_duplicate_contrast(self):
        bad = copy.deepcopy(self.checked)
        rows = bad["A", "MSK", "M2"]["levels"]["16"]["contrasts"]
        rows.append(dict(rows[0]))
        with self.assertRaises(ValueError):
            B.build(lambda c, m: self.data[c, m], bad, sign_flip, bh, patient_mean)

    def test_patient_mismatch(self):
        data = copy.deepcopy(self.data)
        data["MSK", "M2"]["As15", 32].pop("MSK00")
        with self.assertRaises(ValueError):
            B.build(lambda c, m: data[c, m], self.checked, sign_flip, bh, patient_mean)


class Checked(unittest.TestCase):
    def test_sha_and_identity(self):
        with tempfile.TemporaryDirectory() as t:
            raw = json.dumps({"mode": "a", "cohort": "HMP2", "model": "M2", "levels": {}}).encode()
            (Path(t) / "a_HMP2_M2.json").write_bytes(raw)
            import hashlib
            good = {"a_HMP2_M2.json": hashlib.sha256(raw).hexdigest()}
            self.assertIn(("A", "HMP2", "M2"), B.read_checked(t, good))
            with self.assertRaises(ValueError):
                B.read_checked(t, {"a_HMP2_M2.json": "0" * 64})
            (Path(t) / "b_HMP2_M2.json").write_bytes(raw)          # content says mode a
            with self.assertRaises(ValueError):
                B.read_checked(t, {"b_HMP2_M2.json": hashlib.sha256(raw).hexdigest()})


if __name__ == "__main__":
    unittest.main()
