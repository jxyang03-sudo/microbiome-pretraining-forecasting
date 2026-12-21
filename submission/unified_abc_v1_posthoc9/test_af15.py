"""Synthetic tests of af15: python -B -m unittest submission.unified_abc_v1_posthoc9.test_af15"""
import copy
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc6.paired6 import patient_mean
from submission.unified_abc_v1_posthoc9 import af15 as A

OFFSET = {"Scratch": 0.0, "Ah15": -0.2, "As15": 0.15, "Af15": -0.25}
LEVELS = (8, 16, 32)


def fake(n=20, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"p{i:02d}" for i in range(n)]
    base = {p: 5 + rng.normal() ** 2 for p in ids}
    return {(arm, lv): {p: {(r, s): base[p] + OFFSET[arm] + rng.normal(0, .1) for r in range(3) for s in range(3)}
                        for p in ids} for arm in A.ARMS for lv in LEVELS}


def fig_data_reference(data, levels, boot=A.BOOT, seed=A.SEED):
    """The fig_data.py computation for mode a (arms Ah15, As15, Scratch), written out independently."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        pm = {a: np.array([np.mean([np.mean([data[a, lv][p][r, s] for s in range(3)]) for r in range(3)]) for p in ids])
              for a in ("Ah15", "As15", "Scratch")}
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for a in ("Ah15", "As15", "Scratch"):
            m = pm[a][idx].mean(1)
            row["macro_mse"][a] = [float(pm[a].mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
        for a, b in A.MAIN:
            d = pm[a] - pm[b]
            m = d[idx].mean(1)
            row["contrasts"].append({"first": a, "second": b, "mean_difference": float(d.mean()),
                                     "ci95": [float(np.quantile(m, .025)), float(np.quantile(m, .975))],
                                     "relative_pct_of_scratch": float(d.mean() / pm["Scratch"].mean() * 100),
                                     "share_first_better": float(np.mean(d < 0))})
        out[str(lv)] = row
    return {"levels": out}


class Summary(unittest.TestCase):
    def setUp(self):
        self.data = fake()
        self.rows = A.summarise(self.data, LEVELS, patient_mean, boot=300)
        self.ref = fig_data_reference(self.data, LEVELS, boot=300)

    def test_reproduces_fig_data(self):
        A.check_main(self.rows, self.ref)

    def test_new_contrasts(self):
        row = self.rows["8"]
        names = [(c["first"], c["second"]) for c in row["contrasts"]]
        self.assertEqual(names, [*A.MAIN, *A.NEW])
        c = row["contrasts"][3]
        ids = sorted(self.data["Scratch", 8])
        want = np.mean([patient_mean(self.data["Af15", 8][p]) - patient_mean(self.data["As15", 8][p]) for p in ids])
        self.assertAlmostEqual(c["mean_difference"], want, places=12)
        self.assertLess(c["ci95"][1], 0)
        self.assertLessEqual(c["relative_pct_ci95"][0], c["relative_pct_of_scratch"])
        self.assertIn("Af15", row["macro_mse"])

    def test_gate_catches_changes(self):
        bad = copy.deepcopy(self.ref)
        bad["levels"]["16"]["contrasts"][0]["ci95"][1] += 1e-9
        with self.assertRaises(ValueError):
            A.check_main(self.rows, bad)
        bad = copy.deepcopy(self.ref)
        bad["levels"]["32"]["macro_mse"]["As15"][0] += 1e-9
        with self.assertRaises(ValueError):
            A.check_main(self.rows, bad)

    def test_draws_depend_on_level_order_only(self):
        """Af15 is added without changing the draws of the main-line contrasts."""
        no_af = {k: v for k, v in self.data.items()}
        no_af.update({("Af15", lv): self.data["Ah15", lv] for lv in LEVELS})
        other = A.summarise(no_af, LEVELS, patient_mean, boot=300)
        A.check_main(other, self.ref)

    def test_patient_mismatch(self):
        data = copy.deepcopy(self.data)
        data["Af15", 16].pop("p03")
        with self.assertRaises(ValueError):
            A.summarise(data, LEVELS, patient_mean, boot=50)


if __name__ == "__main__":
    unittest.main()
