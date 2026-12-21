"""Synthetic tests of b_context: python -B -m unittest submission.unified_abc_v1_posthoc9.test_b_context"""
import copy
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc6.paired6 import patient_mean
from submission.unified_abc_v1_posthoc9 import b_context as B

OFFSET = {"Scratch": 0.0, "P2p": -0.3, "P1h15": -0.2, "P2f": -0.35, "P1f15": -0.15}
LEVELS = (8, 16, 32)


def fake(n=20, seed=1):
    rng = np.random.default_rng(seed)
    ids = [f"p{i:02d}" for i in range(n)]
    base = {p: 5 + rng.normal() ** 2 for p in ids}
    return {(arm, lv): {p: {(r, s): base[p] + OFFSET[arm] + rng.normal(0, .1) for r in range(3) for s in range(3)}
                        for p in ids} for arm in B.ARMS for lv in LEVELS}


def fig_data_reference(data, levels, boot, seed=B.SEED):
    """fig_data.py mode b (P2p, P1h15, Scratch), written out independently."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        pm = {a: np.array([np.mean([np.mean([data[a, lv][p][r, s] for s in range(3)]) for r in range(3)]) for p in ids])
              for a in ("P2p", "P1h15", "Scratch")}
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        row = {"n_test_patients": len(ids), "macro_mse": {}, "contrasts": []}
        for a in ("P2p", "P1h15", "Scratch"):
            m = pm[a][idx].mean(1)
            row["macro_mse"][a] = [float(pm[a].mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]
        for a, b in B.MAIN:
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
        self.rows = B.summarise(self.data, LEVELS, patient_mean, boot=300)
        self.ref = fig_data_reference(self.data, LEVELS, boot=300)

    def test_reproduces_fig_data(self):
        B.check_main(self.rows, self.ref)

    def test_contrast_list_and_did(self):
        row = self.rows["16"]
        names = [(c["first"], c["second"]) for c in row["contrasts"]]
        self.assertEqual(names[:8], [*B.MAIN, *B.NEW])
        self.assertEqual(names[8], ("P2f - P1f15", "P2p - P1h15"))
        by = {k: c for k, c in zip(names, row["contrasts"])}
        did = by["P2f - P1f15", "P2p - P1h15"]["mean_difference"]
        want = by["P2f", "P1f15"]["mean_difference"] - by["P2p", "P1h15"]["mean_difference"]
        self.assertAlmostEqual(did, want, places=12)
        self.assertLess(by["P2f", "P1f15"]["ci95"][1], 0)

    def test_gate_catches_changes(self):
        bad = copy.deepcopy(self.ref)
        bad["levels"]["8"]["contrasts"][2]["share_first_better"] += 0.05
        with self.assertRaises(ValueError):
            B.check_main(self.rows, bad)
        bad = copy.deepcopy(self.ref)
        bad["levels"]["32"]["macro_mse"]["P2p"][2] += 1e-9
        with self.assertRaises(ValueError):
            B.check_main(self.rows, bad)

    def test_patient_mismatch(self):
        data = copy.deepcopy(self.data)
        data["P1f15", 8].pop("p05")
        with self.assertRaises(ValueError):
            B.summarise(data, LEVELS, patient_mean, boot=50)


if __name__ == "__main__":
    unittest.main()
