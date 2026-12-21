"""Synthetic tests of c_frozen: python -B -m unittest submission.unified_abc_v1_posthoc11.test_c_frozen"""
import copy
from pathlib import Path
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc6 import paired6 as P6
from submission.unified_abc_v1_posthoc9 import b_context as BC
from submission.unified_abc_v1_posthoc11 import c_frozen as CF

LEVELS = CF.LEVELS["MSK"]
PEOPLE = ["a", "b", "c", "d"]
OFFSET = {"Scratch": 0.0, "linked": -0.3, "single": -0.1, "linked_own": -0.28, "single_own": -0.12}


class FakeRuns:
    """Stands in for posthoc6.read: folder name -> (errors by tag and level, audit, fixed archive arrays)."""

    def __init__(self):
        self.changes = {}

    def __call__(self, folder):
        parts = Path(folder).name.split("_")
        c, m, r, f, s = parts[0], parts[1], int(parts[2][1:]), int(parts[3][1:]), int(parts[-1])
        kind = "_".join(parts[4:])
        people = [f"{f}{x}" for x in PEOPLE]
        audit = {"cohort": c, "model": m, "r": r, "f": f, "fingerprint": "x", "transform": "t", "targets": "g",
                 "n_test": 4, "n_train": 10, "n_val": 2, "kind": kind, "evaluated": True}
        fixed = {"truth_clr": np.zeros((4, 3)), "row_person": np.arange(4), "people": np.array(people)}
        if kind.startswith("scratch"):
            res = {"Scratch": {str(v): {p: 1.0 for p in people} for v in LEVELS}}
        else:
            res = {t: {lv: {p: 1.0 + 0.01 * (r + s) for p in people} for lv in lvs}
                   for t, lvs in CF.tag_levels(c).items()}
        fn = self.changes.get((kind, r, f, s))
        return fn(res, audit, fixed) if fn else (res, audit, fixed)


def read_fake(runs):
    return CF.read_setting("MSK", "TPG", "frozen", runs, P6.SAME_AUDIT)


def fake_data(n=20, seed=3):
    rng = np.random.default_rng(seed)
    ids = [f"p{i:02d}" for i in range(n)]
    base = {p: 5 + rng.normal() ** 2 for p in ids}
    out = {}
    for arm in CF.ARMS:
        for lv in LEVELS:
            if arm.endswith("_own") and lv not in CF.OWN_LEVELS:
                continue
            out[arm, lv] = {p: {(r, s): base[p] + OFFSET[arm] + rng.normal(0, .1) for r in range(3) for s in range(3)}
                            for p in ids}
    return out


def fig_data_scratch(data, levels, boot, seed=CF.SEED):
    """Scratch rows of fig_data.py, written out independently."""
    rng = np.random.default_rng(seed)
    out = {}
    for lv in sorted(levels):
        ids = sorted(data["Scratch", lv])
        x = np.array([np.mean([np.mean([data["Scratch", lv][p][r, s] for s in range(3)]) for r in range(3)]) for p in ids])
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        m = x[idx].mean(1)
        out[str(lv)] = {"n_test_patients": len(ids),
                        "macro_mse": {"Scratch": [float(x.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))]}}
    return {"levels": out}


class Reader(unittest.TestCase):
    def test_accepts_complete_runs(self):
        data = read_fake(FakeRuns())
        self.assertEqual(sorted(lv for a, lv in data if a == "linked_own"), [8, 64])
        self.assertEqual(sorted(lv for a, lv in data if a == "single"), list(LEVELS))
        self.assertEqual(len(data["Scratch", 128]), 20)
        self.assertEqual(len(data["single_own", 64]["3b"]), 9)

    def _refused(self, key, fn):
        runs = FakeRuns()
        runs.changes[key] = fn
        with self.assertRaises(ValueError):
            read_fake(runs)

    def test_wrong_kind_is_refused(self):
        self._refused(("main_C_1", 2, 3, 1), lambda res, audit, fixed: (res, dict(audit, kind="main_C_0"), fixed))
        self._refused(("scratch_2", 0, 0, 2), lambda res, audit, fixed: (res, dict(audit, kind="main_C_2"), fixed))

    def test_audit_or_archive_mismatch_is_refused(self):
        self._refused(("main_C_0", 1, 1, 0), lambda res, audit, fixed: (res, dict(audit, transform="u"), fixed))
        self._refused(("main_C_0", 1, 1, 0), lambda res, audit, fixed: (res, audit, dict(fixed, truth_clr=np.ones((4, 3)))))

    def test_tag_and_level_sets_are_checked(self):
        def drop_tag(res, audit, fixed):
            res = copy.deepcopy(res)
            res.pop("C.single.own")
            return res, audit, fixed

        def own_extra_level(res, audit, fixed):
            res = copy.deepcopy(res)
            res["C.linked.own"]["16"] = dict(res["C.linked.own"]["8"])
            return res, audit, fixed

        def main_missing_level(res, audit, fixed):
            res = copy.deepcopy(res)
            res["C.single"].pop("128")
            return res, audit, fixed
        self._refused(("main_C_2", 0, 4, 2), drop_tag)
        self._refused(("main_C_2", 0, 4, 2), own_extra_level)
        self._refused(("main_C_2", 0, 4, 2), main_missing_level)


class Summary(unittest.TestCase):
    def setUp(self):
        self.data = fake_data()
        self.rows = CF.summarise(self.data, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=300)

    def test_scratch_matches_fig_data_draws(self):
        CF.check_scratch(self.rows, fig_data_scratch(self.data, LEVELS, boot=300))

    def test_gate_catches_changes(self):
        ref = fig_data_scratch(self.data, LEVELS, boot=300)
        ref["levels"]["32"]["macro_mse"]["Scratch"][1] += 1e-9
        with self.assertRaises(ValueError):
            CF.check_scratch(self.rows, ref)

    def test_rows(self):
        self.assertEqual([(c["first"], c["second"]) for c in self.rows["16"]["contrasts"]], list(CF.MAIN))
        names = [(c["first"], c["second"]) for c in self.rows["64"]["contrasts"]]
        self.assertEqual(names, [*CF.MAIN, *CF.OWN])
        by = dict(zip(names, self.rows["64"]["contrasts"]))
        mm = self.rows["64"]["macro_mse"]
        self.assertAlmostEqual(by["linked", "single"]["mean_difference"], mm["linked"][0] - mm["single"][0], places=12)
        self.assertLess(by["linked", "single"]["ci95"][1], 0)
        self.assertNotIn("linked_own", self.rows["128"]["macro_mse"])

    def test_patient_mismatch(self):
        data = copy.deepcopy(self.data)
        data["single", 32].pop("p07")
        with self.assertRaises(ValueError):
            CF.summarise(data, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=50)


if __name__ == "__main__":
    unittest.main()
