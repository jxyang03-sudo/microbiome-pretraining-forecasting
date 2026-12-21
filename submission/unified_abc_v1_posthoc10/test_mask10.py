"""Synthetic tests of mask10: python -B -m unittest submission.unified_abc_v1_posthoc10.test_mask10"""
import copy
from pathlib import Path
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc6 import paired6 as P6
from submission.unified_abc_v1_posthoc9 import b_context as BC
from submission.unified_abc_v1_posthoc9.test_b_context import fig_data_reference
from submission.unified_abc_v1_posthoc10 import mask10 as M

OFFSET = {"Scratch": 0.0, "P2p": -0.3, "P1h15": -0.2, "P1h05": -0.22, "P1h50": -0.1}
LEVELS = M.LEVELS["HMP2"]
PEOPLE = ["a", "b", "c", "d"]


def fake_data(n=20, seed=1):
    rng = np.random.default_rng(seed)
    ids = [f"p{i:02d}" for i in range(n)]
    base = {p: 5 + rng.normal() ** 2 for p in ids}
    out = {}
    for arm in M.ARMS:
        for lv in LEVELS:
            if arm in M.MASK_ONLY and lv not in M.SUMMARY_LEVELS:
                continue
            out[arm, lv] = {p: {(r, s): base[p] + OFFSET[arm] + rng.normal(0, .1) for r in range(3) for s in range(3)}
                            for p in ids}
    return out


class FakeRuns:
    """Stands in for posthoc6.read: folder name -> (errors by tag and level, audit, fixed archive arrays)."""

    def __init__(self, cohort="HMP2", model="M2"):
        self.cohort, self.model, self.changes = cohort, model, {}

    def __call__(self, folder):
        name = Path(folder).name
        c, m, r, f, arm, s = name.split("_")
        r, f, s = int(r[1:]), int(f[1:]), int(s)
        audit = {"cohort": c, "model": m, "r": r, "f": f, "fingerprint": "x", "transform": "clr", "targets": 1,
                 "n_test": 4, "n_train": 10, "n_val": 2}
        people = [f"{f}{x}" for x in PEOPLE]                      # each patient is tested in one fold per repeat
        fixed = {"truth_clr": np.zeros((4, 3)), "row_person": np.arange(4), "people": np.array(people)}
        if arm == "scratch":
            tag, levels = "Scratch", [str(v) for v in LEVELS]
        else:
            tag, levels = M.ARM_TAGS[arm], M.arm_levels(c)[arm]
            audit.update(arm=arm, tag=tag)
        res = {tag: {lv: {p: 1.0 + 0.01 * (r + s) for p in people} for lv in levels}}
        for key, fn in self.changes.items():
            if key == (arm, r, f, s):
                res, audit, fixed = fn(res, audit, fixed)
        return res, audit, fixed


def read_fake(runs):
    return M.read_setting("HMP2", "M2", "frozen", "root", runs, P6.check_pair)


class Reader(unittest.TestCase):
    def test_accepts_complete_runs(self):
        data = read_fake(FakeRuns())
        self.assertEqual(sorted(lv for a, lv in data if a == "P1h05"), [8, 64])
        self.assertEqual(sorted(lv for a, lv in data if a == "P2p"), list(LEVELS))
        self.assertEqual(len(data["P1h50", 64]["2c"]), 9)
        self.assertEqual(len(data["Scratch", 16]), 20)

    def test_mask_arm_with_extra_level_is_refused(self):
        runs = FakeRuns()

        def extra(res, audit, fixed):
            res = copy.deepcopy(res)
            res["B.P1.P1h05"]["16"] = dict(res["B.P1.P1h05"]["8"])
            return res, audit, fixed
        runs.changes["P1h05", 1, 2, 0] = extra
        with self.assertRaises(ValueError):
            read_fake(runs)

    def test_main_arm_missing_level_is_refused(self):
        runs = FakeRuns()

        def drop(res, audit, fixed):
            res = copy.deepcopy(res)
            res["B.P2.P2p"].pop("32")
            return res, audit, fixed
        runs.changes["P2p", 0, 0, 1] = drop
        with self.assertRaises(ValueError):
            read_fake(runs)

    def test_changed_archive_rows_are_refused(self):
        runs = FakeRuns()

        def rows(res, audit, fixed):
            fixed = dict(fixed, truth_clr=np.ones((4, 3)))
            return res, audit, fixed
        runs.changes["P1h50", 2, 4, 2] = rows
        with self.assertRaises(ValueError):
            read_fake(runs)

    def test_wrong_tag_or_identity_is_refused(self):
        runs = FakeRuns()
        runs.changes["P1h05", 0, 3, 0] = lambda res, audit, fixed: (res, dict(audit, tag="B.P1.P1h15"), fixed)
        with self.assertRaises(ValueError):
            read_fake(runs)
        runs = FakeRuns()
        runs.changes["P1h50", 0, 3, 0] = lambda res, audit, fixed: ({"B.P1.P1h15": res["B.P1.P1h50"]}, audit, fixed)
        with self.assertRaises(ValueError):
            read_fake(runs)


class Summary(unittest.TestCase):
    def setUp(self):
        self.data = fake_data()
        self.rows = M.summarise(self.data, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=300)

    def test_reproduces_fig_data_draws_at_kept_levels(self):
        full = {k: v for k, v in self.data.items() if k[0] in ("P2p", "P1h15", "Scratch")}
        ref = fig_data_reference(full, LEVELS, boot=300)
        ref["levels"] = {lv: ref["levels"][lv] for lv in ("8", "64")}
        BC.check_main(self.rows, ref)
        self.assertEqual(sorted(self.rows, key=int), ["8", "64"])

    def test_skipping_levels_does_not_change_draws(self):
        """A summary of 64 alone, drawn over all levels, equals the 64 row drawn with nothing skipped."""
        alone = M.summarise(self.data, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=300, keep=(64,))
        self.assertEqual(alone["64"], self.rows["64"])
        wrong = M.summarise(self.data, (64,), P6.patient_mean, BC.contrast, BC.q, boot=300, keep=(64,))
        self.assertNotEqual(wrong["64"]["contrasts"][0]["ci95"], self.rows["64"]["contrasts"][0]["ci95"])

    def test_contrasts(self):
        row = self.rows["8"]
        names = [(c["first"], c["second"]) for c in row["contrasts"]]
        self.assertEqual(names, [*M.MAIN, *M.NEW])
        by = dict(zip(names, row["contrasts"]))
        mm = row["macro_mse"]
        self.assertAlmostEqual(by["P2p", "P1h05"]["mean_difference"], mm["P2p"][0] - mm["P1h05"][0], places=12)
        self.assertAlmostEqual(by["P1h50", "Scratch"]["relative_pct_of_scratch"],
                               (mm["P1h50"][0] - mm["Scratch"][0]) / mm["Scratch"][0] * 100, places=10)
        self.assertGreater(by["P1h50", "P1h15"]["ci95"][0], 0)

    def test_gate_catches_changes(self):
        full = {k: v for k, v in self.data.items() if k[0] in ("P2p", "P1h15", "Scratch")}
        ref = fig_data_reference(full, LEVELS, boot=300)
        ref["levels"] = {lv: ref["levels"][lv] for lv in ("8", "64")}
        bad = copy.deepcopy(ref)
        bad["levels"]["64"]["contrasts"][0]["ci95"][0] += 1e-9
        with self.assertRaises(ValueError):
            BC.check_main(self.rows, bad)

    def test_patient_mismatch(self):
        data = copy.deepcopy(self.data)
        data["P1h05", 64].pop("p03")
        with self.assertRaises(ValueError):
            M.summarise(data, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=50)


if __name__ == "__main__":
    unittest.main()
