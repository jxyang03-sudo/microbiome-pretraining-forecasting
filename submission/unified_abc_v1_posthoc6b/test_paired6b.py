"""Synthetic tests of paired6b (no real data): python -B -m unittest submission.unified_abc_v1_posthoc6b.test_paired6b"""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc3 import pairing as PA
from submission.unified_abc_v1_posthoc6 import paired6 as P6, test_paired6 as T6
from submission.unified_abc_v1_posthoc6b import paired6b as P6B

OLD3 = tuple(P6.ARMS)


def fake_data(levels, ids, arms):
    return {(arm, lv): {p: {(r, s): 3.0 + (10.0 / lv) + (0 if arm == "Scratch" else -1.0 - 0.1 * arms.index(arm))
                            + ids.index(p) + 0.1 * r + 0.01 * s + 0.003 * ((r + s + ids.index(p)) % 3)
                            for r in range(3) for s in range(3)} for p in ids}
            for arm in ("Scratch", *arms) for lv in levels}


class Arms(unittest.TestCase):
    def test_four_arms(self):
        self.assertEqual(set(P6B.ARMS), {*P6.ARMS, "As15"})
        self.assertEqual(P6B.ARMS["As15"], (P6.A_ROOT, "A.P1.As15"))
        for k in P6.ARMS:
            self.assertEqual(P6B.ARMS[k], P6.ARMS[k])
        self.assertEqual(P6B.ALL[0], "Scratch")


class SameArithmetic(unittest.TestCase):
    """With the paired6 arms, the restated functions return exactly what paired6 returns."""

    def test_equivalence_matches_paired6(self):
        levels, ids = (1, 2, 4), ["a", "b", "c", "d", "e"]
        data = fake_data(levels, ids, list(P6B.ARMS))
        idx = np.random.default_rng(7).integers(0, len(ids), (300, len(ids)))
        old = P6.equivalence(data, levels, idx)
        new = P6B.equivalence(data, levels, idx, OLD3)
        self.assertEqual(json.dumps(old), json.dumps(new))
        four = P6B.equivalence(data, levels, idx, tuple(P6B.ARMS))
        self.assertEqual(len(four), 4 * 6)
        key = lambda r: (r["arm"], r["arm_level"], r["scratch_level"])  # noqa: E731
        self.assertEqual(sorted((r for r in four if r["arm"] != "As15"), key=key), sorted(old, key=key))
        self.assertEqual({r["arm"] for r in four} - set(OLD3), {"As15"})

    def test_reference_rows_match_paired6(self):
        ids = ["a", "b", "c", "d"]
        neural = {("C", "M", arm, lv): {p: {(r, s): 2.0 + i + 0.1 * r + 0.01 * s + 0.2 * P6B.ALL.index(arm)
                                            for r in range(3) for s in range(3)} for i, p in enumerate(ids)}
                  for arm in P6B.ALL for lv in (1, 2)}
        ref = {("C", lv): {p: {r: 1.0 + 0.05 * r for r in range(3)} for p in ids} for lv in (1, 2)}
        idx = {"C": (ids, PA.draws(4, 200, 5))}
        old_neural = {k: v for k, v in neural.items() if k[2] in P6.ALL}
        old = P6.reference_rows(old_neural, ref, "LME", idx)
        new = P6B.reference_rows(old_neural, ref, "LME", idx, P6.ALL)
        self.assertEqual(json.dumps(old), json.dumps(new))
        four = P6B.reference_rows(neural, ref, "LME", idx, P6B.ALL)
        self.assertEqual(len(four), 5 * 2)
        key = lambda r: (r["level"], r["comparison"])  # noqa: E731
        self.assertEqual(sorted((r for r in four if not r["comparison"].startswith("As15")), key=key),
                         sorted(old, key=key))
        self.assertEqual([r["comparison"] for r in four[:5]], [f"{a} - LME" for a in P6B.ALL])


class ReadingAs15(unittest.TestCase):
    def test_read_setting_with_two_arms(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            frozen, arms = T6.build(d / "x")
            # a second arm 'Y' written next to X with its own tag
            for r in range(3):
                for f in range(5):
                    for s in range(3):
                        src = arms["X"][0] / f"T_M_r{r}_f{f}_X_{s}"
                        a = dict(np.load(src / "predictions.npz"))
                        a = {k.replace("G.X", "G.Y"): (v + 0.25 if k.startswith("pred|") else v) for k, v in a.items()}
                        audit = json.loads((src / "audit.json").read_text(encoding="utf-8"))
                        audit = {k: v for k, v in audit.items() if k not in ("evaluated", "archive_sha256")}
                        T6.write_task(arms["X"][0] / f"T_M_r{r}_f{f}_Y_{s}", dict(audit, arm="Y", tag="G.Y"), a)
            two = {"X": arms["X"], "Y": (arms["X"][0], "G.Y")}
            data = P6.read_setting("T", "M", frozen, two)
            self.assertEqual(len(data["Y", 2]), 10)
            # X rows: squared error (0.5/lv)^2; Y rows: (0.5/lv + 0.25)^2
            self.assertAlmostEqual(data["Y", 2]["p1f0"][0, 0], (0.25 + 0.25) ** 2)
            self.assertAlmostEqual(data["X", 2]["p1f0"][0, 0], 0.25 ** 2)


def old_and_new(levels=(1, 2), ids=("a", "b", "c")):
    """A paired6-shaped record and its four-arm extension, built by the functions under test."""
    ids = list(ids)
    data = fake_data(levels, ids, list(P6B.ARMS))
    idx = np.random.default_rng(3).integers(0, len(ids), (100, len(ids)))
    neural = {("HMP2", m, arm, lv): data[arm, lv] for m in P6.MODELS for arm in P6B.ALL for lv in levels}
    ref = {("HMP2", lv): {p: {r: 1.0 + 0.01 * r for r in range(3)} for p in ids} for lv in levels}
    ridx = {"HMP2": (sorted(ids), PA.draws(len(ids), 100, 5))}

    def record(arms):
        order = ("Scratch", *arms)
        nn = {k: v for k, v in neural.items() if k[2] in order}
        rows = {"lme": {"x": 1.0}, "pooled_ridge": {"y": 2.0},
                "equivalence": {c: {m: P6B.equivalence(data, levels, idx, tuple(arms)) for m in P6.MODELS}
                                for c in P6.COHORTS},
                "versus_lme": P6B.reference_rows(nn, ref, "LME", ridx, order),
                "versus_pooled_ridge": P6B.reference_rows(nn, ref, "pooled ridge", ridx, order)}
        return json.loads(json.dumps(rows))
    return record(OLD3), record(tuple(P6B.ARMS))


class Gate(unittest.TestCase):
    def setUp(self):
        self.old, self.new = old_and_new(levels=(1, 2, 4, 8, 16))

    def test_passes(self):
        P6B.check_against_paired6(self.new, self.old, n_reference=10)

    def test_changed_old_row_stops(self):
        bad = copy.deepcopy(self.new)
        bad["versus_lme"][3]["macro_difference"] += 1e-6
        with self.assertRaisesRegex(ValueError, "differs from paired6"):
            P6B.check_against_paired6(bad, self.old, n_reference=10)
        bad = copy.deepcopy(self.new)
        bad["equivalence"]["MSK"]["TPG"][0]["macro_difference_ci95"][0] += 1e-6
        with self.assertRaisesRegex(ValueError, "differs from paired6"):
            P6B.check_against_paired6(bad, self.old, n_reference=10)

    def test_missing_old_row_stops(self):
        bad = copy.deepcopy(self.new)
        bad["versus_pooled_ridge"] = [r for r in bad["versus_pooled_ridge"] if r["comparison"] != "P2p - pooled ridge"]
        with self.assertRaises(ValueError):
            P6B.check_against_paired6(bad, self.old, n_reference=10)

    def test_extra_rows_of_other_arm_stop(self):
        bad = copy.deepcopy(self.new)
        bad["versus_lme"] = [dict(r, comparison=r["comparison"].replace("As15", "Af15")) for r in bad["versus_lme"]]
        with self.assertRaises(ValueError):
            P6B.check_against_paired6(bad, self.old, n_reference=10)

    def test_real_row_count_required(self):
        with self.assertRaisesRegex(ValueError, "20 rows"):
            P6B.check_against_paired6(self.new, self.old)

    def test_missing_new_equivalence_row_stops(self):
        bad = copy.deepcopy(self.new)
        rows = bad["equivalence"]["HMP2"]["M2"]
        rows.remove(next(r for r in rows if r["arm"] == "As15"))
        with self.assertRaisesRegex(ValueError, "extend paired6"):
            P6B.check_against_paired6(bad, self.old, n_reference=10)

    def test_changed_record_stops(self):
        bad = copy.deepcopy(self.new)
        bad["lme"]["x"] = 1.1
        with self.assertRaisesRegex(ValueError, "record differs"):
            P6B.check_against_paired6(bad, self.old, n_reference=10)

    def test_paired6_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "paired6.json"
            p.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "changed"):
                P6B.load_paired6(p)


class Output(unittest.TestCase):
    def test_refuses_existing_and_run_folders(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "paired6b.json"
            out.write_text("x", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                P6B.run(Path(d) / "root", out)
        with self.assertRaises(ValueError):
            P6B.run(Path("."), P6.A_ROOT / "x.json")


if __name__ == "__main__":
    unittest.main()
