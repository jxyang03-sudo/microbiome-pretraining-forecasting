"""Synthetic tests of paired6 (no real data): python -B -m unittest submission.unified_abc_v1_posthoc6.test_paired6"""
import ast
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from submission.unified_abc_v1_posthoc3 import pairing as PA
from submission.unified_abc_v1_posthoc6 import paired6 as P6, ridge as RG

LINEAR = Path("research_reports/unified_design_v1_20261129/linear_baselines_20261208/linear.py")
COPIED = ("GRID", "design", "_solve", "Ridge", "stack", "patient_mse", "fit_select")


def nodes(source):
    out = {}
    for n in ast.parse(source).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out[n.name] = ast.dump(n)
        elif isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            out[n.targets[0].id] = ast.dump(n)
    return out


def write_task(folder, audit, arrays):
    folder.mkdir(parents=True)
    np.savez(folder / "predictions.npz", **arrays)
    audit = dict(audit, evaluated=True, archive_sha256=hashlib.sha256((folder / "predictions.npz").read_bytes()).hexdigest())
    (folder / "audit.json").write_text(json.dumps(audit), encoding="utf-8")


def build(tmp, cohort="T", model="M", levels=(1, 2), bad=None):
    """45 Scratch tasks and 45 tasks of one arm 'X' (tag 'G.X'); prediction = truth + offset."""
    P6.LEVELS[cohort] = levels
    frozen, root = tmp / "frozen", tmp / "arm"
    truth = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0]])
    for r in range(3):
        for f in range(5):
            # each patient is tested in exactly one fold per repeat
            fixed = {"people": np.array([f"p1f{f}", f"p2f{f}"]), "row_person": np.array([0, 0, 1]), "truth_clr": truth,
                     "observed": np.ones_like(truth, bool), "features": np.array(["a", "b"])}
            for s in range(3):
                base = {"cohort": cohort, "model": model, "r": r, "f": f, "fingerprint": f"{r}{f}", "transform": "t",
                        "targets": "x", "n_test": 2, "n_train": 4, "n_val": 1}
                write_task(frozen / f"{cohort}_{model}_r{r}_f{f}_scratch_{s}", base,
                           {**fixed, **{f"pred|Scratch|{lv}": truth + 1.0 / lv for lv in levels}})
                arm_fixed = dict(fixed)
                if bad == (r, f, s):
                    arm_fixed["truth_clr"] = truth + 1e-3
                write_task(root / f"{cohort}_{model}_r{r}_f{f}_X_{s}", dict(base, arm="X", tag="G.X"),
                           {**arm_fixed, **{f"pred|G.X|{lv}": truth + 0.5 / lv for lv in levels}})
    return frozen, {"X": (root, "G.X")}


class Copy(unittest.TestCase):
    @unittest.skipUnless(LINEAR.exists(), "original linear.py not present")
    def test_same_source(self):
        a, b = nodes(LINEAR.read_text(encoding="utf-8")), nodes(Path(RG.__file__).read_text(encoding="utf-8"))
        for name in COPIED:
            self.assertEqual(a[name], b[name], name)

    def test_recovers_linear_rule(self):
        rng = np.random.default_rng(0)
        rows = []
        for _ in range(30):
            hd = np.sort(rng.choice(np.arange(-60, 0), 3, replace=False))
            X = RG.design(hd, rng.normal(size=(3, 5)), np.array([10, 30]))
            rows.append((X, 0.3 * X[..., 0] + 0.7 * X[..., 1] + 0.5 * X[..., 2] - 0.2 * X[..., 3] + np.arange(5) * 0.1))
        X, Y, w, _ = RG.stack(rows)
        m = RG.Ridge("pooled").fit(X, Y, w, 1e-9)
        self.assertLess(np.abs(m.predict(X) - Y).max(), 1e-6)


class Reading(unittest.TestCase):
    def test_values(self):
        with tempfile.TemporaryDirectory() as d:
            frozen, arms = build(Path(d))
            data = P6.read_setting("T", "M", frozen, arms)
        # p1 has rows 0, 1: squared error 1/lv^2 per cell
        self.assertAlmostEqual(data["Scratch", 2]["p1f3"][1, 2], 0.25)
        self.assertAlmostEqual(data["X", 1]["p2f0"][0, 0], 0.25)
        self.assertEqual(len(data["X", 2]["p2f4"]), 9)
        self.assertEqual(len(data["X", 2]), 10)

    def test_foreign_truth_stops(self):
        with tempfile.TemporaryDirectory() as d:
            frozen, arms = build(Path(d), bad=(2, 4, 1))
            with self.assertRaisesRegex(ValueError, "differ from Scratch"):
                P6.read_setting("T", "M", frozen, arms)

    def test_changed_archive_stops(self):
        with tempfile.TemporaryDirectory() as d:
            frozen, arms = build(Path(d))
            folder = arms["X"][0] / "T_M_r1_f1_X_0"
            np.savez(folder / "predictions.npz", people=np.array(["p1"]))
            with self.assertRaisesRegex(ValueError, "changed archive"):
                P6.read_setting("T", "M", frozen, arms)


def fake_data(levels, ids, value):
    return {(arm, lv): {p: {(r, s): value(arm, lv, p, r, s) for r in range(3) for s in range(3)} for p in ids}
            for arm in P6.ALL for lv in levels}


class Equivalence(unittest.TestCase):
    def test_rows(self):
        levels, ids = (1, 2, 4), ["a", "b", "c", "d"]
        val = lambda arm, lv, p, r, s: (10.0 / lv) + (0 if arm == "Scratch" else -1.0) + ids.index(p) + 0.1 * r + 0.01 * s
        data = fake_data(levels, ids, val)
        idx = np.random.default_rng(1).integers(0, 4, (200, 4))
        rows = P6.equivalence(data, levels, idx)
        self.assertEqual(len(rows), 3 * 6)
        r = next(x for x in rows if x["arm"] == "P2p" and x["arm_level"] == 1 and x["scratch_level"] == 2)
        self.assertAlmostEqual(r["macro_difference"], (10 - 1) - 5)            # 10/1 - 1 vs 10/2
        self.assertAlmostEqual(r["relative_difference"], 4 / np.mean([5 + i + 0.11 for i in range(4)]))
        self.assertEqual(r["share_arm_lower"], 0.0)
        same = next(x for x in rows if x["arm"] == "Ah15" and x["arm_level"] == 4 and x["scratch_level"] == 4)
        self.assertAlmostEqual(same["macro_difference"], -1.0)
        np.testing.assert_allclose(same["macro_difference_ci95"], [-1.0, -1.0])

    def test_incomplete_stops(self):
        data = fake_data((1,), ["a", "b"], lambda *a: 1.0)
        del data["P2p", 1]["b"][2, 2]
        with self.assertRaises(ValueError):
            P6.check_complete(data, P6.ALL, (1,))


class References(unittest.TestCase):
    def test_rows_and_scratch_gate(self):
        ids = ["a", "b", "c"]
        neural = {("C", "M", arm, 1): {p: {(r, s): 2.0 + i for r in range(3) for s in range(3)} for i, p in enumerate(ids)}
                  for arm in P6.ALL}
        ref = {("C", 1): {p: {r: 1.0 for r in range(3)} for p in ids}}
        idx = {"C": (ids, PA.draws(3, 100, 5))}
        rows = P6.reference_rows(neural, ref, "LME", idx)
        self.assertEqual([r["comparison"] for r in rows], [f"{a} - LME" for a in P6.ALL])
        self.assertAlmostEqual(rows[0]["macro_difference"], 2.0)
        self.assertTrue(P6.same({"x": [1.0, 2]}, {"x": [1.0 + 1e-12, 2]}))
        self.assertFalse(P6.same({"x": [1.0, 2]}, {"x": [1.001, 2]}))
        self.assertFalse(P6.same({"x": 1}, {"x": 1, "y": 2}))

    def test_scratch_deviation(self):
        f = {"a": {(0, 0): 1.0}}
        self.assertEqual(P6.check_scratch(f, {"a": {(0, 0): 1.0}}), 0.0)
        with self.assertRaises(ValueError):
            P6.check_scratch(f, {"a": {(0, 0): 1.1}})
        with self.assertRaises(ValueError):
            P6.check_scratch(f, {"b": {(0, 0): 1.0}})

    def test_pooled_gate(self):
        rec = {str(lv): {"per_repeat": v} for lv, v in P6.REFERENCE_POOLED["MSK"].items()}
        P6.check_pooled("MSK", rec, P6.LP.REFERENCE_HISTORY_MEAN["MSK"])
        with self.assertRaises(ValueError):
            P6.check_pooled("MSK", rec, P6.LP.REFERENCE_HISTORY_MEAN["MSK"] * 1.01)
        rec["8"]["per_repeat"] = [x * 1.001 for x in rec["8"]["per_repeat"]]
        with self.assertRaises(ValueError):
            P6.check_pooled("MSK", rec, P6.LP.REFERENCE_HISTORY_MEAN["MSK"])

    def test_ridge_errors(self):
        rng = np.random.default_rng(3)
        ids = [f"p{i}" for i in range(12)]
        rrows, lrows = {}, {}
        for k in ids:
            h, Y = rng.normal(size=(3, 4)), rng.normal(size=(2, 4))
            rrows[k] = (RG.design(np.array([-30, -20, -5]), h, np.array([10, 40])), Y)
            lrows[k] = (None, None, None, Y.copy(), None)
        folds = {(r, f): (ids[:2], ids[2:8], ids[8:] if f == 0 else []) for r in range(3) for f in range(1)}
        prep = {"folds": folds, "rows": lrows, "patients": 4}
        err, rec, hm = P6.ridge_errors(prep, rrows, [2, 4])
        self.assertEqual(sorted(err[2]), sorted(ids[8:]))
        self.assertEqual(set(rec), {"2", "4"})
        lrows["p9"] = (None, None, None, lrows["p9"][3] + 1, None)
        with self.assertRaises(ValueError):
            P6.ridge_errors(prep, rrows, [2])


if __name__ == "__main__":
    unittest.main()
