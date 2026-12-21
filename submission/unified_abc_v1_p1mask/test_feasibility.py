"""Tests of the P1 mask-rate feasibility check. Synthetic data only."""
import copy
import os
from types import SimpleNamespace
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from . import feasibility as V  # noqa: E402

synthetic, tasks, CO, K, PT = (C.module(x) for x in ("synthetic", "tasks", "cohorts", "core", "pretrain"))


def world(zeros=0.3, seed=3):
    """Synthetic MSK-like cohort with genuine zeros, its transformation and encodings."""
    cohort = synthetic.make(CO.MSK, seed=seed, taxa=20)
    rng = np.random.default_rng([91, seed])
    for p in cohort.pool.values():
        for s, (d, x) in list(p.segments.items()):
            x = x * (rng.random(x.shape) > zeros)
            x[np.arange(len(x)), x.argmax(1) if x.any() else 0] += 1e-3
            p.segments[s] = (d, x / x.sum(1, keepdims=True))
    space, enc = synthetic.encoded(cohort)
    return cohort, space, enc


def audits_for(cohort, space, enc, total=None, common=None):
    """Fake archived audits whose digests come from the frozen Plan.step (not from the code under test)."""
    train, val = PT.people_for(cohort, "main")
    panel = tasks.Panel("B", cohort, enc, val)
    out = {}
    for r in range(3):
        plan = tasks.Plan("B", cohort, enc, train, K.SEEDS[r])
        n = total or 2 * plan.S + 3
        stream, visits = K.digest([]), set()
        for step in range(1, n + 1):
            _, _, (audit, _) = plan.step(step)
            stream = K.digest([stream, audit])
            visits.update((s, j) for _, s, j, _, _ in audit)
        out[r] = {"comparison": "B", "model": "M2", "variant": "main", "repeat": r, "arms": ["P2", "P1"], "status": "stopped",
                  "transform": space.digest(), "panel": {"sha256": K.digest(panel.audit)}, "total_updates": n,
                  "common_step": common or plan.S + 1, "supervision_sha256": [stream, stream],
                  "target_visit_coverage": [len(visits), 0], "training_free": [None, panel.baselines(1, space)],
                  "baseline_losses": [1.0, 2.0], "trace": [[common or plan.S + 1, 0.5, 0.2 + 0.05 * r]]}
    return out


class Masks(unittest.TestCase):
    def test_count_matches_the_frozen_rule(self):
        self.assertEqual(V.REFERENCE, K.MASK)
        rng = np.random.default_rng(0)
        for w in range(3, 160):
            self.assertEqual(len(K.mask_columns(w, rng)), V.count(w, K.MASK))
        self.assertEqual(V.count(30, 0.05), 2)                   # the floor of two columns
        self.assertEqual(V.count(30, 0.50), 15)

    def test_nested_masks(self):
        for w in (8, 20, 41, 120):
            ref = K.mask_columns(w, np.random.default_rng(w))
            m = V.nested(ref, w, [0, w])
            np.testing.assert_array_equal(m[0.15], np.sort(ref))
            self.assertTrue(set(m[0.05]) <= set(m[0.15]) <= set(m[0.50]))
            self.assertTrue(set(m[0.15]) <= set(m[0.30]) and set(m[0.15]) <= set(m[0.80]))
            for r in V.ALL:
                self.assertEqual(len(m[r]), V.count(w, r))
                self.assertEqual(len(set(m[r].tolist())), len(m[r]))
            again = V.nested(ref, w, [0, w])
            for r in V.ALL:
                np.testing.assert_array_equal(m[r], again[r])
        draws = {tuple(V.nested(np.arange(18), 120, [0, n])[0.50]) for n in range(10)}
        self.assertGreater(len(draws), 1)
        with self.assertRaises(ValueError):
            V.nested(np.arange(5), 120, [0, 0])

    def test_reviewed_masks_are_unchanged(self):
        """The reviewed version drew 5% and 50% with stream keys 0 and 2; descriptive rates must not move them."""
        self.assertEqual([V.KEYS[r] for r in V.RATES], [0, 1, 2])
        self.assertEqual(len(set(V.KEYS.values())), len(V.KEYS))
        for w, key in ((20, [0, 3]), (120, [1, 2, 40, 7])):
            ref = np.sort(K.mask_columns(w, np.random.default_rng(w)))
            m = V.nested(ref, w, key)
            low = np.random.default_rng([V.SEED_NEST, *key, 0]).choice(ref, V.count(w, 0.05), replace=False)
            rest = np.setdiff1d(np.arange(w), ref)
            high = np.random.default_rng([V.SEED_NEST, *key, 2]).choice(rest, V.count(w, 0.50) - len(ref), replace=False)
            np.testing.assert_array_equal(m[0.05], np.sort(low))
            np.testing.assert_array_equal(m[0.50], np.sort(np.concatenate([ref, high])))


class PerTarget(unittest.TestCase):
    def test_describe_by_hand(self):
        det = np.array([1, 0, 1, 1, 0, 1], bool)
        clr = np.array([1.0, -2.0, 0.5, 0.3, -1.0, 1.2])
        others = np.array([[0, 0, 1, 0, 0, 0], [0, 1, 0, 0, 0, 0]], bool)
        d = V.describe(det, clr, others, [0, 1, 2])
        self.assertEqual(d["k"], 3)
        self.assertAlmostEqual(d["masked_detected"], 2 / 3)
        self.assertEqual(d["visible_detected"], 2)
        self.assertAlmostEqual(d["recoverable"], 1 / 2)
        self.assertAlmostEqual(d["offset"], abs(0.3 - 1.0 + 1.2) / 3)
        self.assertTrue(np.isnan(V.describe(det, clr, others, [1, 4])["recoverable"]))
        self.assertEqual(V.describe(det, clr, others[:0], [0, 2])["recoverable"], 0.0)
        self.assertAlmostEqual(V.describe(det, clr, others, [0, 2])["offset"], abs(-2.0 + 0.3 - 1.0 + 1.2) / 4)

    def test_frozen_references_are_reproduced(self):
        cohort, space, enc = world()
        panel = tasks.Panel("B", cohort, enc, PT.people_for(cohort, "main")[1])
        want = panel.baselines(1, space)
        got = {"training_mean": 0.0, "zero_sum": 0.0}
        for (e, ex), (_, s, i, _, cols), w in zip(panel.items[1], panel.audit, panel.weights, strict=True):
            r = V.references(e.Z[i].astype(float), cols, space)
            for key in got:
                got[key] += r[key] * w
        for key in got:
            self.assertAlmostEqual(got[key], want[key], places=12)

    def test_mean_total_is_exact_for_a_uniform_shift(self):
        _, space, _ = world()
        W, cols = space.width, np.array([1, 4, 7])
        clr = space.mean.copy()
        clr[cols] += 0.8
        clr[np.setdiff1d(np.arange(W), cols)] -= 0.8 * len(cols) / (W - len(cols))
        r = V.references((clr - space.mean) / space.sd, cols, space)
        self.assertAlmostEqual(r["mean_total"], 0.0, places=12)
        self.assertGreater(r["training_mean"], 0.0)

    def test_sd_weighted_correction_by_hand(self):
        sd, mean = np.array([1.0, 2.0, 1.0, 1.0]), np.array([0.5, -0.5, 0.2, -0.2])
        space = SimpleNamespace(sd=sd, mean=mean, to_clr=lambda z: np.asarray(z) * sd + mean)
        clr = np.array([1.5, 1.5, -1.0, -2.0])                 # masked total 3.0, masked means 0.0, gap 3.0
        z = (clr - mean) / sd
        r = V.references(z, [0, 1], space)
        even = np.array([1.5, 1.5 / 2.0])                       # gap / k / sd
        scaled = 3.0 * sd[:2] / (sd[:2] ** 2).sum()             # gap * sd / sum sd^2 = [0.6, 1.2]
        self.assertAlmostEqual(r["mean_total"], float(((even - z[:2]) ** 2).mean()))
        self.assertAlmostEqual(r["mean_total_sd"], float(((scaled - z[:2]) ** 2).mean()))
        for g in (even, scaled):                                # both meet the masked total in CLR
            self.assertAlmostEqual(float((g * sd[:2] + mean[:2]).sum()), 3.0)
        self.assertLess((scaled ** 2).sum(), (even ** 2).sum())  # the smaller correction in the standardised space

    def test_weighted_summary(self):
        rows = [{"k": 2, "masked_detected": 0.5, "visible_detected": 3, "recoverable": np.nan, "offset": 0.1},
                {"k": 4, "masked_detected": 1.0, "visible_detected": 9, "recoverable": 0.5, "offset": 0.3}]
        s = V.summary(rows, [0.25, 0.75])
        self.assertAlmostEqual(s["masked_detected"]["mean"], 0.875)
        self.assertAlmostEqual(s["recoverable"]["mean"], 0.5)
        self.assertEqual(s["recoverable"]["undefined"], 1)
        self.assertEqual(s["visible_detected"]["q50"], 9.0)
        s = V.summary([dict(rows[0], visible_detected=0), rows[1]], [0.25, 0.75])
        self.assertAlmostEqual(s["no_visible_detected"], 0.25)
        s = V.summary([dict(rows[0], visible_detected=1), rows[1]], [0.25, 0.75])
        self.assertEqual(s["no_visible_detected"], 0.0)


class Rebuild(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.audits = audits_for(cls.cohort, cls.space, cls.enc)

    def test_plan_rows_equal_the_frozen_step(self):
        train = PT.people_for(self.cohort, "main")[0]
        plan = tasks.Plan("B", self.cohort, self.enc, train, K.SEEDS[1])
        for step in range(1, 2 * plan.S + 3):
            want = plan.step(step)[2][0]
            got = [[k, s, int(j), int(c), cols.tolist()] for k, s, j, c, cols in V.plan_rows(plan, step)]
            self.assertEqual(got, want)

    def test_end_to_end(self):
        out = V.feasibility(self.cohort, self.space, self.enc, self.audits)
        self.assertEqual(out["counts"], {str(r): V.count(self.space.width, r) for r in V.ALL})
        for r in map(str, V.ALL):
            p = out["panel"]["rates"][r]
            self.assertEqual(p["inputs"]["k"]["max"], V.count(self.space.width, float(r)))
            for key in ("training_mean", "zero_sum", "mean_total", "mean_total_sd"):
                self.assertTrue(np.isfinite(p["references"][key]))
            self.assertTrue(0.0 <= p["inputs"]["no_visible_detected"] <= 1.0)
            for s in "012":
                self.assertGreater(out["training"][s][r]["targets"], 0)
        a = out["panel"]["rates"]
        self.assertLess(a["0.05"]["inputs"]["k"]["mean"], a["0.15"]["inputs"]["k"]["mean"])
        self.assertLess(a["0.5"]["inputs"]["visible_detected"]["mean"], a["0.15"]["inputs"]["visible_detected"]["mean"])
        self.assertLess(a["0.8"]["inputs"]["visible_detected"]["mean"], a["0.3"]["inputs"]["visible_detected"]["mean"])
        self.assertEqual(out["descriptive"], [0.3, 0.8])
        ref = a["0.15"]["references"]
        for g in out["gate"]["by_seed"]:
            p1 = 2.0 * (0.2 + 0.05 * g["repeat"])
            want = (ref["training_mean"] - ref["mean_total"]) / (ref["training_mean"] - p1) if p1 < ref["training_mean"] else None
            self.assertEqual(g["ratio"], want)

    def test_training_targets_stop_at_the_common_checkpoint(self):
        train = PT.people_for(self.cohort, "main")[0]
        plan = tasks.Plan("B", self.cohort, self.enc, train, K.SEEDS[0])
        a = self.audits[0]
        seg = V.segments(self.cohort, self.space, set(self.enc))
        got = V.training(plan, a, seg, self.space.width, 0)
        want = sum(len(plan.step(s)[2][0]) for s in range(1, a["common_step"] + 1))
        self.assertEqual(got["0.15"]["targets"], want)

    def test_tampering_is_refused(self):
        for path, value in ((("supervision_sha256",), ["x", "x"]), (("panel", "sha256"), "x"), (("transform",), "x"),
                            (("target_visit_coverage",), [1, 0]), (("arms",), ["P1", "P2"]), (("status",), "running")):
            bad = copy.deepcopy(self.audits)
            node = bad[1]
            for key in path[:-1]:
                node = node[key]
            node[path[-1]] = value
            with self.assertRaises(ValueError, msg=path):
                V.feasibility(self.cohort, self.space, self.enc, bad)
        bad = copy.deepcopy(self.audits)
        bad[2]["training_free"][1] = dict(bad[2]["training_free"][1], zero_sum=bad[2]["training_free"][1]["zero_sum"] + 1e-6)
        with self.assertRaises(ValueError):
            V.feasibility(self.cohort, self.space, self.enc, bad)


class Gate(unittest.TestCase):
    def audit(self, p1_norm, base=1.0, step=10):
        return {"common_step": step, "baseline_losses": [1.0, base], "trace": [[5, 1, 1], [step, 1, p1_norm]]}

    def test_gate_rule(self):
        ref = {"training_mean": 1.0, "mean_total": 0.6}
        g = V.gate({0: self.audit(0.5), 1: self.audit(0.45), 2: self.audit(0.3)}, ref)
        self.assertEqual([s["reached"] for s in g["by_seed"]], [True, True, False])
        self.assertAlmostEqual(g["by_seed"][0]["ratio"], 0.8)
        self.assertTrue(g["met"])
        g = V.gate({0: self.audit(0.5), 1: self.audit(1.2), 2: self.audit(0.3)}, ref)
        self.assertIsNone(g["by_seed"][1]["ratio"])
        self.assertFalse(g["met"])
        missing = dict(self.audit(0.5), common_step=7)
        with self.assertRaises(ValueError):
            V.gate({0: missing}, ref)


if __name__ == "__main__":
    unittest.main()
