"""Tests of the full-context P2. Synthetic data only."""
import copy
import json
import os
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from submission.unified_abc_v1_p1mask.test_feasibility import world  # noqa: E402
from submission.unified_abc_v1_p1mask.test_pretrain_rate import frozen  # noqa: E402
from . import p2ctx as Q  # noqa: E402

K, PT, tasks = (C.module(x) for x in ("core", "pretrain", "tasks"))
torch.set_num_threads(2)
STEPS = 128


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, steps=STEPS)

    def make(self, context="full", audit=None, enc=None, **kw):
        return Q.P2Run(self.cohort, self.space, enc or self.enc, 0, audit or self.audit, context=context, **kw)


class Acceptance(Base):
    def test_past_context_reproduces_the_frozen_p2_arm(self):
        run = self.make(context="past")
        while run.running:
            run.advance()
        self.assertEqual(run.base, self.audit["baseline_losses"][0])
        for (s, v), t in zip(run.history, self.audit["trace"]):
            self.assertEqual(s, t[0])
            self.assertAlmostEqual(v, t[1] * self.audit["baseline_losses"][0], places=12)
        self.assertEqual(PT.state_digest(run.encoder), PT.state_digest(self.ref.nets[0].encoder_state()))
        self.assertEqual(run.cells, self.ref.cells[0])

    def test_replay_refuses_a_different_archive(self):
        bad = copy.deepcopy(self.audit)
        bad["trace"][0][1] *= 1.01
        run = self.make(context="past", audit=bad, check=False)
        with self.assertRaises(ValueError):
            while run.running:
                run.advance()
        bad = copy.deepcopy(self.audit)
        bad["baseline_losses"][0] *= 1.01
        with self.assertRaises(ValueError):
            self.make(context="past", audit=bad, check=False)
        self.make(audit=bad, check=False)                         # the full context is never compared with the archive

    def test_full_context_inputs(self):
        run = self.make(check=False)
        for step in (1, 2, run.plan.S + 3):
            b, rows, visits = run.batch(step)
            for i, (_, s, j, cut, _) in enumerate(rows):
                n = len(self.enc[s].weeks)
                self.assertEqual(visits[i], tuple(v for v in range(n) if v != j))
                self.assertNotIn(j, visits[i])
                self.assertEqual(int(b["visit_mask"][i].sum()), n - 1)
                self.assertEqual(int(b["q_mask"][i].sum()), 1)
                self.assertAlmostEqual(float(b["q_times"][i, 0]), float(self.enc[s].weeks[j]), places=5)
                np.testing.assert_array_equal(b["targets"][i, 0].numpy(), self.enc[s].Z[j])
        for (e, ex), (_, s, i, cut, _) in zip(run.panel.items[0], run.panel.audit):
            self.assertEqual(ex["inp"].tolist(), [v for v in range(len(self.enc[s].weeks)) if v != i])
            self.assertEqual(ex["query"].tolist(), [i])
        for (e, ex), (e2, ex2) in zip(run.panel.items[1], self.ref.panel.items[1]):  # P1 items untouched
            np.testing.assert_array_equal(ex["target_mask"], ex2["target_mask"])


class Leakage(Base):
    def outputs(self, enc, step=1):
        run = self.make(check=False, enc=enc)
        run.net.load_state_dict(self.ref.nets[0].state_dict())
        run.net.eval()
        b, rows, _ = run.batch(step)
        with torch.no_grad():
            return run.net.p2(b).numpy(), rows

    def perturbed(self, rows, which):
        enc = copy.deepcopy(self.enc)
        for _, s, j, cut, _ in rows:
            n = len(enc[s].weeks)
            idx = {"target": [j], "after": list(range(j + 1, n)), "between": list(range(cut + 1, j)), "history": [cut]}[which]
            Z = enc[s].Z.copy()
            Z[idx] += 3.0
            enc[s].Z = Z
        return enc

    def test_target_values_never_enter(self):
        base, rows = self.outputs(self.enc)
        got, _ = self.outputs(self.perturbed(rows, "target"))
        np.testing.assert_array_equal(got, base)
        self.assertTrue(any(j + 1 < len(self.enc[s].weeks) for _, s, j, _, _ in rows))
        for which in ("after", "between", "history"):
            if which == "between" and not any(c + 1 < j for _, _, j, c, _ in rows):
                continue
            got, _ = self.outputs(self.perturbed(rows, which))
            self.assertFalse(np.array_equal(got, base), which)

    def test_prediction_does_not_depend_on_other_examples(self):
        run = self.make(check=False)
        run.net.eval()
        b, rows, visits = run.batch(1)
        groups = {}
        for i, v in enumerate(visits):
            groups.setdefault(len(v), []).append(i)
        idx = max(groups.values(), key=len)
        self.assertGreater(len(idx), 1)
        with torch.no_grad():
            together = tasks.objective(run.net, PT.T.chunk(b, idx), True).numpy()
            for k, i in enumerate(idx):
                alone = tasks.objective(run.net, PT.T.chunk(b, [i]), True).numpy()[0]
                self.assertAlmostEqual(float(alone), float(together[k]), places=5)


class Identity(Base):
    def test_checks(self):
        for key, value in (("initial_sha256", ["x", "y"]), ("seeds", {"train": 1}), ("S", 1), ("transform", "x")):
            with self.assertRaises(ValueError, msg=key):
                self.make(audit=dict(copy.deepcopy(self.audit), **{key: value}), check=False)
        with self.assertRaises(ValueError):
            self.make(context="matched", check=False)
        with self.assertRaises(ValueError):
            Q.visits_for("full", 5, 2, 2)
        with self.assertRaises(ValueError):
            Q.example(self.enc, next(iter(self.enc)), (0, 1), 1)

    def test_execute_resume_and_load(self):
        make = lambda: self.make(stop_at=STEPS, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = Q.folder(d, 0), Q.folder(d + "/b", 0)
            self.assertEqual(Q.R.execute(make, one, {"e": 1}, 1e9), 0)
            self.assertEqual(Q.R.execute(make, two, {"e": 1}, 0.0), 75)
            self.assertEqual(Q.R.execute(make, two, {"e": 1}, 1e9), 0)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)
            a["frozen_common_step"] = STEPS
            (one / "audit.json").unlink()
            (one / "audit.json").write_text(json.dumps(a))
            state, _ = Q.load_encoder(d, 0, self.space)
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            a["context"] = "past"
            (one / "audit.json").unlink()
            (one / "audit.json").write_text(json.dumps(a))
            with self.assertRaises(ValueError):
                Q.load_encoder(d, 0, self.space)


if __name__ == "__main__":
    unittest.main()
