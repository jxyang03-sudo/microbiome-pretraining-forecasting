"""Tests of the own-best A cells. Synthetic data only; the frozen paired A run is advanced for real. The stopping rule is
shortened (minimum amount, interval, patience) as in the frozen tests, identically for the frozen run and the cells."""
import copy
import json
import os
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from . import ahist as A  # noqa: E402

K, PT, tasks, synthetic, CO, stopping = (C.module(x) for x in ("core", "pretrain", "tasks", "synthetic", "cohorts", "stopping"))
torch.set_num_threads(2)
SHORT = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(stopping.PairedStop, "interval", 16),
         mock.patch.object(stopping.PairedStop, "patience", 48)]


def small_world(seed=3):
    cohort = synthetic.make(CO.MSK, seed=seed, taxa=12, n_pool=60)
    space, enc = synthetic.encoded(cohort)
    return cohort, space, enc


def hmp2_world(seed=3):
    cohort = synthetic.make(CO.HMP2, seed=seed, taxa=12, n_pool=60)
    space, enc = synthetic.encoded(cohort)
    return cohort, space, enc


def frozen(cohort, space, enc, model, repeat=0):
    """The frozen paired A run of `model` run to its stop and an archive-like audit."""
    run = PT.Run(cohort, space, enc, "A", model, repeat)
    while run.running:
        run.advance()
    audit = {"comparison": "A", "model": model, "variant": "main", "repeat": repeat, "arms": ["linked", "single"],
             "sampling_seed": K.SEEDS[repeat], "transform": space.digest(), "status": run.stop.status, "S": run.plan.S,
             "total_updates": run.step, "common_step": run.stop.best_step, "supervision_sha256": list(run.stream),
             "panel": {"sha256": K.digest(run.panel.audit)}, "seeds": run.seeds, "initial_sha256": list(run.initial),
             "baseline_losses": list(run.stop.base), "trace": [list(t) for t in run.stop.history]}
    return run, json.loads(json.dumps(audit))


def finish(run):
    while run.running:
        run.advance()
    return run


class Base(unittest.TestCase):
    model = "M2"
    make_world = staticmethod(small_world)

    @classmethod
    def setUpClass(cls):
        for p in SHORT:
            p.start()
        cls.cohort, cls.space, cls.enc = cls.make_world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, cls.model)

    @classmethod
    def tearDownClass(cls):
        for p in SHORT:
            p.stop()

    def make(self, arm, audit=None, enc=None, **kw):
        return A.ARun(self.cohort, self.space, enc or self.enc, self.model, 0, audit or self.audit, arm, **kw)


class Rule(Base):
    def test_rows_are_those_of_the_frozen_plan(self):
        plan = self.ref.plan
        for step in (1, 2, plan.S, plan.S + 1, 3 * plan.S + 5):
            self.assertEqual(A.rows_audit(A.plan_rows(plan, step)), plan.step(step)[2][0])
            self.assertEqual(plan.step(step)[2][0], plan.step(step)[2][1])
        A.check_plan(plan, self.audit)
        bad = dict(self.audit, supervision_sha256=["x", "x"])
        with self.assertRaises(ValueError):
            A.check_plan(plan, bad)

    def test_inputs(self):
        run = self.make("Ah15", check=False, stop_at=1)
        full = self.make("Af15", check=False, stop_at=1)
        for step in (1, 5, 40):
            b, rows, visits = run.batch(step)
            bf, rows_f, visits_f = full.batch(step)
            self.assertEqual(A.rows_audit(rows), A.rows_audit(rows_f))
            for (_, s, i, _), v, vf in zip(rows, visits, visits_f):
                self.assertEqual(v, tuple(range(i + 1)))
                self.assertEqual(vf, run.plan.context[s])
            self.assertEqual(int(b["target_mask"].sum()), int(bf["target_mask"].sum()))   # same questions
        targets = {i for s, i in {t for g in run.plan.groups[0].values() for t in g}}
        self.assertIn(0, targets)                                       # first visits are targets, as in A
        self.assertIn(1, targets)
        for (_, ex), (_, exf), row in zip(run.panel.items[0], full.panel.items[0], run.panel.audit):
            self.assertEqual(ex["inp"].tolist(), list(range(row[2] + 1)))
            np.testing.assert_array_equal(ex["target_mask"], exf["target_mask"])
        for (_, ex), (_, ref) in zip(full.panel.items[0], self.ref.panel.items[0]):
            self.assertEqual(ex["inp"].tolist(), ref["inp"].tolist())
            np.testing.assert_array_equal(ex["target_mask"], ref["target_mask"])
        self.assertEqual(run.full, self.ref.plan.full[0])
        split = self.make("As15", check=False, stop_at=1)
        for (e, ex), (er, ref) in zip(split.panel.items[1], self.ref.panel.items[1]):
            self.assertEqual((e.pid, e.weeks.tolist(), ex["inp"].tolist()), (er.pid, er.weeks.tolist(), ref["inp"].tolist()))
            np.testing.assert_array_equal(ex["target_mask"], ref["target_mask"])
        bs, rows_s, _ = split.batch(5)
        self.assertEqual(A.rows_audit(rows_s), A.rows_audit(full.batch(5)[1]))
        self.assertEqual(len(bs["pids"]), len(rows_s))
        self.assertTrue(all(int(m) == 1 for m in bs["visit_mask"].sum(1)))      # every split input is one visit

    def test_frozen_input_follows_the_frozen_arm(self):
        for cell, a in (("Af15", 0), ("As15", 1)):
            run = finish(self.make(cell, check=cell == "Af15"))
            self.assertEqual(run.arm, a)
            self.assertEqual(run.base, self.audit["baseline_losses"][a])
            # a cell trained alone may stop before the end of the paired archive; every archived point it reaches must agree
            archived = {t[0]: t[1 + a] for t in self.audit["trace"] if t[0] <= run.step}
            overlap = [(s, v / run.base) for s, v in run.history if s in archived]
            self.assertEqual(len(overlap), len(archived))
            for s, v in overlap:
                self.assertAlmostEqual(v, archived[s], places=12)
            self.assertEqual(run.compared, len([s for s, _ in run.history if s <= self.audit["total_updates"]]))
            if run.step < self.audit["total_updates"]:
                self.assertEqual(run.stop.status, "stopped")
                continue
            eligible = [(h[1], h[0]) for h in run.stop.history if h[0] <= self.audit["total_updates"] and run.stop.eligible(h[0])]
            self.assertEqual(min(eligible)[1], self.ref.stop.arm_best[a][1])
            if run.best[0] <= self.audit["total_updates"]:
                own = self.ref.keep[f"own{a}"]
                self.assertEqual(run.best[0], own[0])
                self.assertEqual(PT.state_digest(run.best[1]), PT.state_digest(own[1]))
            self.assertIn(run.stop.status, ("stopped", "budget-truncated"))

    def test_best_step_and_stop_follow_the_frozen_rule(self):
        run = finish(self.make("Ah15", check=False))
        again = stopping.PairedStop(run.plan.S, [run.base, run.base])
        again.cover(0, run.stop.covered_at[0])
        again.cover(1, run.stop.covered_at[1])
        for s, v in run.history:
            status, _, _ = again.feed(s, [v, v])
        self.assertEqual((status, again.best_step, again.best), (run.stop.status, run.stop.best_step, run.stop.best))
        self.assertEqual(run.history[-1][0], run.step)
        eligible = [(v, s) for s, v in run.history if s >= stopping.MIN_STEPS and s >= run.stop.covered_at[0]]
        self.assertEqual(run.best[0], min(eligible)[1])
        short = finish(self.make("Ah15", check=False, stop_at=run.best[0]))
        self.assertEqual(PT.state_digest(short.net.encoder_state()), PT.state_digest(run.best[1]))
        self.assertEqual(run.compared, 0)                                 # the new input is never compared

    def test_replay_refuses_a_different_archive(self):
        bad = copy.deepcopy(self.audit)
        bad["trace"][0][1] *= 1.01
        with self.assertRaises(ValueError):
            finish(self.make("Af15", audit=bad, check=False))
        finish(self.make("Ah15", audit=bad, check=False, stop_at=32))
        bad = copy.deepcopy(self.audit)
        bad["baseline_losses"][0] *= 1.01
        with self.assertRaises(ValueError):
            self.make("Af15", audit=bad, check=False)
        bad = copy.deepcopy(self.audit)
        del bad["trace"][1]
        with self.assertRaises(ValueError):
            finish(self.make("Af15", audit=bad, check=False))

    def test_credential(self):
        run = finish(self.make("Af15", check=False, stop_at=32))
        split = finish(self.make("As15", check=False, stop_at=32))
        good = {"setting": ["MSK", "M2"], "comparison": "A", "repeat": 0, "entry": {"frozen_audit": "f", "code": {"a": "1"}},
                "Af15": {"baseline": run.base, "archived_baseline": self.audit["baseline_losses"][0], "compared": run.compared,
                         "points": [[st, v, A.archived(self.audit, st, 0)] for st, v in run.history]},
                "As15": {"baseline": split.base, "archived_baseline": self.audit["baseline_losses"][1], "compared": split.compared,
                         "points": [[st, v, A.archived(self.audit, st, 1)] for st, v in split.history]}}
        self.assertEqual((run.compared, split.compared), (2, 2))
        A.check_credential(good, "MSK", "M2", 0, "f", {"a": "1"}, 1e-4)

        def bad(**kw):
            c = copy.deepcopy(good)
            for k, v in kw.items():
                if k == "pts":
                    c["Af15"]["points"] = v
                    c["Af15"]["compared"] = len(v)
                else:
                    c[k] = v
            return c
        for cred, args in ((good, ("MSK", "M2", 1, "f", {"a": "1"})), (good, ("MSK", "TPG", 0, "f", {"a": "1"})),
                           (good, ("MSK", "M2", 0, "g", {"a": "1"})), (good, ("MSK", "M2", 0, "f", {"a": "2"})),
                           (bad(comparison="B"), ("MSK", "M2", 0, "f", {"a": "1"})),
                           (bad(pts=good["Af15"]["points"][:1]), ("MSK", "M2", 0, "f", {"a": "1"})),
                           (bad(pts=[[16, 1.0, None], [32, 1.0, None]]), ("MSK", "M2", 0, "f", {"a": "1"})),
                           (bad(pts=[[p[0], p[1] * 1.01, p[2]] for p in good["Af15"]["points"]]), ("MSK", "M2", 0, "f", {"a": "1"})),
                           ({k: v for k, v in good.items() if k != "As15"}, ("MSK", "M2", 0, "f", {"a": "1"}))):
            with self.assertRaises((ValueError, KeyError)):
                A.check_credential(cred, *args, 1e-4)

    def test_execute_resume_and_load(self):
        make = lambda: self.make("Ah15", check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = A.folder(d, "MSK", "M2", "Ah15", 0), A.folder(d + "/b", "MSK", "M2", "Ah15", 0)
            self.assertEqual(A.execute(make, one, {"e": 1}, 1e9), 0)
            slices = 0
            while A.execute(make, two, {"e": 1}, 0.0) == 75:
                slices += 1
            self.assertGreater(slices, 2)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)
            self.assertEqual((a["arm"], a["comparison"], a["context"], a["status"]), ("Ah15", "A", "history", "stopped"))
            self.assertEqual(a["encoder"][0], a["best_step"])
            state, _ = A.load_encoder(d, "MSK", "M2", "Ah15", 0, self.space)
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            for key, value in (("model", "TPG"), ("arm", "Af15"), ("repeat", 1), ("comparison", "B"),
                               ("best_step", a["best_step"] + 16), ("status", "running")):
                (one / "audit.json").unlink()
                (one / "audit.json").write_text(json.dumps(dict(a, **{key: value})))
                with self.assertRaises(ValueError, msg=key):
                    A.load_encoder(d, "MSK", "M2", "Ah15", 0, self.space)

    def test_identity(self):
        for key, value in (("initial_sha256", ["x", "y"]), ("seeds", {"train": 1}), ("S", 1), ("transform", "x"), ("model", "TPG"),
                           ("status", "running"), ("arms", ["P2", "P1"]), ("comparison", "B")):
            with self.assertRaises(ValueError, msg=key):
                self.make("Ah15", audit=dict(copy.deepcopy(self.audit), **{key: value}), check=False)
        with self.assertRaises(ValueError):
            self.make("Ax15", check=False)
        with self.assertRaises(ValueError):
            self.make("Ah15", check=False).restore(dict(self.make("Ah15", check=False, stop_at=16).state(), identity={"x": 1}))
        self.assertEqual(set(A.CELLS), {"Af15", "Ah15", "As15"})
        self.assertEqual(len(A.SETTINGS), 4)
        with self.assertRaises(ValueError):
            A.visits_for("history", 3, 3)
        self.assertEqual(A.visits_for("history", 4, 0), (0,))


class TPGLeakage(Base):
    model = "TPG"

    def outputs(self, arm, enc):
        run = self.make(arm, enc=enc, check=False)
        run.net.load_state_dict(self.ref.nets[0].state_dict())
        run.net.eval()
        b, rows, _ = run.batch(1)
        with torch.no_grad():
            return run.net.p1(b).numpy(), rows

    def perturbed(self, rows, which):
        enc = copy.deepcopy(self.enc)
        for _, s, i, cols in rows:
            n = len(enc[s].weeks)
            Z = enc[s].Z.copy()
            if which == "visible":
                Z[i, np.setdiff1d(np.arange(Z.shape[1]), cols)] += 3.0
            else:
                Z[{"after": list(range(i + 1, n)), "before": list(range(i))}[which]] += 3.0
            enc[s].Z = Z
        return enc

    def test_leakage(self):
        base, rows = self.outputs("Ah15", self.enc)
        self.assertTrue(any(i + 1 < len(self.enc[s].weeks) for _, s, i, _ in rows))
        self.assertTrue(any(i > 0 for _, s, i, _ in rows))
        np.testing.assert_array_equal(self.outputs("Ah15", self.perturbed(rows, "after"))[0], base)
        for which in ("before", "visible"):
            self.assertFalse(np.array_equal(self.outputs("Ah15", self.perturbed(rows, which))[0], base), which)
        full, _ = self.outputs("Af15", self.enc)
        self.assertFalse(np.array_equal(self.outputs("Af15", self.perturbed(rows, "after"))[0], full))

    def test_frozen_input_follows_the_frozen_arm(self):
        Rule.test_frozen_input_follows_the_frozen_arm(self)


class HMP2(Base):
    model = "TPG"
    make_world = staticmethod(hmp2_world)

    def test_frozen_input_follows_the_frozen_arm(self):
        Rule.test_frozen_input_follows_the_frozen_arm(self)

    def test_best_step_and_stop_follow_the_frozen_rule(self):
        Rule.test_best_step_and_stop_follow_the_frozen_rule(self)


if __name__ == "__main__":
    unittest.main()
