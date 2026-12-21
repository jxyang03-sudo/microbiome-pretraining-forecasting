"""Tests of the own-best grid cells. Synthetic data only; the frozen paired B run is advanced for real. The stopping rule is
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
from submission.unified_abc_v1_p1mask.test_feasibility import world  # noqa: E402
from submission.unified_abc_v1_p1ctx_grid import grid as G  # noqa: E402
from submission.unified_abc_v1_p1mask import feasibility as V, pretrain_rate as R  # noqa: E402
from . import own as O  # noqa: E402

K, PT, tasks, synthetic, CO, stopping = (C.module(x) for x in ("core", "pretrain", "tasks", "synthetic", "cohorts", "stopping"))
torch.set_num_threads(2)
SHORT = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(stopping.PairedStop, "interval", 16),
         mock.patch.object(stopping.PairedStop, "patience", 48)]


def frozen(cohort, space, enc, model, repeat=0):
    """The frozen paired B run of `model` run to its stop and an archive-like audit."""
    run = PT.Run(cohort, space, enc, "B", model, repeat)
    while run.running:
        run.advance()
    audit = {"comparison": "B", "model": model, "variant": "main", "repeat": repeat, "arms": ["P2", "P1"],
             "sampling_seed": K.SEEDS[repeat], "transform": space.digest(), "status": run.stop.status, "S": run.plan.S,
             "total_updates": run.step, "common_step": run.stop.best_step, "supervision_sha256": list(run.stream),
             "panel": {"sha256": K.digest(run.panel.audit)}, "seeds": run.seeds, "initial_sha256": list(run.initial),
             "baseline_losses": list(run.stop.base), "trace": [list(t) for t in run.stop.history]}
    return run, json.loads(json.dumps(audit))


def hmp2_world(seed=3):
    cohort = synthetic.make(CO.HMP2, seed=seed, taxa=20)
    space, enc = synthetic.encoded(cohort)
    return cohort, space, enc


def finish(run):
    while run.running:
        run.advance()
    return run


class Base(unittest.TestCase):
    model = "M2"
    make_world = staticmethod(world)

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
        return O.OwnRun(self.cohort, self.space, enc or self.enc, self.model, 0, audit or self.audit, arm, **kw)


class Rule(Base):
    def test_frozen_inputs_follow_the_frozen_arms(self):
        for arm in ("P1f15", "P2p"):
            run = finish(self.make(arm))
            a = run.arm
            self.assertEqual(run.base, self.audit["baseline_losses"][a])
            archived = {t[0]: t[1 + a] for t in self.audit["trace"]}
            overlap = [(s, v / run.base) for s, v in run.history if s in archived]
            self.assertEqual(len(overlap), len(archived))                     # every archived point was reached and matched
            for s, v in overlap:
                self.assertAlmostEqual(v, archived[s], places=12)
            # own best within the frozen window = the frozen arm's own best
            eligible = [(h[1], h[0]) for h in run.stop.history if h[0] <= self.audit["total_updates"] and run.stop.eligible(h[0])]
            self.assertEqual(min(eligible)[1], self.ref.stop.arm_best[a][1])
            if run.best[0] <= self.audit["total_updates"]:
                own = self.ref.keep[f"own{a}"]
                self.assertEqual(run.best[0], own[0])
                self.assertEqual(PT.state_digest(run.best[1]), PT.state_digest(own[1]))
            self.assertEqual(run.stop.status, "stopped")

    def test_best_step_and_stop_follow_the_frozen_rule(self):
        for arm in ("P1h15", "P1s15", "P2f"):
            run = finish(self.make(arm, check=False))
            again = stopping.PairedStop(run.plan.S, [run.base, run.base])
            again.cover(0, run.stop.covered_at[0])
            again.cover(1, run.stop.covered_at[1])
            for s, v in run.history:
                status, _, _ = again.feed(s, [v, v])
            self.assertEqual((status, again.best_step, again.best), (run.stop.status, run.stop.best_step, run.stop.best), arm)
            self.assertEqual(run.history[-1][0], run.step)
            eligible = [(v, s) for s, v in run.history if s >= stopping.MIN_STEPS and s >= run.stop.covered_at[0]]
            self.assertEqual(run.best[0], min(eligible)[1])
            short = finish(self.make(arm, check=False, stop_at=run.best[0]))   # the kept encoder is the one at the best step
            self.assertEqual(PT.state_digest(short.net.encoder_state()), PT.state_digest(run.best[1]))
            self.assertEqual(run.result()[0], run.best[0])

    def test_training_equals_the_fixed_budget_cells(self):
        for arm in O.GRID:
            task, context = O.ARMS[arm]
            a = finish(self.make(arm, check=False, stop_at=48))
            b = finish(G.CtxRun(self.cohort, self.space, self.enc, self.model, 0, dict(self.audit, common_step=48), task, context,
                                check=False))
            self.assertEqual(a.history[-1], b.history[-1], arm)
            self.assertEqual((a.cells, a.stream, a.inputs), (b.cells, b.stream, b.inputs), arm)
            self.assertEqual(PT.state_digest(a.net.encoder_state()), PT.state_digest(b.encoder), arm)

    def test_replay_refuses_a_different_archive(self):
        bad = copy.deepcopy(self.audit)
        bad["trace"][0][2] *= 1.01
        with self.assertRaises(ValueError):
            finish(self.make("P1f15", audit=bad, check=False))
        finish(self.make("P1h15", audit=bad, check=False, stop_at=32))         # other inputs are never compared
        bad = copy.deepcopy(self.audit)
        bad["baseline_losses"][0] *= 1.01
        with self.assertRaises(ValueError):
            self.make("P2p", audit=bad, check=False)

    def test_mask_rate_cells(self):
        """5% and 50%: nested around the frozen columns with the keys of the mask-rate supplement; same training as there."""
        for arm, rate in O.RATE.items():
            run = self.make(arm, check=False, stop_at=48)
            ref = self.make("P1f15", check=False, stop_at=48)
            for step in (1, 7):
                _, rows, visits, cols = run.batch(step)
                _, _, _, base = ref.batch(step)
                for pos, (c, b, (*_, frozen)) in enumerate(zip(cols, base, rows)):
                    np.testing.assert_array_equal(b, frozen)
                    np.testing.assert_array_equal(c, V.nested(frozen, self.space.width, [1, 0, step, pos])[rate])
                    self.assertEqual(set(c) <= set(b), rate < 0.15)
                    self.assertEqual(len(c), V.count(self.space.width, rate))
            self.assertFalse(run.replay)
            finish(run)
            old = R.RateRun(self.cohort, self.space, self.enc, 0, rate, dict(self.audit, common_step=48), check=False)
            finish_old = old
            while finish_old.running:
                finish_old.advance()
            self.assertEqual(PT.state_digest(run.net.encoder_state()), PT.state_digest(old.encoder), arm)
            self.assertEqual((run.cells, run.stream, run.masks), (old.cells, old.stream, old.masks), arm)
            self.assertEqual(run.panel_masks, old.panel_masks, arm)
            self.assertEqual(run.compared, 0)

    def test_archive_coverage(self):
        run = finish(self.make("P1f15", check=False))
        inside = [st for st, _ in run.history if st <= self.audit["total_updates"]]
        self.assertEqual(run.compared, len(inside))
        self.assertEqual(run.beyond, next((st for st, _ in run.history if st > self.audit["total_updates"]), None))
        new = finish(self.make("P1h15", check=False))
        self.assertEqual(new.compared, 0)                                     # other inputs are never compared
        bad = copy.deepcopy(self.audit)
        del bad["trace"][1]                                                    # a point missing inside the archived range
        with self.assertRaises(ValueError):
            finish(self.make("P1f15", audit=bad, check=False))
        finish(self.make("P1h15", audit=bad, check=False, stop_at=64))

    def test_credential(self):
        run = finish(self.make("P1f15", check=False, stop_at=32))
        good = {"setting": ["MSK", "M2"], "task": "P1", "repeat": 0, "entry": {"frozen_audit": "f", "code": {"a": "1"}},
                "P1f15": {"baseline": run.base, "archived_baseline": self.audit["baseline_losses"][1], "compared": run.compared,
                          "points": [[st, v, O.archived(self.audit, "P1", st)] for st, v in run.history]}}
        self.assertEqual(run.compared, 2)
        O.check_credential(good, "MSK", "M2", "P1", 0, "f", {"a": "1"}, 1e-4)
        def bad(**kw):
            c = copy.deepcopy(good)
            for k, v in kw.items():
                if k == "pts":
                    c["P1f15"]["points"] = v
                    c["P1f15"]["compared"] = len(v)
                else:
                    c[k] = v
            return c
        for cred, args in ((good, ("MSK", "M2", "P1", 1, "f", {"a": "1"})), (good, ("MSK", "TPG", "P1", 0, "f", {"a": "1"})),
                           (good, ("MSK", "M2", "P2", 0, "f", {"a": "1"})), (good, ("MSK", "M2", "P1", 0, "g", {"a": "1"})),
                           (good, ("MSK", "M2", "P1", 0, "f", {"a": "2"})),
                           (bad(pts=good["P1f15"]["points"][:1]), ("MSK", "M2", "P1", 0, "f", {"a": "1"})),
                           (bad(pts=[[16, 1.0, None], [32, 1.0, None]]), ("MSK", "M2", "P1", 0, "f", {"a": "1"})),
                           (bad(pts=[[p[0], p[1] * 1.01, p[2]] for p in good["P1f15"]["points"]]), ("MSK", "M2", "P1", 0, "f", {"a": "1"}))):
            with self.assertRaises((ValueError, KeyError)):
                O.check_credential(cred, *args, 1e-4)

    def test_execute_resume_and_load(self):
        make = lambda: self.make("P2f", check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = O.folder(d, "MSK", "M2", "P2f", 0), O.folder(d + "/b", "MSK", "M2", "P2f", 0)
            self.assertEqual(O.execute(make, one, {"e": 1}, 1e9), 0)
            slices = 0
            while O.execute(make, two, {"e": 1}, 0.0) == 75:
                slices += 1
            self.assertGreater(slices, 2)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)
            self.assertEqual((a["arm"], a["task"], a["context"], a["status"]), ("P2f", "P2", "full", "stopped"))
            self.assertEqual(a["encoder"][0], a["best_step"])
            self.assertLess(a["best_step"], a["updates"])
            state, _ = O.load_encoder(d, "MSK", "M2", "P2f", 0, self.space)
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            for key, value in (("model", "TPG"), ("arm", "P2p"), ("repeat", 1), ("best_step", a["best_step"] + 16),
                               ("status", "running")):
                (one / "audit.json").unlink()
                (one / "audit.json").write_text(json.dumps(dict(a, **{key: value})))
                with self.assertRaises(ValueError, msg=key):
                    O.load_encoder(d, "MSK", "M2", "P2f", 0, self.space)

    def test_identity(self):
        for key, value in (("initial_sha256", ["x", "y"]), ("seeds", {"train": 1}), ("S", 1), ("transform", "x"), ("model", "TPG"),
                           ("status", "running")):
            with self.assertRaises(ValueError, msg=key):
                self.make("P1h15", audit=dict(copy.deepcopy(self.audit), **{key: value}), check=False)
        with self.assertRaises(ValueError):
            self.make("P1m15", check=False)
        with self.assertRaises(ValueError):
            O.OwnRun(self.cohort, self.space, self.enc, "M2", 0, self.audit, "P2f", check=False).restore(
                dict(self.make("P2f", check=False, stop_at=16).state(), identity={"x": 1}))
        self.assertEqual({O.label(*O.ARMS[a]) for a in O.GRID}, set(O.GRID))
        self.assertEqual(set(O.ARMS), set(O.GRID) | set(O.MASK))
        self.assertEqual(len(O.SETTINGS), 4)


class TPGLeakage(Base):
    model = "TPG"

    def outputs(self, arm, enc):
        run = self.make(arm, enc=enc, check=False)
        run.net.load_state_dict(self.ref.nets[run.arm].state_dict())
        run.net.eval()
        b, rows, _, _ = run.batch(1)
        with torch.no_grad():
            return (run.net.p2(b) if run.p2 else run.net.p1(b)).numpy(), rows

    def perturbed(self, rows, which):
        enc = copy.deepcopy(self.enc)
        for _, s, j, cut, cols in rows:
            n = len(enc[s].weeks)
            Z = enc[s].Z.copy()
            if which == "visible":
                Z[j, np.setdiff1d(np.arange(Z.shape[1]), cols)] += 3.0
            else:
                idx = {"target": [j], "after": list(range(j + 1, n)), "between": list(range(cut + 1, j)),
                       "others": [v for v in range(n) if v != j]}[which]
                Z[idx] += 3.0
            enc[s].Z = Z
        return enc

    def test_leakage(self):
        for arm, same, changed in (("P2f", ("target",), ("after", "between")), ("P2p", ("target", "after", "between"), ()),
                                   ("P1h15", ("after", "between"), ("visible",)), ("P1s15", ("others",), ("visible",))):
            base, rows = self.outputs(arm, self.enc)
            for which in same:
                np.testing.assert_array_equal(self.outputs(arm, self.perturbed(rows, which))[0], base, err_msg=f"{arm} {which}")
            for which in changed:
                self.assertFalse(np.array_equal(self.outputs(arm, self.perturbed(rows, which))[0], base), f"{arm} {which}")

    def test_frozen_inputs_follow_the_frozen_arms(self):
        Rule.test_frozen_inputs_follow_the_frozen_arms(self)


class HMP2(Base):
    model = "TPG"
    make_world = staticmethod(hmp2_world)

    def test_frozen_inputs_follow_the_frozen_arms(self):
        Rule.test_frozen_inputs_follow_the_frozen_arms(self)

    def test_best_step_and_stop_follow_the_frozen_rule(self):
        Rule.test_best_step_and_stop_follow_the_frozen_rule(self)


if __name__ == "__main__":
    unittest.main()
