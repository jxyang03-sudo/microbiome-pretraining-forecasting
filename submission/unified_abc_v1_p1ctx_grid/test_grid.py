"""Tests of the task x context cells for any setting. Synthetic data only; the frozen paired B run is advanced for real."""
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
from submission.unified_abc_v1_p1ctx import matched as X, p2ctx as Q  # noqa: E402
from . import grid as G  # noqa: E402

K, PT, tasks, synthetic, CO = (C.module(x) for x in ("core", "pretrain", "tasks", "synthetic", "cohorts"))
torch.set_num_threads(2)
STEPS = 128


def frozen(cohort, space, enc, model, repeat=0, steps=STEPS):
    """The frozen paired B run of `model` advanced to `steps` and an archive-like audit whose common step is `steps`."""
    run = PT.Run(cohort, space, enc, "B", model, repeat)
    while run.step < steps:
        run.advance()
    audit = {"comparison": "B", "model": model, "variant": "main", "repeat": repeat, "arms": ["P2", "P1"],
             "sampling_seed": K.SEEDS[repeat], "transform": space.digest(), "status": "stopped", "S": run.plan.S,
             "total_updates": run.step, "common_step": steps, "supervision_sha256": list(run.stream),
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


class Equivalence(unittest.TestCase):
    """MSK M2: the parametrised cells equal those of unified_abc_v1_p1ctx (which reproduce the frozen arms)."""

    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, "M2")

    def test_same_as_the_msk_m2_code(self):
        old = {"P1h15": X.MatchedRun(self.cohort, self.space, self.enc, 0, 0.15, self.audit, context="matched", check=False),
               "P1s15": X.MatchedRun(self.cohort, self.space, self.enc, 0, 0.15, self.audit, context="single", check=False),
               "P2f": Q.P2Run(self.cohort, self.space, self.enc, 0, self.audit, context="full", check=False)}
        for arm, (task, context) in G.ARMS.items():
            a = finish(G.CtxRun(self.cohort, self.space, self.enc, "M2", 0, self.audit, task, context, check=False))
            b = finish(old[arm])
            self.assertEqual(a.base, b.base, arm)
            self.assertEqual(a.history, b.history, arm)
            self.assertEqual(a.cells, b.cells, arm)
            self.assertEqual(a.stream, b.stream, arm)
            self.assertEqual(PT.state_digest(a.encoder), PT.state_digest(b.encoder), arm)


class Replay(unittest.TestCase):
    """The frozen contexts reproduce the frozen arms in the other settings (TPG has dropout; train_step seeds it)."""

    def check(self, cohort, space, enc, model):
        ref, audit = frozen(cohort, space, enc, model)
        for task in ("P1", "P2"):
            a = G.INDEX[task]
            run = finish(G.CtxRun(cohort, space, enc, model, 0, audit, task, G.REPLAYS[task]))
            self.assertEqual(run.base, audit["baseline_losses"][a])
            self.assertEqual(len(run.history), len(audit["trace"]))
            for (s, v), t in zip(run.history, audit["trace"]):
                self.assertEqual(s, t[0])
                self.assertAlmostEqual(v, t[1 + a] * audit["baseline_losses"][a], places=12)
            self.assertEqual(PT.state_digest(run.encoder), PT.state_digest(ref.nets[a].encoder_state()), task)
            self.assertEqual(run.cells, ref.cells[a])
            self.assertEqual(run.stream, audit["supervision_sha256"][a])
        bad = copy.deepcopy(audit)
        bad["trace"][0][1] *= 1.01
        with self.assertRaises(ValueError):
            finish(G.CtxRun(cohort, space, enc, model, 0, bad, "P2", "past", check=False))
        finish(G.CtxRun(cohort, space, enc, model, 0, bad, "P2", "full", check=False))   # new contexts are never compared
        with self.assertRaises(ValueError):                                                 # the audit of another model
            G.CtxRun(cohort, space, enc, "M2" if model == "TPG" else "TPG", 0, audit, "P1", "full", check=False)

    def test_msk_tpg(self):
        self.check(*world(), "TPG")

    def test_hmp2_m2(self):
        self.check(*hmp2_world(), "M2")

    def test_hmp2_tpg(self):
        self.check(*hmp2_world(), "TPG")


class TPG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, "TPG")

    def make(self, arm, enc=None, **kw):
        task, context = G.ARMS[arm]
        return G.CtxRun(self.cohort, self.space, enc or self.enc, "TPG", 0, self.audit, task, context, check=False, **kw)

    def outputs(self, arm, enc):
        run = self.make(arm, enc)
        run.net.load_state_dict(self.ref.nets[run.arm].state_dict())
        run.net.eval()
        b, rows, _ = run.batch(1)
        with torch.no_grad():
            return (run.net.p2(b) if run.p2 else run.net.p1(b)).numpy(), rows

    def perturbed(self, rows, which):
        enc = copy.deepcopy(self.enc)
        for _, s, j, cut, cols in rows:
            n = len(enc[s].weeks)
            Z = enc[s].Z.copy()
            if which == "masked":
                Z[j, cols] += 3.0
            elif which == "visible":
                Z[j, np.setdiff1d(np.arange(Z.shape[1]), cols)] += 3.0
            else:
                idx = {"target": [j], "after": list(range(j + 1, n)), "between": list(range(cut + 1, j)), "history": [cut],
                       "others": [v for v in range(n) if v != j]}[which]
                Z[idx] += 3.0
            enc[s].Z = Z
        return enc

    def test_inputs(self):
        for arm in G.ARMS:
            run = self.make(arm)
            b, rows, visits = run.batch(2)
            for i, (_, s, j, cut, cols) in enumerate(rows):
                n = len(self.enc[s].weeks)
                want = {"P1h15": tuple(range(cut + 1)) + (j,), "P1s15": (j,), "P2f": tuple(v for v in range(n) if v != j)}[arm]
                self.assertEqual(visits[i], want)
                self.assertEqual(int(b["visit_mask"][i].sum()), len(want))
                if run.p2:
                    np.testing.assert_array_equal(b["targets"][i, 0].numpy(), self.enc[s].Z[j])
                else:
                    tm = b["target_mask"][i].numpy()
                    np.testing.assert_array_equal(np.flatnonzero(tm.any(0)), np.sort(cols))

    def test_leakage(self):
        base, rows = self.outputs("P2f", self.enc)
        self.assertTrue(any(c + 1 < j for _, _, j, c, _ in rows) and any(j + 1 < len(self.enc[s].weeks) for _, s, j, _, _ in rows))
        np.testing.assert_array_equal(self.outputs("P2f", self.perturbed(rows, "target"))[0], base)
        for which in ("after", "between", "history"):
            self.assertFalse(np.array_equal(self.outputs("P2f", self.perturbed(rows, which))[0], base), which)
        base, rows = self.outputs("P1h15", self.enc)
        for which in ("after", "between", "masked"):
            np.testing.assert_array_equal(self.outputs("P1h15", self.perturbed(rows, which))[0], base, err_msg=which)
        for which in ("history", "visible"):
            self.assertFalse(np.array_equal(self.outputs("P1h15", self.perturbed(rows, which))[0], base), which)
        base, rows = self.outputs("P1s15", self.enc)
        for which in ("others", "masked"):
            np.testing.assert_array_equal(self.outputs("P1s15", self.perturbed(rows, which))[0], base, err_msg=which)
        self.assertFalse(np.array_equal(self.outputs("P1s15", self.perturbed(rows, "visible"))[0], base))

    def test_prediction_does_not_depend_on_other_examples(self):
        for arm in G.ARMS:
            run = self.make(arm)
            run.net.eval()
            b, rows, visits = run.batch(1)
            with torch.no_grad():
                for idx in [list(range(len(visits)))] + [[i for i, v in enumerate(visits) if len(v) == k] for k in {len(v) for v in visits}]:
                    if len(idx) < 2:
                        continue
                    together = tasks.objective(run.net, PT.T.chunk(b, idx), run.p2).numpy()
                    for k, i in enumerate(idx):
                        alone = tasks.objective(run.net, PT.T.chunk(b, [i]), run.p2).numpy()[0]
                        self.assertAlmostEqual(float(alone), float(together[k]), places=5, msg=arm)

    def test_execute_resume_and_load(self):
        make = lambda: self.make("P2f", stop_at=STEPS)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = G.folder(d, "MSK", "TPG", "P2f", 0), G.folder(d + "/b", "MSK", "TPG", "P2f", 0)
            self.assertEqual(G.R.execute(make, one, {"e": 1}, 1e9), 0)
            self.assertEqual(G.R.execute(make, two, {"e": 1}, 0.0), 75)
            self.assertEqual(G.R.execute(make, two, {"e": 1}, 1e9), 0)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)
            self.assertEqual((a["cohort"], a["model"], a["arm"], a["context"], a["label"]), ("MSK", "TPG", "P2", "full", "P2f"))
            state, _ = G.load_encoder(d, "MSK", "TPG", "P2f", 0, self.space)
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            for key, value in (("model", "M2"), ("context", "past"), ("repeat", 1)):
                bad = dict(a, **{key: value})
                (one / "audit.json").unlink()
                (one / "audit.json").write_text(json.dumps(bad))
                with self.assertRaises(ValueError, msg=key):
                    G.load_encoder(d, "MSK", "TPG", "P2f", 0, self.space)

    def test_identity(self):
        for key, value in (("initial_sha256", ["x", "y"]), ("seeds", {"train": 1}), ("S", 1), ("transform", "x"), ("model", "M2")):
            with self.assertRaises(ValueError, msg=key):
                G.CtxRun(self.cohort, self.space, self.enc, "TPG", 0, dict(copy.deepcopy(self.audit), **{key: value}),
                         "P1", "matched", check=False)
        for task, context in (("P1", "past"), ("P2", "single"), ("P3", "full")):
            with self.assertRaises(ValueError):
                G.CtxRun(self.cohort, self.space, self.enc, "TPG", 0, self.audit, task, context, check=False)
        with self.assertRaises(ValueError):
            G.visits_for("P2", "full", 5, 2, 2)
        with self.assertRaises(ValueError):
            G.example(self.enc, "P2", "full", next(iter(self.enc)), (0, 1), 1, [0])
        self.assertEqual({G.label(*tc) for tc in G.ARMS.values()}, set(G.ARMS))
        self.assertEqual((G.label("P1", "full"), G.label("P2", "past")), ("P1f15", "P2p"))

    def test_counts(self):
        out = G.counts(self.cohort, self.space, self.enc, "TPG", {0: self.audit})
        plan = tasks.Plan("B", self.cohort, self.enc, PT.people_for(self.cohort, "main")[0], K.SEEDS[0])
        rows = [r for step in range(1, STEPS + 1) for r in plan.step(step)[2][0]]
        self.assertEqual(out["training"]["0"]["targets"], len(rows))
        self.assertAlmostEqual(out["training"]["0"]["share_after"], float(np.mean([len(self.enc[s].weeks) - j - 1 > 0 for _, s, j, _, _ in rows])))
        self.assertAlmostEqual(out["training"]["0"]["share_between"], float(np.mean([j - c - 1 > 0 for _, _, j, c, _ in rows])))
        with self.assertRaises(ValueError):
            G.counts(self.cohort, self.space, self.enc, "M2", {0: self.audit})
        self.assertEqual(G.removed(8, 5, 2), X.removed(8, 5, 2))


if __name__ == "__main__":
    unittest.main()
