"""Tests of the single-arm P1 pretraining at other mask rates. Synthetic data only."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from . import feasibility as V, pretrain_rate as R  # noqa: E402
from .test_feasibility import world  # noqa: E402

K, PT, tasks = (C.module(x) for x in ("core", "pretrain", "tasks"))
torch.set_num_threads(2)
STEPS = 128


def frozen(cohort, space, enc, repeat=0, steps=STEPS):
    """The frozen paired B run advanced to `steps` and an archive-like audit whose common step is `steps`."""
    run = PT.Run(cohort, space, enc, "B", "M2", repeat)
    while run.step < steps:
        run.advance()
    audit = {"comparison": "B", "model": "M2", "variant": "main", "repeat": repeat, "arms": ["P2", "P1"],
             "sampling_seed": K.SEEDS[repeat], "transform": space.digest(), "status": "stopped", "S": run.plan.S,
             "total_updates": run.step, "common_step": steps, "supervision_sha256": list(run.stream),
             "panel": {"sha256": K.digest(run.panel.audit)}, "seeds": run.seeds, "initial_sha256": list(run.initial),
             "baseline_losses": list(run.stop.base), "trace": [list(t) for t in run.stop.history]}
    return run, json.loads(json.dumps(audit))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc)

    def make(self, rate, audit=None, **kw):
        return R.RateRun(self.cohort, self.space, self.enc, 0, rate, audit or self.audit, **kw)


class Replay(Base):
    def test_fifteen_percent_reproduces_the_frozen_p1_arm(self):
        run = self.make(R.REPLAY)
        while run.running:
            run.advance()
        self.assertEqual(run.step, STEPS)
        self.assertEqual(run.base, self.audit["baseline_losses"][1])
        want = [[t[0], t[2] * self.audit["baseline_losses"][1]] for t in self.audit["trace"]]
        self.assertEqual([s for s, _ in run.history], [s for s, _ in want])
        for (_, a), (_, b) in zip(run.history, want):
            self.assertAlmostEqual(a, b, places=12)
        self.assertEqual(PT.state_digest(run.encoder), PT.state_digest(self.ref.nets[1].encoder_state()))
        self.assertEqual(run.cells, self.ref.cells[1])
        self.assertEqual(run.stream, self.audit["supervision_sha256"][1])

    def test_replay_refuses_a_different_archive(self):
        bad = copy.deepcopy(self.audit)
        bad["baseline_losses"][1] *= 1.01
        with self.assertRaises(ValueError):
            self.make(R.REPLAY, bad, check=False)
        bad = copy.deepcopy(self.audit)
        bad["trace"][0][2] *= 1.01
        run = self.make(R.REPLAY, bad, check=False)
        with self.assertRaises(ValueError):
            while run.running:
                run.advance()


class Rates(Base):
    def test_only_the_target_mask_changes(self):
        runs = {r: self.make(r, check=False) for r in (0.05, R.REPLAY, 0.50)}
        for step in (1, 2, runs[0.05].plan.S + 1):
            b = {r: run.batch(step) for r, run in runs.items()}
            ref = b[R.REPLAY][0]
            for r in (0.05, 0.50):
                batch, rows, cols = b[r]
                self.assertEqual(set(batch), set(ref))
                for key in ref:                     # inputs differ only by hiding the masked cells
                    if key not in ("target_mask", "pids", "values", "cell_mask"):
                        self.assertTrue(torch.equal(torch.as_tensor(batch[key]), torch.as_tensor(ref[key])), key)
                visible = batch["visit_mask"].unsqueeze(-1).float() * (1 - batch["target_mask"])
                self.assertTrue(torch.equal(batch["cell_mask"], visible))
                self.assertTrue(torch.equal(batch["values"], ref["targets"] * visible))
                for i, c in enumerate(cols):            # the stream keys of the feasibility check
                    frozen_cols = np.flatnonzero(ref["target_mask"][i].numpy().any(0))
                    np.testing.assert_array_equal(c, V.nested(frozen_cols, self.space.width, [1, 0, step, i])[r])
                    got = np.flatnonzero(batch["target_mask"][i].numpy().any(0))
                    np.testing.assert_array_equal(got, c)
                    self.assertEqual(len(c), V.count(self.space.width, r))
                    self.assertEqual(int(batch["target_mask"][i].sum()), len(c))      # one target visit only
                    base = np.flatnonzero(ref["target_mask"][i].numpy().any(0))
                    self.assertTrue(set(c) <= set(base) if r < R.REPLAY else set(base) <= set(c))
            self.assertEqual(R.rows_audit(b[0.05][1]), R.rows_audit(b[R.REPLAY][1]))

    def test_panel_masks_are_nested(self):
        runs = {r: self.make(r, check=False) for r in (0.05, R.REPLAY, 0.50)}
        frozen_items = self.ref.panel.items[1]
        for n in range(len(frozen_items)):
            m = {r: runs[r].panel.items[1][n][1]["target_mask"] for r in runs}
            np.testing.assert_array_equal(m[R.REPLAY], frozen_items[n][1]["target_mask"])
            self.assertTrue(np.all(m[0.05] <= m[R.REPLAY]) and np.all(m[R.REPLAY] <= m[0.50]))
            self.assertEqual(int(m[0.50].sum()), V.count(self.space.width, 0.50))
            cols = np.flatnonzero(m[R.REPLAY].any(0))
            for r in (0.05, 0.50):
                np.testing.assert_array_equal(np.flatnonzero(m[r].any(0)), V.nested(cols, self.space.width, [0, n])[r])
            for r in runs:                          # same sequence, context and target visit as the frozen panel
                e, ex = runs[r].panel.items[1][n]
                self.assertEqual(e.pid, frozen_items[n][0].pid)
                np.testing.assert_array_equal(ex["inp"], frozen_items[n][1]["inp"])
                self.assertEqual(int(np.flatnonzero(ex["target_mask"].any(1))[0]),
                                 int(np.flatnonzero(frozen_items[n][1]["target_mask"].any(1))[0]))

    def test_new_rate_trains_and_differs(self):
        run = self.make(0.50, stop_at=64, check=False)
        while run.running:
            run.advance()
        self.assertTrue(all(np.isfinite(v) for _, v in run.history))
        self.assertGreater(run.cells, self.ref.cells[1] * 64 / STEPS)
        self.assertNotEqual(PT.state_digest(run.encoder), PT.state_digest(self.ref.nets[1].encoder_state()))
        a = run.audit()
        self.assertEqual(a["updates"], 64)
        self.assertEqual(a["counts"], V.count(self.space.width, 0.50))

    def test_identity_checks(self):
        for key, value in (("initial_sha256", ["x", "x"]), ("seeds", {"train": 1}), ("S", 1), ("status", "running"),
                           ("transform", "x"), ("arms", ["P1", "P2"]), ("repeat", 1)):
            bad = dict(copy.deepcopy(self.audit), **{key: value})
            with self.assertRaises(ValueError, msg=key):
                self.make(0.50, bad, check=False)
        bad = copy.deepcopy(self.audit)
        bad["panel"]["sha256"] = "x"
        with self.assertRaises(ValueError):
            self.make(0.50, bad, check=False)
        bad = dict(copy.deepcopy(self.audit), supervision_sha256=["x", "x"])
        with self.assertRaises(ValueError):
            self.make(0.50, bad)
        for rate in (0.30, 0.80, 0.15001):
            with self.assertRaises(ValueError):
                self.make(rate, check=False)
        for stop in (0, STEPS + 1):
            with self.assertRaises(ValueError):
                self.make(0.50, stop_at=stop, check=False)


class Execute(Base):
    def test_resume_equals_uninterrupted(self):
        make = lambda: self.make(0.05, stop_at=STEPS, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = Path(d) / "one", Path(d) / "two"
            self.assertEqual(R.execute(make, one, {"e": 1}, 1e9), 0)
            self.assertEqual(R.execute(make, two, {"e": 1}, 0.0), 75)              # stops after the first validation point
            self.assertFalse((two / "audit.json").exists())
            with self.assertRaises(ValueError):
                R.execute(make, two, {"e": 2}, 1e9)                                   # another entry
            self.assertEqual(R.execute(make, two, {"e": 1}, 1e9), 0)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)
            self.assertEqual(a["encoder"][0], STEPS)
            with self.assertRaises(FileExistsError):
                R.execute(make, one, {"e": 1}, 1e9)

    def test_failures_are_recorded(self):
        class Bad:
            step, running = 3, True

            def advance(self):
                raise FloatingPointError("nonfinite")
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(R.execute(Bad, d, {"e": 1}, 1e9), 76)
            self.assertEqual(R.execute(Bad, d, {"e": 1}, 1e9), 1)
            self.assertEqual(R.execute(Bad, d, {"e": 1}, 1e9), 1)
            self.assertEqual(len(list(Path(d).glob("failure_*.json"))), 2)

    def test_load_encoder_checks(self):
        make = lambda: self.make(0.50, stop_at=64, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            dest = R.folder(d, 0.50, 0)
            self.assertEqual(R.execute(make, dest, {"e": 1}, 1e9), 0)
            a = json.loads((dest / "audit.json").read_text())
            a["frozen_common_step"] = 64                                             # as for a run to the common step
            (dest / "audit.json").unlink()
            (dest / "audit.json").write_text(json.dumps(a))
            state, audit = R.load_encoder(d, 0.50, 0, self.space)
            self.assertEqual(PT.state_digest(state), audit["encoder"][1])
            with self.assertRaises(ValueError):
                R.load_encoder(d, 0.50, 0, type("S", (), {"digest": lambda self: "x"})())
            stored = torch.load(dest / "encoder_common.pt", weights_only=True)
            k = next(iter(stored["state"]))
            stored["state"][k] = stored["state"][k] + 1
            torch.save(stored, dest / "encoder_common.pt")
            with self.assertRaises(ValueError):
                R.load_encoder(d, 0.50, 0, self.space)


if __name__ == "__main__":
    unittest.main()
