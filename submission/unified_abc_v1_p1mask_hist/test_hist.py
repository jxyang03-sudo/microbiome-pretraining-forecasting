"""Tests of the history-only mask-rate cells. Synthetic data only; the frozen paired B run and the frozen downstream pipeline
are run for real with the shortened stopping rule of the frozen tests. Nothing is submitted."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from submission.unified_abc_v1_p1mask import feasibility as V, pretrain_rate as R  # noqa: E402
from submission.unified_abc_v1_p1mask.test_feasibility import world  # noqa: E402
from submission.unified_abc_v1_p1ctx_own import downstream_own as D, own as G  # noqa: E402
from submission.unified_abc_v1_p1ctx_own.test_own import SHORT, finish, frozen  # noqa: E402
from . import hist as H, submit_hist as SH  # noqa: E402

PT, DS, stopping, synthetic, CO = (C.module(x) for x in ("pretrain", "downstream", "stopping", "synthetic", "cohorts"))
torch.set_num_threads(2)


def snapshot():
    return dict(G.ARMS), dict(G.RATE), G.MASK, D.ARMS


class Tables(unittest.TestCase):
    def test_cells_are_added_only_inside_the_block(self):
        before = snapshot()
        self.assertNotIn("P1h05", G.ARMS)
        with H.cells():
            self.assertEqual(G.ARMS["P1h05"], G.ARMS["P1h15"])
            self.assertEqual(G.ARMS["P1h50"], ("P1", "matched"))
            self.assertEqual((G.RATE["P1h05"], G.RATE["P1h50"]), (0.05, 0.50))
            self.assertEqual(G.MASK, before[2] + ("P1h05", "P1h50"))
            self.assertIn("P1h50", D.ARMS)
            self.assertEqual(D.tag("P1h05"), "B.P1.P1h05")
            self.assertEqual(G.label("P1", "matched"), "P1h15")               # the 15% cell is still the grid's
        self.assertEqual(snapshot(), before)
        with self.assertRaises(RuntimeError):
            with H.cells():
                raise RuntimeError("inside")
        self.assertEqual(snapshot(), before)
        with H.cells():
            with self.assertRaises(ValueError):                              # never nested
                with H.cells():
                    pass
        self.assertEqual(snapshot(), before)

    def test_levels_are_the_sensitivity_levels(self):
        cohort = synthetic.make(CO.HMP2, n_pool=40, taxa=8)
        with H.cells():
            for arm in H.CELLS:
                self.assertEqual(D.levels(cohort, arm), tuple(DS.SENSITIVITY_LEVELS))
            self.assertEqual(D.levels(cohort, "P1h15"), tuple(cohort.params.levels))

    def test_task_order(self):
        t = H.tasks()
        self.assertEqual(len(t), 4 * 2 * 3 * 15)
        self.assertEqual(len(set(t)), len(t))
        self.assertEqual([x[4] for x in t], [0] * 120 + [1] * 120 + [2] * 120)
        self.assertEqual({x[5] for x in t}, set(H.CELLS))
        self.assertEqual({x[:2] for x in t}, set(G.SETTINGS))

    def test_unknown_cells_are_refused(self):
        for arm in ("P1h15", "P1f05", "P2p"):
            with self.assertRaises(ValueError):
                H.pretrain("x", "y", "MSK", "M2", arm, 0, 1)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):                              # no replay credential
                H.pretrain(d, d, "MSK", "M2", "P1h05", 0, 1)

    def test_code_record(self):
        rec = H.code()
        self.assertEqual(set(rec), {"hist/__init__.py", "hist/hist.py", "hist/submit_hist.py"})


class Cells(unittest.TestCase):
    model = "M2"

    @classmethod
    def setUpClass(cls):
        for p in SHORT:
            p.start()
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, cls.model)

    @classmethod
    def tearDownClass(cls):
        for p in SHORT:
            p.stop()

    def make(self, arm, **kw):
        return G.OwnRun(self.cohort, self.space, self.enc, self.model, 0, self.audit, arm, check=False, **kw)

    def test_inputs_of_p1h15_and_columns_of_the_mask_rate_supplement(self):
        with H.cells():
            for arm, rate in H.CELLS.items():
                twin = {0.05: "P1f05", 0.50: "P1f50"}[rate]                     # whole-segment cell at the same rate
                run, hist15, full = self.make(arm, stop_at=48), self.make("P1h15", stop_at=48), self.make(twin, stop_at=48)
                self.assertEqual((run.task, run.context, run.rate), ("P1", "matched", rate))
                self.assertFalse(run.replay)
                self.assertNotEqual(run.panel_masks, hist15.panel_masks)
                self.assertEqual(run.panel_masks, full.panel_masks)              # same nested panel columns as P1f05/P1f50
                self.assertEqual(run.panel_inputs, hist15.panel_inputs)          # same panel inputs as P1h15
                for step in (1, 5, 9):
                    _, rows, visits, cols = run.batch(step)
                    _, rows15, visits15, cols15 = hist15.batch(step)
                    _, _, visits_full, cols_full = full.batch(step)
                    self.assertEqual(R.rows_audit(rows), R.rows_audit(rows15))
                    self.assertEqual(visits, visits15)
                    for (_, s, j, cut, frozen_cols), v, vf in zip(rows, visits, visits_full):
                        self.assertEqual(v, tuple(range(cut + 1)) + (j,))           # nothing after the cut except the target
                        self.assertTrue(all(x <= cut or x == j for x in v))
                        self.assertEqual(vf, tuple(range(len(self.enc[s].weeks))))
                    for pos, (c, c15, cf, (*_, frozen_cols)) in enumerate(zip(cols, cols15, cols_full, rows)):
                        np.testing.assert_array_equal(c15, frozen_cols)
                        np.testing.assert_array_equal(c, cf)
                        np.testing.assert_array_equal(c, V.nested(frozen_cols, self.space.width, [1, 0, step, pos])[rate])
                        self.assertEqual(len(c), V.count(self.space.width, rate))
                        self.assertEqual(set(c) <= set(c15), rate < 0.15)
                        self.assertEqual(set(c15) <= set(c), rate > 0.15)

    def test_training_stops_and_publishes_its_best_step(self):
        with H.cells():
            with tempfile.TemporaryDirectory() as d:
                for arm, rate in H.CELLS.items():
                    make = lambda arm=arm: self.make(arm)  # noqa: E731
                    dest = G.folder(d, "MSK", self.model, arm, 0)
                    self.assertEqual(G.execute(make, dest, {"e": 1}, 1e9), 0)
                    a = json.loads((dest / "audit.json").read_text())
                    self.assertEqual((a["arm"], a["task"], a["context"], a["rate"], a["status"]), (arm, "P1", "matched", rate, "stopped"))
                    self.assertEqual(a["archived_points_compared"], 0)
                    self.assertEqual(a["nest"], [V.SEED_NEST, V.KEYS[rate]])
                    self.assertTrue(dest.name.endswith(f"_B_{arm}_0"))
                    state, _ = G.load_encoder(d, "MSK", self.model, arm, 0, self.space)
                    self.assertEqual(PT.state_digest(state), a["encoder"][1])
                    one = finish(self.make(arm))
                    self.assertEqual(one.result()[0], a["best_step"])               # deterministic
        self.assertNotIn("P1h05", G.ARMS)


class Downstream(unittest.TestCase):
    """The frozen downstream machinery pairs the cells with the frozen P1 fit at the sensitivity levels only."""
    NAME, MODEL = "HMP2", "TPG"

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.out = Path(cls.tmp.name) / "frozen", Path(cls.tmp.name) / "supplement"
        cls.cohort = synthetic.make(CO.HMP2, n_pool=40, taxa=24)
        cls.space, cls.enc = synthetic.encoded(cls.cohort)
        patches = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(stopping.PairedStop, "interval", 16),
                   mock.patch.object(stopping.PairedStop, "patience", 16)]
        entry = {"code": "x"}
        for p in patches:
            p.start()
        try:
            for repeat in (0, 1):
                make = lambda repeat=repeat: PT.Run(cls.cohort, cls.space, cls.enc, "B", cls.MODEL, repeat)  # noqa: E731
                done = 75
                while done == 75:
                    done = PT.execute(make, PT.folder_for(cls.root, cls.NAME, "main", cls.MODEL, "B", repeat), entry, 1e9)
                assert done == 0
        finally:
            for p in patches:
                p.stop()
        for repeat in (0, 1):
            DS.execute(cls.root, cls.cohort, cls.space, cls.MODEL, 0, 0, repeat, ("main", "B"), entry,
                       patience=(1, 4), limit=(2, 8))
            audit = G.frozen_audit(cls.root, cls.NAME, cls.MODEL, repeat)
            for p in patches:
                p.start()
            try:
                with H.cells():
                    for arm in H.CELLS:
                        make = lambda audit=audit, arm=arm, repeat=repeat: G.OwnRun(  # noqa: E731
                            cls.cohort, cls.space, cls.enc, cls.MODEL, repeat, audit, arm)
                        assert G.execute(make, G.folder(cls.out, cls.NAME, cls.MODEL, arm, repeat), entry, 1e9) == 0
            finally:
                for p in patches:
                    p.stop()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pairs_with_the_frozen_p1_fit(self):
        fz = json.loads((DS.folder_for(self.root, self.NAME, self.MODEL, 0, 0, "main_B_0") / "audit.json").read_text())
        with H.cells():
            for arm in H.CELLS:
                for repeat in (0, 1):
                    a = D.execute(self.root, self.out, self.cohort, self.space, self.MODEL, 0, 0, repeat, arm, {"e": 1},
                                  patience=(1, 4), limit=(2, 8))
                    levels = tuple(DS.SENSITIVITY_LEVELS)
                    self.assertEqual(set(a["fits"]), {f"B.P1.{arm}|{lv}" for lv in levels})
                    self.assertEqual(a["tag"], f"B.P1.{arm}")
                    if repeat == 0:
                        self.assertEqual(a["targets"], fz["targets"])
                        for lv in levels:
                            self.assertEqual(a["fits"][f"B.P1.{arm}|{lv}"]["head_init_sha256"],
                                             fz["fits"][f"B.P1|{lv}"]["head_init_sha256"])
                    else:
                        r0 = json.loads((D.folder(self.out, self.NAME, self.MODEL, 0, 0, arm, 0) / "audit.json").read_text())
                        for lv in levels:
                            self.assertEqual(a["fits"][f"B.P1.{arm}|{lv}"]["encoder_lr_ratio"],
                                             r0["fits"][f"B.P1.{arm}|{lv}"]["encoder_lr_ratio"])
        self.assertNotIn("P1h05", D.ARMS)


class Submission(unittest.TestCase):
    def run_go(self, *args, **kw):
        calls = []

        def fake(cmd):
            calls.append(cmd)
            return str(700 + len(calls))
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                SH.submit(*args, go=True, call=fake, **kw)
            finally:
                os.chdir(here)
        return calls

    @staticmethod
    def dep(cmd):
        d = [x for x in cmd if x.startswith("--dependency=")]
        return d[0].split("=", 1)[1] if d else None

    def test_nothing_without_go(self):
        def refuse(cmd):
            raise AssertionError("submitted")
        for stage in ("pretrain", "downstream"):
            self.assertEqual(SH.submit(stage, 4, "medium", 2, go=False, call=refuse), {})

    def test_pretrain_chains(self):
        calls = self.run_go("pretrain", 8, "medium", 2)
        self.assertEqual(len(calls), 4 * 2 * 3 * 2)
        for c in range(24):
            self.assertIsNone(self.dep(calls[2 * c]))
            self.assertEqual(self.dep(calls[2 * c + 1]), f"afterany:{701 + 2 * c}")
        inner = [c[-1] for c in calls]
        self.assertTrue(all("p1mask_hist.hist pretrain --cohort " in x and " --authorized" in x for x in inner))
        self.assertTrue(all("--max-hours 7.5 " in x for x in inner))
        self.assertEqual({x.split("--arm ")[1].split()[0] for x in inner}, set(H.CELLS))
        self.assertTrue(all("unified_abc_v1_p1ctx_own/logs/u1h_" in x for c in calls for x in c if x.startswith("--output=")))
        with self.assertRaises(ValueError):
            SH.commands("pretrain", 4, "medium", 1, arms=("P1f05",))
        with self.assertRaises(ValueError):
            SH.commands("pretrain", 4, "medium", 1, (("MSK", "M3"),))

    def test_downstream_dependencies(self):
        calls = self.run_go("downstream", 30, "medium", 1, (("HMP2", "M2"),))
        self.assertEqual(len(calls), 2 * 3 * 15)
        tasks = H.tasks()
        idx = [int(c[-1].split("--index ")[1].split()[0]) for c in calls]
        for i, c in zip(idx, calls):
            name, model, r, f, s, arm = tasks[i]
            self.assertEqual((name, model), ("HMP2", "M2"))
            self.assertIn("--time=30:00:00", c)
            if s == 0:
                self.assertIsNone(self.dep(c))
            else:                                                            # only its own repeat-0 task
                first = tasks.index((name, model, r, f, 0, arm))
                self.assertEqual(self.dep(c), f"afterok:{701 + idx.index(first)}")
                self.assertNotIn("?", self.dep(c))


if __name__ == "__main__":
    unittest.main()
