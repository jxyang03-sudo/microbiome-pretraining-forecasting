"""Tests of the downstream fits of the new task x context cells (P1h15, P1s15, P2f). Synthetic data only; the frozen pretraining and
downstream pipelines are run for real on a small cohort (shortened stopping rule, as in the frozen tests)."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from submission.unified_abc_v1_p1mask import pretrain_rate as R
from . import downstream_matched as D, matched as X, p2ctx as Q  # noqa: E402

K, PT, DS, stopping, synthetic, CO = (C.module(x) for x in ("core", "pretrain", "downstream", "stopping", "synthetic", "cohorts"))
torch.set_num_threads(2)
FAST = dict(patience=(1, 4), limit=(2, 8))
ENTRY = {"code": "x"}


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.out = Path(cls.tmp.name) / "frozen", Path(cls.tmp.name) / "supplement"
        cls.cohort = synthetic.make(CO.MSK, n_pool=40, taxa=8)
        cls.space, cls.enc = synthetic.encoded(cls.cohort)
        patches = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(stopping.PairedStop, "interval", 16),
                   mock.patch.object(stopping.PairedStop, "patience", 16)]
        for p in patches:
            p.start()
        try:
            for repeat in (0, 1):
                make = lambda repeat=repeat: PT.Run(cls.cohort, cls.space, cls.enc, "B", "M2", repeat)  # noqa: E731
                done = 75
                while done == 75:
                    done = PT.execute(make, PT.folder_for(cls.root, "MSK", "main", "M2", "B", repeat), ENTRY, 1e9)
                assert done == 0
        finally:
            for p in patches:
                p.stop()
        for repeat in (0, 1):
            DS.execute(cls.root, cls.cohort, cls.space, "M2", 0, 0, repeat, ("main", "B"), ENTRY, **FAST)
            audit = R.frozen_audit(cls.root, repeat)
            for context in ("matched", "single"):
                make = lambda audit=audit, c=context, repeat=repeat: X.MatchedRun(cls.cohort, cls.space, cls.enc, repeat, 0.15, audit, context=c)  # noqa: E731
                assert R.execute(make, X.folder(cls.out, 0.15, repeat, context), ENTRY, 1e9) == 0
            make = lambda audit=audit, repeat=repeat: Q.P2Run(cls.cohort, cls.space, cls.enc, repeat, audit)  # noqa: E731
            assert R.execute(make, Q.folder(cls.out, repeat), ENTRY, 1e9) == 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def go(self, repeat, arm="P1h15", out=None, evaluate=True, r=0, f=0):
        return D.execute(self.root, out or self.out, self.cohort, self.space, r, f, repeat, arm, ENTRY, evaluate=evaluate, **FAST)

    def frozen_task(self, repeat):
        return json.loads((DS.folder_for(self.root, "MSK", "M2", 0, 0, f"main_B_{repeat}") / "audit.json").read_text())

    def test_pairs_with_the_frozen_task(self):
        fz = self.frozen_task(0)
        loaded = {"P1h15": X.load_encoder(self.out, 0.15, 0, self.space),
                  "P1s15": X.load_encoder(self.out, 0.15, 0, self.space, "single"), "P2f": Q.load_encoder(self.out, 0, self.space)}
        shas = set()
        for arm, task in (("P1h15", "P1"), ("P1s15", "P1"), ("P2f", "P2")):
            a = self.go(0, arm)
            name = f"B.{task}.{arm}"
            self.assertEqual(sorted(a["fits"]), sorted(f"{name}|{level}" for level in self.cohort.params.levels))
            self.assertEqual(a["targets"], fz["targets"])
            self.assertEqual(a["fingerprint"], fz["fingerprint"])
            for level in self.cohort.params.levels:
                got, ref = a["fits"][f"{name}|{level}"], fz["fits"][f"B.{task}|{level}"]
                for key in ("head_init_sha256", "roster_sha256", "validation_sha256", "level", "repeat"):
                    self.assertEqual(got[key], ref[key], key)
                self.assertNotEqual(got["encoder_init_sha256"], ref["encoder_init_sha256"])
                self.assertEqual([t[0] for t in got["tried"]], list(DS.ENCODER_LR))
            state, pa = loaded[arm]
            self.assertEqual(a["encoder"], [pa["frozen_common_step"], PT.state_digest(state)])
            shas.add(a["encoder"][1])
            mse = DS.recompute(D.folder(self.out, 0, 0, arm, 0) / "predictions.npz")
            self.assertEqual(set(mse), {name})
            self.assertEqual(len(mse[name]["8"]), a["n_test"])
        self.assertEqual(len(shas), 3)

    def test_later_repeat_reuses_the_choice_of_repeat_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            with self.assertRaises(FileNotFoundError):
                self.go(1, "P2f", out)                                    # repeat 0 not done yet
            a0 = self.go(0, "P2f", out)
            a1 = self.go(1, "P2f", out)
            for level in self.cohort.params.levels:
                key = f"B.P2.P2f|{level}"
                self.assertEqual(a1["fits"][key]["encoder_lr_ratio"], a0["fits"][key]["encoder_lr_ratio"])
                self.assertNotIn("tried", a1["fits"][key])
            fit = D.folder(out, 0, 0, "P2f", 0) / "fit_B.P2.P2f_8.json"
            rec = json.loads(fit.read_text())
            rec["best_val"] *= 2
            fit.unlink()
            fit.write_text(json.dumps(rec))
            shutil.rmtree(D.folder(out, 0, 0, "P2f", 1))
            with self.assertRaises(ValueError):
                self.go(1, "P2f", out)

    def test_resume_uses_stored_fits(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            a = self.go(0, "P1s15", out)
            with self.assertRaises(FileExistsError):
                self.go(0, "P1s15", out)
            dest = D.folder(out, 0, 0, "P1s15", 0)
            (dest / "audit.json").unlink()
            (dest / "predictions.npz").unlink()
            b = self.go(0, "P1s15", out)
            self.assertEqual(a["fits"], b["fits"])
            self.assertEqual(a["archive_sha256"], b["archive_sha256"])

    def test_dry_run_never_touches_test_patients(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            with mock.patch.object(DS.Fold, "test", side_effect=AssertionError("test patients encoded")):
                a = self.go(0, "P1s15", out, evaluate=False)
            self.assertFalse(a["evaluated"])
            self.assertNotIn("targets", a)
            self.assertFalse((D.folder(out, 0, 0, "P1s15", 0, evaluate=False) / "predictions.npz").exists())

    def test_refuses_foreign_partners(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for change, arm in (("fingerprint", "P1h15"), ("encoder_step", "P1h15"), ("p2_step", "P2f"), ("head", "P1h15"),
                                ("p2_head", "P2f"), ("targets", "P2f"), ("arm", "P1f15")):
                root, out = base / change / "frozen", base / change / "supplement"
                shutil.copytree(self.root, root)
                shutil.copytree(self.out / "pretrain", out / "pretrain")
                path = DS.folder_for(root, "MSK", "M2", 0, 0, "main_B_0") / "audit.json"
                a = json.loads(path.read_text())
                if change == "fingerprint":
                    a["fingerprint"] = "x"
                elif change == "encoder_step":
                    a["encoders"]["B.P1"][2] += 1
                elif change == "p2_step":
                    a["encoders"]["B.P2"][2] += 1
                elif change == "head":
                    a["fits"]["B.P1|64"]["head_init_sha256"] = "x"
                elif change == "p2_head":
                    a["fits"]["B.P2|8"]["head_init_sha256"] = "x"
                elif change == "targets":
                    a["targets"] = "x"
                path.unlink()
                path.write_text(json.dumps(a))
                with self.assertRaises(ValueError, msg=change):
                    D.execute(root, out, self.cohort, self.space, 0, 0, 0, arm, ENTRY, **FAST)

    def test_task_order(self):
        t = D.tasks()
        self.assertEqual(len(t), 135)
        self.assertEqual(len(set(t)), 135)
        self.assertEqual([x[2] for x in t], [0] * 45 + [1] * 45 + [2] * 45)     # every repeat 0 is submitted first
        self.assertEqual({x[3] for x in t}, set(D.ARMS))
        self.assertEqual(set(D.ARMS), {"P1h15", "P1s15", "P2f"})


if __name__ == "__main__":
    unittest.main()
