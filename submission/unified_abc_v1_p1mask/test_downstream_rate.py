"""Tests of the downstream fits of the P1 mask-rate supplement. Synthetic data only; the frozen pretraining and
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
from . import downstream_rate as D, pretrain_rate as R  # noqa: E402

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
            DS.execute(cls.root, cls.cohort, cls.space, "M2", 0, 0, repeat, ("main", "B"), ENTRY, levels=(8, 64), **FAST)
            audit = R.frozen_audit(cls.root, repeat)
            for rate in R.RATES:
                make = lambda audit=audit, rate=rate, repeat=repeat: R.RateRun(cls.cohort, cls.space, cls.enc, repeat, rate, audit)  # noqa: E731
                assert R.execute(make, R.folder(cls.out, rate, repeat), ENTRY, 1e9) == 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def go(self, repeat, rate=0.50, out=None, evaluate=True, r=0, f=0):
        return D.execute(self.root, out or self.out, self.cohort, self.space, r, f, repeat, rate, ENTRY, evaluate=evaluate, **FAST)

    def frozen_task(self, repeat):
        return json.loads((DS.folder_for(self.root, "MSK", "M2", 0, 0, f"main_B_{repeat}") / "audit.json").read_text())

    def test_pairs_with_the_frozen_task(self):
        a = self.go(0)
        fz = self.frozen_task(0)
        self.assertEqual(sorted(a["fits"]), ["B.P1.P1m50|64", "B.P1.P1m50|8"])
        self.assertEqual(a["targets"], fz["targets"])
        self.assertEqual(a["fingerprint"], fz["fingerprint"])
        for level in (8, 64):
            got, ref = a["fits"][f"B.P1.P1m50|{level}"], fz["fits"][f"B.P1|{level}"]
            for key in ("head_init_sha256", "roster_sha256", "validation_sha256", "level", "repeat"):
                self.assertEqual(got[key], ref[key], key)
            self.assertNotEqual(got["encoder_init_sha256"], ref["encoder_init_sha256"])
            self.assertEqual([t[0] for t in got["tried"]], list(DS.ENCODER_LR))
        state, pa = R.load_encoder(self.out, 0.50, 0, self.space)
        self.assertEqual(a["encoder"], [pa["frozen_common_step"], PT.state_digest(state)])
        mse = DS.recompute(D.folder(self.out, 0, 0, 0.50, 0) / "predictions.npz")
        self.assertEqual(set(mse), {"B.P1.P1m50"})
        self.assertEqual(len(mse["B.P1.P1m50"]["8"]), a["n_test"])

    def test_later_repeat_reuses_the_choice_of_repeat_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            with self.assertRaises(FileNotFoundError):
                self.go(1, 0.05, out)                                    # repeat 0 not done yet
            a0 = self.go(0, 0.05, out)
            a1 = self.go(1, 0.05, out)
            for level in (8, 64):
                key = f"B.P1.P1m05|{level}"
                self.assertEqual(a1["fits"][key]["encoder_lr_ratio"], a0["fits"][key]["encoder_lr_ratio"])
                self.assertNotIn("tried", a1["fits"][key])
            fit = D.folder(out, 0, 0, 0.05, 0) / "fit_B.P1.P1m05_8.json"
            rec = json.loads(fit.read_text())
            rec["best_val"] *= 2
            fit.unlink()
            fit.write_text(json.dumps(rec))
            shutil.rmtree(D.folder(out, 0, 0, 0.05, 1))
            with self.assertRaises(ValueError):
                self.go(1, 0.05, out)

    def test_resume_uses_stored_fits(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            a = self.go(0, 0.50, out)
            with self.assertRaises(FileExistsError):
                self.go(0, 0.50, out)
            dest = D.folder(out, 0, 0, 0.50, 0)
            (dest / "audit.json").unlink()
            (dest / "predictions.npz").unlink()
            b = self.go(0, 0.50, out)
            self.assertEqual(a["fits"], b["fits"])
            self.assertEqual(a["archive_sha256"], b["archive_sha256"])

    def test_dry_run_never_touches_test_patients(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            shutil.copytree(self.out / "pretrain", out / "pretrain")
            with mock.patch.object(DS.Fold, "test", side_effect=AssertionError("test patients encoded")):
                a = self.go(0, 0.50, out, evaluate=False)
            self.assertFalse(a["evaluated"])
            self.assertNotIn("targets", a)
            self.assertFalse((D.folder(out, 0, 0, 0.50, 0, evaluate=False) / "predictions.npz").exists())

    def test_refuses_foreign_partners(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for change in ("fingerprint", "encoder_step", "head", "targets", "rate"):
                root, out = base / change / "frozen", base / change / "supplement"
                shutil.copytree(self.root, root)
                shutil.copytree(self.out / "pretrain", out / "pretrain")
                path = DS.folder_for(root, "MSK", "M2", 0, 0, "main_B_0") / "audit.json"
                a = json.loads(path.read_text())
                if change == "fingerprint":
                    a["fingerprint"] = "x"
                elif change == "encoder_step":
                    a["encoders"]["B.P1"][2] += 1
                elif change == "head":
                    a["fits"]["B.P1|64"]["head_init_sha256"] = "x"
                elif change == "targets":
                    a["targets"] = "x"
                path.unlink()
                path.write_text(json.dumps(a))
                with self.assertRaises(ValueError, msg=change):
                    D.execute(root, out, self.cohort, self.space, 0, 0, 0, 0.30 if change == "rate" else 0.50, ENTRY, **FAST)

    def test_task_order(self):
        t = D.tasks()
        self.assertEqual(len(t), 90)
        self.assertEqual(len(set(t)), 90)
        self.assertEqual([x[2] for x in t], [0] * 30 + [1] * 30 + [2] * 30)     # every repeat 0 is submitted first
        self.assertEqual({x[3] for x in t}, set(R.RATES))


if __name__ == "__main__":
    unittest.main()
