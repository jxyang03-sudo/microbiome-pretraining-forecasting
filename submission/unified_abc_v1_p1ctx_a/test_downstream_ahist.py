"""Tests of the downstream fits of the own-best A cells. Synthetic HMP2 cohort with TPG; the frozen pretraining and downstream
pipelines of comparison A are run for real (shortened stopping rule, as in the frozen tests)."""
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from . import downstream_ahist as D, ahist as G  # noqa: E402

K, PT, DS, stopping, synthetic, CO = (C.module(x) for x in ("core", "pretrain", "downstream", "stopping", "synthetic", "cohorts"))
torch.set_num_threads(2)
FAST = dict(patience=(1, 4), limit=(2, 8))
ENTRY = {"code": "x"}
NAME, MODEL = "HMP2", "TPG"


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root, cls.out = Path(cls.tmp.name) / "frozen", Path(cls.tmp.name) / "supplement"
        cls.cohort = synthetic.make(CO.HMP2, n_pool=40, taxa=8)
        cls.space, cls.enc = synthetic.encoded(cls.cohort)
        patches = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(stopping.PairedStop, "interval", 16),
                   mock.patch.object(stopping.PairedStop, "patience", 16)]
        for p in patches:
            p.start()
        try:
            for comparison in ("A",):
                for repeat in (0, 1):
                    make = lambda repeat=repeat, c=comparison: PT.Run(cls.cohort, cls.space, cls.enc, c, MODEL, repeat)  # noqa: E731
                    done = 75
                    while done == 75:
                        done = PT.execute(make, PT.folder_for(cls.root, NAME, "main", MODEL, comparison, repeat), ENTRY, 1e9)
                    assert done == 0
        finally:
            for p in patches:
                p.stop()
        for repeat in (0, 1):
            for comparison in ("A",):
                DS.execute(cls.root, cls.cohort, cls.space, MODEL, 0, 0, repeat, ("main", comparison), ENTRY, **FAST)
            audit_a = G.frozen_audit(cls.root, NAME, MODEL, repeat)
            for p in patches:
                p.start()
            try:
                for arm in G.CELLS:
                    make = lambda audit=audit_a, arm=arm, repeat=repeat: G.ARun(  # noqa: E731
                        cls.cohort, cls.space, cls.enc, MODEL, repeat, audit, arm)
                    assert G.execute(make, G.folder(cls.out, NAME, MODEL, arm, repeat), ENTRY, 1e9) == 0
            finally:
                for p in patches:
                    p.stop()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def go(self, repeat, arm, out=None, root=None, evaluate=True):
        return D.execute(root or self.root, out or self.out, self.cohort, self.space, MODEL, 0, 0, repeat, arm, ENTRY,
                         evaluate=evaluate, **FAST)

    def copy(self, d):
        out = Path(d) / "supplement"
        shutil.copytree(self.out / "pretrain", out / "pretrain")
        return out

    def test_pairs_with_the_frozen_task(self):
        shas = set()
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            for arm in D.ARMS:
                comparison, fit, _ = D.PARTNER[arm]
                fz = json.loads((DS.folder_for(self.root, NAME, MODEL, 0, 0, f"main_{comparison}_0") / "audit.json").read_text())
                a = self.go(0, arm, out)
                name = D.tag(arm)
                self.assertEqual(sorted(a["fits"]), sorted(f"{name}|{level}" for level in self.cohort.params.levels))
                self.assertEqual((a["cohort"], a["model"], a["arm"]), (NAME, MODEL, arm))
                self.assertEqual(a["targets"], fz["targets"])
                state, pa = D.load_encoder(out, NAME, MODEL, arm, 0, self.space)
                # the frozen input whose own best step is the frozen common step has the frozen encoder, hence the frozen fits
                same = arm in G.REPLAYS and pa["best_step"] == fz["encoders"][fit][2]
                for level in self.cohort.params.levels:
                    got, ref = a["fits"][f"{name}|{level}"], fz["fits"][f"{fit}|{level}"]
                    for key in ("head_init_sha256", "roster_sha256", "validation_sha256", "level", "repeat"):
                        self.assertEqual(got[key], ref[key], key)
                    self.assertEqual(got["encoder_init_sha256"] == ref["encoder_init_sha256"], same, arm)
                    if same:
                        self.assertEqual((got["best_val"], got["encoder_lr_ratio"]), (ref["best_val"], ref["encoder_lr_ratio"]))
                self.assertEqual(a["encoder"], [pa["best_step"], PT.state_digest(state)])
                self.assertEqual(a["pretrain_audit"], pa["encoder"])
                shas.add(a["encoder"][1])
                mse = DS.recompute(D.folder(out, NAME, MODEL, 0, 0, arm, 0) / "predictions.npz")
                self.assertEqual(set(mse), {name})
        self.assertEqual(len(shas), 3)

    def test_later_repeat_reuses_the_choice_of_repeat_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            with self.assertRaises(FileNotFoundError):
                self.go(1, "Ah15", out)
            a0, a1 = self.go(0, "Ah15", out), self.go(1, "Ah15", out)
            for level in self.cohort.params.levels:
                key = f"{D.tag('Ah15')}|{level}"
                self.assertEqual(a1["fits"][key]["encoder_lr_ratio"], a0["fits"][key]["encoder_lr_ratio"])
                self.assertNotIn("tried", a1["fits"][key])
            fit = D.folder(out, NAME, MODEL, 0, 0, "Ah15", 0) / f"fit_{D.tag('Ah15')}_8.json"
            rec = json.loads(fit.read_text())
            rec["best_val"] *= 2
            fit.unlink()
            fit.write_text(json.dumps(rec))
            shutil.rmtree(D.folder(out, NAME, MODEL, 0, 0, "Ah15", 1))
            with self.assertRaises(ValueError):
                self.go(1, "Ah15", out)

    def test_dry_run_never_touches_test_patients(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            with mock.patch.object(DS.Fold, "test", side_effect=AssertionError("test patients encoded")):
                a = self.go(0, "Ah15", out, evaluate=False)
            self.assertNotIn("targets", a)

    def test_refuses_foreign_partners(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for change, arm in (("fingerprint", "Ah15"), ("step", "Ah15"), ("index", "Af15"), ("head", "Ah15"),
                                ("targets", "Af15"), ("model", "Ah15"), ("arm", "Ax15"), ("step", "Af15"),
                                ("head", "Af15"), ("targets", "Ah15"), ("index", "Ah15")):
                root = base / f"{change}_{arm}" / "frozen"
                shutil.copytree(self.root, root)
                out = self.copy(base / f"{change}_{arm}")
                comparison, fit, _ = D.PARTNER.get(arm, ("A", "A.linked", 0))
                path = DS.folder_for(root, NAME, MODEL, 0, 0, f"main_{comparison}_0") / "audit.json"
                a = json.loads(path.read_text())
                if change == "fingerprint":
                    a["fingerprint"] = "x"
                elif change == "step":
                    a["encoders"][fit][2] += 1
                elif change == "index":
                    a["encoders"][fit][1] = 1 - a["encoders"][fit][1]
                elif change == "head":
                    a["fits"][f"{fit}|64"]["head_init_sha256"] = "x"
                elif change == "targets":
                    a["targets"] = "x"
                elif change == "model":
                    a["model"] = "M2"
                path.unlink()
                path.write_text(json.dumps(a))
                with self.assertRaises(ValueError, msg=change):
                    self.go(0, arm, out, root)

    def test_task_order(self):
        t = D.tasks()
        self.assertEqual(len(t), 540)
        self.assertEqual(len(set(t)), 540)
        self.assertEqual([x[4] for x in t], [0] * 180 + [1] * 180 + [2] * 180)
        self.assertEqual({x[:2] for x in t}, set(G.SETTINGS))
        self.assertEqual({x[5] for x in t}, set(G.CELLS))
        self.assertEqual(t[0][:2], ("MSK", "M2"))


if __name__ == "__main__":
    unittest.main()
