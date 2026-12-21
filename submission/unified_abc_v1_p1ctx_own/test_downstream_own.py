"""Tests of the downstream fits of the own-best grid cells (any setting). Synthetic HMP2 cohort with TPG; the frozen
pretraining and downstream pipelines are run for real (shortened stopping rule, as in the frozen tests)."""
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
from submission.unified_abc_v1_p1mask import pretrain_rate as R  # noqa: E402
from . import downstream_own as D, own as G  # noqa: E402

K, PT, DS, stopping, synthetic, CO = (C.module(x) for x in ("core", "pretrain", "downstream", "stopping", "synthetic", "cohorts"))
torch.set_num_threads(2)
FAST = dict(patience=(1, 4), limit=(2, 8))
ENTRY = {"code": "x"}
NAME, MODEL = "HMP2", "TPG"


def twin(arm, width):
    """A mask cell whose column count equals the frozen 15% count: the nested rule then returns the frozen columns."""
    return G.V.count(width, G.RATE[arm]) == G.V.count(width, 0.15)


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
            for repeat in (0, 1):
                make = lambda repeat=repeat: PT.Run(cls.cohort, cls.space, cls.enc, "B", MODEL, repeat)  # noqa: E731
                done = 75
                while done == 75:
                    done = PT.execute(make, PT.folder_for(cls.root, NAME, "main", MODEL, "B", repeat), ENTRY, 1e9)
                assert done == 0
        finally:
            for p in patches:
                p.stop()
        for repeat in (0, 1):
            DS.execute(cls.root, cls.cohort, cls.space, MODEL, 0, 0, repeat, ("main", "B"), ENTRY, **FAST)
            audit = G.frozen_audit(cls.root, NAME, MODEL, repeat)
            for p in patches:
                p.start()
            try:
                for arm in G.ARMS:
                    make = lambda audit=audit, arm=arm, repeat=repeat: G.OwnRun(  # noqa: E731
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
        fz = json.loads((DS.folder_for(self.root, NAME, MODEL, 0, 0, "main_B_0") / "audit.json").read_text())
        shas, seen = set(), set()
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            for arm, (task, _) in G.ARMS.items():
                a = self.go(0, arm, out)
                name = f"B.{task}.{arm}"
                self.assertEqual(sorted(a["fits"]), sorted(f"{name}|{level}" for level in D.levels(self.cohort, arm)))
                self.assertEqual(D.levels(self.cohort, arm), (8, 64) if arm in G.MASK else tuple(self.cohort.params.levels))
                self.assertEqual((a["cohort"], a["model"], a["arm"]), (NAME, MODEL, arm))
                self.assertEqual(a["targets"], fz["targets"])
                state, pa = G.load_encoder(out, NAME, MODEL, arm, 0, self.space)
                # a frozen input whose own best step is the frozen common step has the frozen encoder, hence the frozen fits;
                # with few synthetic taxa a mask rate can round to the frozen column count, and then it is the frozen input
                frozen_input = arm in ("P1f15", "P2p") or (arm in G.MASK and twin(arm, self.space.width))
                same = frozen_input and pa["best_step"] == fz["encoders"][f"B.{task}"][2]
                seen.add(same)
                for level in D.levels(self.cohort, arm):
                    got, ref = a["fits"][f"{name}|{level}"], fz["fits"][f"B.{task}|{level}"]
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
        self.assertEqual(len(shas), 7 - sum(twin(arm, self.space.width) for arm in G.MASK))

    def test_later_repeat_reuses_the_choice_of_repeat_zero(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            with self.assertRaises(FileNotFoundError):
                self.go(1, "P2f", out)
            a0, a1 = self.go(0, "P2f", out), self.go(1, "P2f", out)
            for level in self.cohort.params.levels:
                key = f"B.P2.P2f|{level}"
                self.assertEqual(a1["fits"][key]["encoder_lr_ratio"], a0["fits"][key]["encoder_lr_ratio"])
                self.assertNotIn("tried", a1["fits"][key])
            fit = D.folder(out, NAME, MODEL, 0, 0, "P2f", 0) / "fit_B.P2.P2f_8.json"
            rec = json.loads(fit.read_text())
            rec["best_val"] *= 2
            fit.unlink()
            fit.write_text(json.dumps(rec))
            shutil.rmtree(D.folder(out, NAME, MODEL, 0, 0, "P2f", 1))
            with self.assertRaises(ValueError):
                self.go(1, "P2f", out)

    def test_dry_run_never_touches_test_patients(self):
        with tempfile.TemporaryDirectory() as d:
            out = self.copy(d)
            with mock.patch.object(DS.Fold, "test", side_effect=AssertionError("test patients encoded")):
                a = self.go(0, "P1s15", out, evaluate=False)
            self.assertNotIn("targets", a)

    def test_refuses_foreign_partners(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            for change, arm in (("fingerprint", "P1h15"), ("p1_step", "P1h15"), ("p2_step", "P2f"), ("p1_head", "P1s15"),
                                ("p2_head", "P2p"), ("targets", "P2f"), ("model", "P1f15"), ("arm", "P1m15")):
                root = base / change / "frozen"
                shutil.copytree(self.root, root)
                out = self.copy(base / change)
                path = DS.folder_for(root, NAME, MODEL, 0, 0, "main_B_0") / "audit.json"
                a = json.loads(path.read_text())
                if change == "fingerprint":
                    a["fingerprint"] = "x"
                elif change == "p1_step":
                    a["encoders"]["B.P1"][2] += 1
                elif change == "p2_step":
                    a["encoders"]["B.P2"][2] += 1
                elif change == "p1_head":
                    a["fits"]["B.P1|64"]["head_init_sha256"] = "x"
                elif change == "p2_head":
                    a["fits"]["B.P2|8"]["head_init_sha256"] = "x"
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
        self.assertEqual(len(t), 1260)
        self.assertEqual(len(set(t)), 1260)
        self.assertEqual([x[4] for x in t], [0] * 300 + [1] * 300 + [2] * 300 + [0] * 120 + [1] * 120 + [2] * 120)
        self.assertEqual({x[5] for x in t[:900]}, set(G.GRID))
        self.assertEqual({x[:2] for x in t}, set(G.SETTINGS))
        self.assertEqual({x[5] for x in t}, set(G.ARMS))
        self.assertEqual(t[0][:2], ("MSK", "M2"))


if __name__ == "__main__":
    unittest.main()
