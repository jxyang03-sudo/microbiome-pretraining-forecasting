"""Tests of the history-matched P1. Synthetic data only."""
import copy
import json
import os
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from submission.unified_abc_v1_p1mask import feasibility as V  # noqa: E402
from submission.unified_abc_v1_p1mask.test_feasibility import world  # noqa: E402
from submission.unified_abc_v1_p1mask.test_pretrain_rate import frozen  # noqa: E402
from . import matched as X  # noqa: E402

K, PT, tasks = (C.module(x) for x in ("core", "pretrain", "tasks"))
torch.set_num_threads(2)
STEPS = 128


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cohort, cls.space, cls.enc = world()
        cls.ref, cls.audit = frozen(cls.cohort, cls.space, cls.enc, steps=STEPS)

    def make(self, rate=0.15, context="matched", audit=None, enc=None, **kw):
        return X.MatchedRun(self.cohort, self.space, enc or self.enc, 0, rate, audit or self.audit, context=context, **kw)


class Acceptance(Base):
    def test_full_context_reproduces_the_frozen_p1_arm(self):
        run = self.make(context="full")
        while run.running:
            run.advance()
        self.assertEqual(run.base, self.audit["baseline_losses"][1])
        for (s, v), t in zip(run.history, self.audit["trace"]):
            self.assertEqual(s, t[0])
            self.assertAlmostEqual(v, t[2] * self.audit["baseline_losses"][1], places=12)
        self.assertEqual(PT.state_digest(run.encoder), PT.state_digest(self.ref.nets[1].encoder_state()))
        self.assertEqual(run.cells, self.ref.cells[1])

    def test_full_context_replay_refuses_a_different_archive(self):
        bad = copy.deepcopy(self.audit)
        bad["baseline_losses"][1] *= 1.01
        with self.assertRaises(ValueError):
            self.make(context="full", audit=bad, check=False)
        bad = copy.deepcopy(self.audit)
        bad["trace"][0][2] *= 1.01
        run = self.make(context="full", audit=bad, check=False)
        with self.assertRaises(ValueError):
            while run.running:
                run.advance()
        self.make(audit=bad, check=False)                       # the matched input is never compared with the archive

    def test_resume_equals_uninterrupted(self):
        make = lambda: self.make(stop_at=STEPS, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            one, two = X.folder(d, 0.15, 0), X.folder(d + "/b", 0.15, 0)
            self.assertEqual(X.R.execute(make, one, {"e": 1}, 1e9), 0)
            self.assertEqual(X.R.execute(make, two, {"e": 1}, 0.0), 75)
            self.assertEqual(X.R.execute(make, two, {"e": 1}, 1e9), 0)
            a, b = (json.loads((x / "audit.json").read_text()) for x in (one, two))
            self.assertEqual(a, b)

    def test_matched_differs_and_keeps_the_supervision(self):
        full, matched = self.make(context="full", check=False), self.make(check=False)
        for step in (1, 2, full.plan.S + 3):
            bf, rows, cf, _ = full.batch(step)
            bm, rows_m, cm, visits = matched.batch(step)
            self.assertEqual(X.R.rows_audit(rows), X.R.rows_audit(rows_m))
            for i, (_, s, j, cut, cols) in enumerate(rows):
                self.assertEqual(visits[i], tuple(range(cut + 1)) + (j,))
                n = len(visits[i])
                np.testing.assert_allclose(bm["times"][i, :n].numpy(), self.enc[s].weeks[list(visits[i])], atol=1e-6)
                self.assertEqual(int(bm["visit_mask"][i].sum()), n)
                tm = bm["target_mask"][i].numpy()
                self.assertEqual(int(tm.any(1).sum()), 1)
                self.assertEqual(int(np.flatnonzero(tm.any(1))[0]), n - 1)          # the target is the last input visit
                np.testing.assert_array_equal(np.flatnonzero(tm.any(0)), np.sort(cols))  # frozen 15% columns
                np.testing.assert_array_equal(cm[i], cf[i])
                # the masked target values are identical to those of the frozen P1 example
                np.testing.assert_array_equal(bm["targets"][i, n - 1].numpy(), self.enc[s].Z[j])
            self.assertEqual(int(bm["target_mask"].sum()), int(bf["target_mask"].sum()))

    def test_rates_nest_around_the_frozen_columns(self):
        runs = {r: self.make(r, check=False) for r in X.RATES}
        for step in (1, 5):
            cols = {r: run.batch(step)[2] for r, run in runs.items()}
            for i in range(len(cols[0.15])):
                self.assertTrue(set(cols[0.05][i]) <= set(cols[0.15][i]) <= set(cols[0.50][i]))
                for r in X.RATES:                   # the stream keys of the mask-rate supplement
                    np.testing.assert_array_equal(cols[r][i], V.nested(cols[0.15][i], self.space.width, [1, 0, step, i])[r])
                for r in X.RATES:
                    self.assertEqual(len(cols[r][i]), V.count(self.space.width, r))


class Leakage(Base):
    def outputs(self, enc, step=1, context="matched"):
        run = self.make(check=False, enc=enc, context=context)
        run.net.load_state_dict(self.ref.nets[1].state_dict())
        run.net.eval()
        b, rows, _, visits = run.batch(step)
        with torch.no_grad():
            return run.net.p1(b).numpy(), b, rows, visits

    def perturbed(self, rows, which):
        enc = copy.deepcopy(self.enc)
        for _, s, j, cut, cols in rows:
            n = len(enc[s].weeks)
            idx = {"between": list(range(cut + 1, j)), "after": list(range(j + 1, n)), "history": [cut],
                   "others": [v for v in range(n) if v != j],
                   "masked": None, "visible": None}[which]
            Z = enc[s].Z.copy()
            if which == "masked":
                Z[j, cols] += 3.0
            elif which == "visible":
                Z[j, np.setdiff1d(np.arange(Z.shape[1]), cols)] += 3.0
            else:
                Z[idx] += 3.0
            enc[s].Z = Z
        return enc

    def test_invisible_visits_never_change_the_prediction(self):
        base, b, rows, _ = self.outputs(self.enc)
        self.assertTrue(any(c + 1 < j for _, _, j, c, _ in rows) and any(j + 1 < len(self.enc[s].weeks) for _, s, j, _, _ in rows))
        for which in ("between", "after", "masked"):
            got, b2, _, _ = self.outputs(self.perturbed(rows, which))
            np.testing.assert_array_equal(got, base, err_msg=which)
            self.assertTrue(torch.equal(b2["values"], b["values"]), which)
        for which in ("history", "visible"):
            got, _, _, _ = self.outputs(self.perturbed(rows, which))
            self.assertFalse(np.array_equal(got, base), which)

    def test_prediction_does_not_depend_on_other_examples(self):
        run = self.make(check=False)
        run.net.eval()
        b, rows, cols, visits = run.batch(1)
        groups = {}
        for i, v in enumerate(visits):
            groups.setdefault(len(v), []).append(i)
        idx = max(groups.values(), key=len)
        self.assertGreater(len(idx), 1)
        with torch.no_grad():
            together = tasks.objective(run.net, C.module("pretrain").T.chunk(b, idx), False).numpy()
            for k, i in enumerate(idx):
                alone = tasks.objective(run.net, C.module("pretrain").T.chunk(b, [i]), False).numpy()[0]
                self.assertAlmostEqual(float(alone), float(together[k]), places=5)

    def test_panel_follows_the_same_rule(self):
        run = self.make(check=False)
        for n, ((e, ex), (_, s, i, cut, cols)) in enumerate(zip(run.panel.items[1], run.panel.audit)):
            self.assertEqual(ex["inp"].tolist(), list(range(cut + 1)) + [i])
            np.testing.assert_array_equal(np.flatnonzero(ex["target_mask"].any(0)), np.sort(cols))
        p2 = run.panel.items[0]
        for (e, ex), (_, s, i, cut, _) in zip(p2, run.panel.audit):              # the P2 items stay those of the frozen panel
            self.assertEqual(ex["inp"].tolist(), list(range(cut + 1)))
            self.assertEqual(ex["query"].tolist(), [i])


class Single(Base):
    """The separate view of comparison A on the B rows: the target visit alone, at its own time."""
    def test_inputs_and_supervision(self):
        full, single = self.make(context="full", check=False), self.make(context="single", check=False)
        for step in (1, 2, full.plan.S + 3):
            bf, rows, cf, _ = full.batch(step)
            bs, rows_s, cs, visits = single.batch(step)
            self.assertEqual(X.R.rows_audit(rows), X.R.rows_audit(rows_s))
            self.assertEqual(bs["visit_mask"].shape[1], 1)
            for i, (_, s, j, cut, cols) in enumerate(rows):
                self.assertEqual(visits[i], (j,))
                self.assertAlmostEqual(float(bs["times"][i, 0]), float(self.enc[s].weeks[j]), places=5)
                np.testing.assert_array_equal(np.flatnonzero(bs["target_mask"][i, 0].numpy()), np.sort(cols))
                np.testing.assert_array_equal(cs[i], cf[i])
                np.testing.assert_array_equal(bs["targets"][i, 0].numpy(), self.enc[s].Z[j])
            self.assertEqual(int(bs["target_mask"].sum()), int(bf["target_mask"].sum()))
        for (e, ex), (_, s, i, cut, cols) in zip(single.panel.items[1], single.panel.audit):
            self.assertEqual(ex["inp"].tolist(), [0])
            self.assertEqual(len(e.weeks), 1)
            self.assertEqual(float(e.weeks[0]), float(self.enc[s].weeks[i]))
            np.testing.assert_array_equal(np.flatnonzero(ex["target_mask"][0]), np.sort(cols))

    def test_no_other_visit_enters(self):
        L = Leakage("test_panel_follows_the_same_rule")
        L.cohort, L.space, L.enc, L.ref, L.audit = self.cohort, self.space, self.enc, self.ref, self.audit
        base, b, rows, _ = L.outputs(self.enc, context="single")
        for which in ("others", "masked"):
            got, _, _, _ = L.outputs(L.perturbed(rows, which), context="single")
            np.testing.assert_array_equal(got, base, err_msg=which)
        got, _, _, _ = L.outputs(L.perturbed(rows, "visible"), context="single")
        self.assertFalse(np.array_equal(got, base))

    def test_folder_and_load(self):
        self.assertNotEqual(X.folder("x", 0.15, 0, "single"), X.folder("x", 0.15, 0))
        self.assertEqual(X.label(0.15, "single"), "P1s15")
        make = lambda: self.make(context="single", stop_at=64, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            dest = X.folder(d, 0.15, 0, "single")
            self.assertEqual(X.R.execute(make, dest, {"e": 1}, 0.0), 0)
            a = json.loads((dest / "audit.json").read_text())
            a["frozen_common_step"] = 64
            (dest / "audit.json").unlink()
            (dest / "audit.json").write_text(json.dumps(a))
            state, _ = X.load_encoder(d, 0.15, 0, self.space, "single")
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            with self.assertRaises(FileNotFoundError):
                X.load_encoder(d, 0.15, 0, self.space)


class Counting(Base):
    def test_removed_by_hand(self):
        self.assertEqual(X.removed(8, 5, 2), (2, 2, 8, 4))
        self.assertEqual(X.removed(4, 3, 2), (0, 0, 4, 4))
        s = X.count_summary([X.removed(8, 5, 2), X.removed(4, 3, 2)], [0.25, 0.75])
        self.assertAlmostEqual(s["share_between"], 0.25)
        self.assertAlmostEqual(s["share_any"], 0.25)
        self.assertAlmostEqual(s["removed_share_of_context"]["mean"], 0.25 * 4 / 8)
        self.assertAlmostEqual(s["history"]["mean"], 0.25 * 3 + 0.75 * 3)
        self.assertAlmostEqual(s["share_history_two"], 0.0)
        s = X.count_summary([X.removed(8, 5, 1), X.removed(4, 3, 2)], [0.25, 0.75])
        self.assertAlmostEqual(s["share_history_two"], 0.25)

    def test_counts_match_the_plan(self):
        audits = {0: self.audit}
        out = X.counts(self.cohort, self.space, self.enc, audits)
        plan = tasks.Plan("B", self.cohort, self.enc, PT.people_for(self.cohort, "main")[0], K.SEEDS[0])
        rows = [r for step in range(1, STEPS + 1) for r in plan.step(step)[2][0]]
        after = np.mean([len(self.enc[s].weeks) - j - 1 > 0 for _, s, j, _, _ in rows])
        self.assertEqual(out["training"]["0"]["targets"], len(rows))
        self.assertAlmostEqual(out["training"]["0"]["share_after"], float(after))
        bad = dict(copy.deepcopy(self.audit), supervision_sha256=["x", "x"])
        with self.assertRaises(ValueError):
            X.counts(self.cohort, self.space, self.enc, {0: bad})


class Identity(Base):
    def test_checks(self):
        for key, value in (("initial_sha256", ["x", "x"]), ("seeds", {"train": 1}), ("S", 1), ("transform", "x")):
            with self.assertRaises(ValueError, msg=key):
                self.make(audit=dict(copy.deepcopy(self.audit), **{key: value}), check=False)
        for rate, context in ((0.30, "matched"), (0.15, "causal")):
            with self.assertRaises(ValueError):
                self.make(rate, context, check=False)
        with self.assertRaises(ValueError):
            X.visits_for("matched", 5, 2, 2)

    def test_execute_and_load(self):
        make = lambda: self.make(0.50, stop_at=64, check=False)  # noqa: E731
        with tempfile.TemporaryDirectory() as d:
            dest = X.folder(d, 0.50, 0)
            self.assertEqual(X.R.execute(make, dest, {"e": 1}, 0.0), 0)                # 64 is the last step: no slice
            a = json.loads((dest / "audit.json").read_text())
            self.assertEqual((a["context"], a["rate"], a["updates"]), ("matched", 0.50, 64))
            a["frozen_common_step"] = 64
            (dest / "audit.json").unlink()
            (dest / "audit.json").write_text(json.dumps(a))
            state, _ = X.load_encoder(d, 0.50, 0, self.space)
            self.assertEqual(PT.state_digest(state), a["encoder"][1])
            a["context"] = "full"
            (dest / "audit.json").unlink()
            (dest / "audit.json").write_text(json.dumps(a))
            with self.assertRaises(ValueError):
                X.load_encoder(d, 0.50, 0, self.space)


if __name__ == "__main__":
    unittest.main()
