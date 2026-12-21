"""Deterministic tests on synthetic data: rules, pairing, resume, fault injection, statistics."""
import copy
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from unittest import mock

import numpy as np
import torch

from benchmarks.hmp2_pretrain_v1.data import Participant, Preprocessor
from benchmarks.hmp2_pretrain_v1 import training as T
from benchmarks.tpatchgnn_pilot_v1 import models as FROZEN
from . import accept, cohorts as C, core as K, downstream as DS, freeze as F, models as M, pretrain as PT, provenance as P
from . import run as RUN
from . import stats, stopping, synthetic, tasks
from .stopping import PairedStop

torch.set_num_threads(2)
SMALL_C = 16


def build(params=C.HMP2, **kw):
    cohort = synthetic.make(params, **kw)
    space, enc = synthetic.encoded(cohort)
    return cohort, space, enc


class Rules(unittest.TestCase):
    def test_prefix_is_nested_and_balanced(self):
        ids = [f"p{i:02d}" for i in range(80)]
        strat = {p: "a" if i < 40 else "b" if i < 60 else "c" for i, p in enumerate(ids)}
        order = K.prefix(ids, strat, np.random.default_rng(1))
        self.assertEqual(sorted(order), ids)
        self.assertEqual({strat[p] for p in order[:3]}, {"a", "b", "c"})
        for n in C.HMP2.levels:
            c = Counter(strat[p] for p in order[:n])
            for s, share in (("a", .5), ("b", .25), ("c", .25)):
                self.assertLessEqual(abs(c[s] - share * n), 1.0)

    def test_roster_sizes_and_failure(self):
        ids = [f"p{i:03d}" for i in range(100)]
        val, train = K.roster(ids, ids[:20], dict.fromkeys(ids, "all"), 0, 0, 16, 64)
        self.assertEqual((len(val), len(train)), (16, 64))
        self.assertFalse(set(val) & set(train) or set(ids[:20]) & (set(val) | set(train)))
        with self.assertRaises(ValueError):
            K.roster(ids, ids[:21], dict.fromkeys(ids, "all"), 0, 0, 16, 64)

    def test_holdout_per_source(self):
        src = {f"a{i:02d}": "a" for i in range(50)} | {f"b{i:02d}": "b" for i in range(25)}
        h = K.holdout(src, .1)
        self.assertEqual(Counter(src[p] for p in h), {"a": 5, "b": 3})   # floor(2.5 + .5) = 3
        self.assertEqual(h, K.holdout(dict(reversed(list(src.items()))), .1))
        self.assertEqual(Counter(src[p] for p in K.holdout(src, .15)), {"a": 8, "b": 4})

    def test_gap_window_hand_computed(self):
        # two people: one target each would be weight 1; person 2 has two targets with weight 1/2
        self.assertEqual(K.gap_window([(0, [10]), (0, [20, 40])]), (10, 40))
        # one person with many targets must not dominate: patient-equal 10% is 1, target-equal 10% would be 50
        self.assertEqual(K.gap_window([(0, [1]), (0, [50] * 30)]), (1, 50))
        self.assertEqual(K.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], .5), 2)
        self.assertEqual(K.weighted_quantile([3, 1, 2], [1, 8, 1], .5), 1)

    def test_pairs(self):
        self.assertEqual(K.pairs([0, 5, 10, 40], (6, 35)), {3: [1, 2]})
        self.assertEqual(K.pairs([0, 5], (1, 10)), {})                    # one history day is not enough
        self.assertEqual(K.pairs([0, 1, 7], (6, 6)), {2: [1]})            # closed window on both ends

    def test_quotas_against_brute_force(self):
        self.assertEqual(K.quotas(10, {"a": 50, "b": 30, "c": 20}, {"a": 9, "b": 9, "c": 9}), {"a": 5, "b": 3, "c": 2})
        q = K.quotas(10, {"a": 50, "b": 30, "c": 20}, {"a": 2, "b": 9, "c": 9})
        self.assertEqual(q, {"a": 2, "b": 5, "c": 3})                     # 8 left: 4.8 / 3.2
        rng = np.random.default_rng(3)
        for _ in range(300):
            cap = {s: int(rng.integers(0, 9)) for s in "abcd"}
            w = {s: int(rng.integers(1, 50)) for s in "abcd"}
            total = int(rng.integers(1, 25))
            if sum(cap.values()) < total:
                with self.assertRaises(ValueError):
                    K.quotas(total, w, cap)
                continue
            q = K.quotas(total, w, cap)
            self.assertEqual(sum(q.values()), total)
            self.assertTrue(all(0 <= q[s] <= cap[s] for s in cap))

    def test_blocks_cover_once_without_repeating_a_person(self):
        rng = np.random.default_rng(0)
        for n in (45, 64, 179):
            groups = {f"p{i:03d}": [(f"p{i}", j) for j in range(int(rng.integers(1, 5)))] for i in range(n)}
            b = K.blocks(groups, np.random.default_rng(n))
            flat = [t for block in b for _, t in block]
            self.assertEqual(sorted(flat), sorted(t for v in groups.values() for t in v))
            self.assertEqual(len(b), K.steps_per_pass(len(flat)))
            sizes = [len(x) for x in b]
            self.assertLessEqual(max(sizes), 16)
            self.assertLessEqual(max(sizes) - min(sizes), 1)
            for block in b:
                self.assertEqual(len({p for p, _ in block}), len(block))
        with self.assertRaises(ValueError):
            K.blocks({"a": list(range(40)), "b": [1]}, rng)

    def test_mask(self):
        for w in (3, 12, 140, 236):
            c = K.mask_columns(w, np.random.default_rng(w))
            self.assertEqual(len(set(c.tolist())), min(w - 1, max(2, int(w * .15 + .5))))


class Data(unittest.TestCase):
    def test_space_matches_frozen_preprocessor(self):
        rng = np.random.default_rng(5)
        names = [f"k__B|g__G{j // 3}|s__S{j}" for j in range(30)]
        people, parts = [], []
        for i in range(60):
            x = rng.gamma(.3, 1, (3, 30)) * (rng.random(30) < np.linspace(.02, .9, 30))
            x = (x + (np.arange(30) == 29) * .1)
            x = x / x.sum(1, keepdims=True)
            people.append(C.Person(f"p{i}", "s", {f"p{i}": (np.array([0, 7, 14]), x)}))
            parts.append(Participant(f"p{i}", "s", [0, 1, 2], x))
        a, b = C.Space().fit(people, names), Preprocessor().fit(parts, names)
        self.assertEqual(a.names, b.names)
        self.assertEqual(a.eps, b.eps)
        for u, v in ((a.mean, b.mean), (a.sd, b.sd), (a.M, b.M)):
            np.testing.assert_array_equal(u, v)
        x = parts[3].X
        np.testing.assert_allclose(a.transform(x), b.transform(x), rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.to_clr(a.transform(x)), a.clr(a.compose(x)), atol=1e-10)

    def test_forced_other_and_unseen_taxa(self):
        x = np.full((2, 4), .25)
        p = [C.Person(f"p{i}", "s", {f"p{i}": (np.array([0, 1]), x)}) for i in range(5)]
        s = C.Space().fit(p, ["g__a", "g__b", "g__unclassified", "g__c"], {"g__unclassified"})
        self.assertEqual(s.names, ["g__a", "g__b", "g__c", "other"])
        self.assertEqual(s.M[2].tolist(), [0, 0, 0, 1])

    def test_transform_ignores_validation_and_downstream(self):
        cohort, space, _ = build()
        before = space.digest()
        for k in cohort.val:
            for s, (d, x) in cohort.pool[k].segments.items():
                cohort.pool[k].segments[s] = (d, np.roll(x, 1, axis=1))
        for p in cohort.down.values():
            for s, (d, x) in p.segments.items():
                p.segments[s] = (d, np.roll(x, 1, axis=1))
        self.assertEqual(C.fit_space(cohort).digest(), before)

    def test_space_file_round_trip_and_tampering(self):
        _, space, _ = build()
        with tempfile.TemporaryDirectory() as d:
            space.save(Path(d) / "s.npz")
            self.assertEqual(C.Space.load(Path(d) / "s.npz").digest(), space.digest())
            a = dict(np.load(Path(d) / "s.npz"))
            a["eps"] = a["eps"] * 2
            np.savez(Path(d) / "t.npz", **a)
            with self.assertRaises(ValueError):
                C.Space.load(Path(d) / "t.npz")

    def test_chunks_keep_their_original_days(self):
        x = np.full((1, 2), .5)
        rows = lambda n: np.repeat(x, n, 0)  # noqa: E731
        out = C.attach_tail([("p|0", list(range(26)), rows(26)), ("p|1", [40, 47], rows(2))])
        self.assertEqual([v[0].tolist() for v in out.values()], [list(range(26)), [40, 47]])
        out = C.attach_tail([("p|0", list(range(26)), rows(26)), ("p|1", [26], rows(1))])      # 27 visits: one-day tail
        self.assertEqual(list(out), ["p|0"])
        self.assertEqual(out["p|0"][0].tolist(), list(range(27)))
        self.assertEqual(out["p|0"][1].shape, (27, 2))
        for bad in ([("p|0", [0, 5], rows(2)), ("p|1", [5, 9], rows(2))], [("p|0", [0, 5], rows(2)), ("p|1", [0, 7], rows(2))]):
            with self.assertRaises(ValueError):
                C.attach_tail(bad)

    def test_frozen_days_replay(self):
        from . import cmd_days
        rng = np.random.default_rng(0)
        items = [(float(d), rng.dirichlet(np.ones(4))) for d in range(5, 32)] + [(None, rng.dirichlet(np.ones(4)))]
        seg = cmd_days.segments(items)
        from benchmarks.hmp2_extpretrain_v2.data_v2 import group_days
        old = group_days(items)
        self.assertEqual([len(x) for _, x in seg], [len(x) for _, x in old])
        for (d, x), (w, y) in zip(seg, old):
            np.testing.assert_array_equal(x, y)
            if d is not None:
                np.testing.assert_allclose((np.array(d) - d[0]) / 7, w)
        self.assertEqual([d for d, _ in seg if d is not None], [[float(v) for v in range(5, 31)], [31.0]])

    def test_consumer_rejects_every_deviation_of_the_frozen_days(self):
        x = np.full((1, 2), .5)
        part = lambda pid, w: Participant(pid, "external", w, np.repeat(x, len(w), 0))  # noqa: E731
        parts = [part("s|p|0", [0, 1]), part("s|p|1", [0, 2]), part("s|q|0", [0])]
        owners = ["s|p", "s|p", "s|q"]
        good = {"s|p|0": [3, 10], "s|p|1": [40, 54], "s|q|0": None}
        out = C.dated_chunks(parts, owners, good)
        self.assertEqual([(n, d) for n, _, d, _ in out["s|p"]], [(0, [3, 10]), (1, [40, 54])])
        self.assertNotIn("s|q", out)
        for bad in ({k: v for k, v in good.items() if k != "s|p|1"}, {**good, "x|y|0": [1]}, {**good, "s|p|0": [100, 120]},
                    {**good, "s|p|0": None}, {**good, "s|p|0": [3]}, {**good, "s|p|0": [10, 3]}, {**good, "s|p|0": [3.5, 10.5]}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                C.dated_chunks(parts, owners, bad)
        with self.assertRaises(ValueError):                                 # a whole chunk is missing from the cache
            C.dated_chunks([parts[0], part("s|p|2", [0, 2])], ["s|p", "s|p"], {"s|p|0": [3, 10], "s|p|2": [40, 54]})
        with self.assertRaises(ValueError):                                 # duplicate sequence
            C.dated_chunks([parts[0], parts[0]], ["s|p", "s|p"], {"s|p|0": [3, 10]})

    def test_days_file_is_pinned(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "days.json"
            f.write_text("{}")
            with mock.patch("benchmarks.hmp2_extpretrain_v2.data_v2.load", lambda *_: {"pool": []}), \
                    mock.patch("benchmarks.hmp2_extpretrain_v2.data_v2.read_cmd_metadata", lambda *_: []), \
                    self.assertRaisesRegex(ValueError, "replayed file"):
                C.load_hmp2(days_file=f)

    def test_hmp2_history_starts_at_day_0(self):
        c = synthetic.make()
        self.assertEqual(c.history_index(np.array([-7, 0, 56, 57])).tolist(), [1, 2])

    def test_content_digest_sees_every_input(self):
        a = synthetic.make()
        ref = a.content_digest()
        self.assertEqual(synthetic.make().content_digest(), ref)
        k = sorted(a.pool)[0]
        s = next(iter(a.pool[k].segments))

        def days(c):
            d, x = c.pool[k].segments[s]
            c.pool[k].segments[s] = (d + 1, x)

        def value(c):
            d, x = c.pool[k].segments[s]
            c.pool[k].segments[s] = (d, np.roll(x, 1, axis=1))

        def source(c):
            c.pool[k].source = "other"

        def newborn(c):
            c.pool[k].newborn = not c.pool[k].newborn

        def stratum(c):
            c.down[sorted(c.down)[0]].stratum = "x"

        def fold(c):
            c.test_fold = {**c.test_fold, (0, 0): c.test_fold[0, 1], (0, 1): c.test_fold[0, 0]}

        def partition(c):
            c.val = set(sorted(c.val)[1:])

        for change in (days, value, source, newborn, stratum, fold, partition):
            c = synthetic.make()
            change(c)
            with self.subTest(change=change.__name__):
                self.assertNotEqual(c.content_digest(), ref)

    def test_merge_days(self):
        d, x = C.merge_days([5, 0, 5], [[.5, .5], [1, 0], [.1, .9]])
        self.assertEqual(d.tolist(), [0, 5])
        np.testing.assert_allclose(x, [[1, 0], [.3, .7]])

    def test_genuine_zero_is_observed(self):
        cohort, space, enc = build()
        k = sorted(cohort.train)[0]
        s, (d, x) = next(iter(cohort.pool[k].segments.items()))
        x = x.copy()
        x[0, 0] = 0
        x[0] /= x[0].sum()
        z = space.transform(x)
        b = tasks.collate([tasks.p1_example({s: C.Encoded(s, C.model_time(cohort.params, d), z.astype(np.float32))}[s] and
                                            {s: C.Encoded(s, C.model_time(cohort.params, d), z.astype(np.float32))},
                                            s, tuple(range(len(d))), 1, np.array([1, 2]), False)])
        self.assertEqual(float(b["cell_mask"][0, 0].sum()), space.width)
        self.assertTrue(np.all(np.isfinite(z)))

    def test_cohort_rejects_leakage(self):
        c = synthetic.make()
        k = next(iter(c.down))
        with self.assertRaises(ValueError):
            C.Cohort(c.params, c.features, {**c.pool, k: c.down[k]}, c.down, c.test_fold)
        bad = copy.deepcopy(c.pool)
        p = next(iter(bad.values()))
        s = next(iter(p.segments))
        p.segments[s] = (p.segments[s][0][:1], p.segments[s][1][:1])
        p.segments = {s: p.segments[s]}
        with self.assertRaises(ValueError):
            C.Cohort(c.params, c.features, bad, c.down, c.test_fold)

    def test_eligibility_needs_two_history_days(self):
        c = synthetic.make(C.MSK)
        k = sorted(c.down)[0]
        d, x = c.down[k].segments[k]
        self.assertIn(k, c.eligible())
        c.down[k].segments[k] = (np.array([10, 40]), x[:2])
        self.assertNotIn(k, c.eligible())


class TimeAndModels(unittest.TestCase):
    def test_patches(self):
        for params, days, want in (
                (C.HMP2, [0, 13, 14, 55, 56, 405, 406, 419, 900], [0, 0, 1, 3, 4, 28, 29, 29, 29]),
                (C.HMP2_WIDE, [0, 27, 28, 56, 391, 392, 900], [0, 0, 1, 2, 13, 14, 14]),
                (C.MSK, [-30, -16, -15, -1, 0, 14, 15, 28, 74, 75, 84], [0, 0, 1, 1, 2, 2, 3, 3, 6, 7, 7])):
            e = M.TPGEncoder(5, C.patch_width(params))
            self.assertEqual(e.P, 30 if params is C.HMP2 else 15 if params is C.HMP2_WIDE else 8)
            t = torch.tensor(C.model_time(params, days), dtype=torch.float32)
            self.assertEqual(e.window(t).tolist(), want)

    def test_every_integer_day_falls_into_its_exact_patch(self):
        for params, days in ((C.HMP2, range(0, 420)), (C.MSK, range(-30, 85))):
            e = M.TPGEncoder(5, C.patch_width(params))
            t = torch.tensor(C.model_time(params, list(days)), dtype=torch.float32)
            want = [min((d + params.offset) // params.block, e.P - 1) for d in days]
            self.assertEqual(e.window(t).tolist(), want)

    def test_time_is_normalised_once(self):
        self.assertAlmostEqual(float(C.model_time(C.HMP2, [420])[0]) / 60, 1.0)
        self.assertAlmostEqual(float(C.model_time(C.HMP2, [14])[0]), 2.0)         # unchanged: weeks
        self.assertAlmostEqual(float(C.model_time(C.MSK, [-30])[0]), 0.0)
        self.assertAlmostEqual(float(C.model_time(C.MSK, [90])[0]) / 60, 1.0)

    def test_tpg_reproduces_frozen_adapter_at_width_8(self):
        seeds = {"encoder": 1, "head": 2, "pretext": 3}
        a, b = M.NetTPG(7, seeds, 8.0), FROZEN.NetTPG(7, seeds)
        self.assertEqual(list(a.state_dict()), list(b.state_dict()))
        for x, y in zip(a.state_dict().values(), b.state_dict().values()):
            self.assertTrue(torch.equal(x, y))
        batch = self.batch(7)
        a.eval(), b.eval()
        np.testing.assert_allclose(a.forecast(batch).detach().numpy(), b.forecast(batch).detach().numpy(), atol=1e-6)
        for seed in range(5):                                               # several visits inside one patch
            b2 = self.batch(7, n=4, v=9, seed=seed)
            b2["times"] = torch.sort(torch.rand(4, 9, generator=torch.Generator().manual_seed(seed)) * 70, 1)[0]
            for out in ("forecast", "p1"):
                np.testing.assert_allclose(getattr(a, out)(b2).detach().numpy(), getattr(b, out)(b2).detach().numpy(), atol=2e-6)
        for net in (a, b):
            net.zero_grad()
            net.p1(b2).pow(2).sum().backward()
        for (n, p), q in zip(a.named_parameters(), b.parameters()):
            if p.grad is not None:
                np.testing.assert_allclose(p.grad.numpy(), q.grad.numpy(), rtol=2e-3, atol=2e-4, err_msg=n)

    @staticmethod
    def batch(F, n=3, v=5, seed=0):
        g = torch.Generator().manual_seed(seed)
        vm = torch.ones(n, v, dtype=torch.bool)
        vm[1, 3:] = False
        cm = vm.unsqueeze(-1).float().expand(n, v, F).clone()
        tm = torch.zeros(n, v, F)
        tm[:, 1, 2] = 1
        cm = cm * (1 - tm)
        return {"values": torch.randn(n, v, F, generator=g) * cm, "cell_mask": cm, "visit_mask": vm, "target_mask": tm,
                "times": torch.linspace(.3, 50.3, v).expand(n, v).clone() * vm, "pids": list(range(n)),
                "q_times": torch.tensor([[52., 55.]] * n), "q_mask": torch.ones(n, 2, dtype=torch.bool),
                "targets": torch.randn(n, v, F, generator=g)}

    def test_finite_outputs_gradients_and_invariances(self):
        for model, width in (("M2", 2.0), ("TPG", 2.0), ("TPG", 7.5)):
            for F in (5, 13):
                net = M.make(model, F, {"encoder": 1, "head": 2, "pretext": 3}, width)
                b = self.batch(F)
                for out in (net.p1(b), net.p2(dict(b)), net.forecast(b)):
                    self.assertTrue(torch.isfinite(out).all())
                (net.p1(b).pow(2).mean() + net.forecast(b).pow(2).mean()).backward()
                self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))
                net.eval()
                with torch.no_grad():
                    full = net.forecast(b)
                    for i in range(3):
                        one = T.chunk({k: v for k, v in b.items() if k not in ("target_mask",)} | {
                            "targets": torch.zeros(3, 2, F)}, [i])
                        np.testing.assert_allclose(net.forecast(one)[0].numpy(), full[i].numpy(), atol=2e-5)
                    perm = [2, 0, 1]
                    shuffled = {k: (v[perm] if torch.is_tensor(v) else v) for k, v in b.items()}
                    np.testing.assert_allclose(net.forecast(shuffled).numpy(), full[perm].numpy(), atol=2e-5)

    def test_hidden_and_future_values_do_not_matter(self):
        for model in M.MODELS:
            net = M.make(model, 6, {"encoder": 1, "head": 2, "pretext": 3}, 2.0).eval()
            b = self.batch(6)
            with torch.no_grad():
                ref1, ref2 = net.p1(b), net.forecast(b)
                c = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in b.items()}
                c["targets"] += 100
                np.testing.assert_array_equal(net.forecast(c).numpy(), ref2.numpy())
                np.testing.assert_array_equal(net.p1(c).numpy(), ref1.numpy())
                c["values"] = torch.where(c["cell_mask"] > 0, c["values"], torch.full_like(c["values"], 9.))
                np.testing.assert_allclose(net.forecast(c).numpy(), ref2.numpy(), atol=1e-6)


class Pairing(unittest.TestCase):
    def test_all_schedules_and_panels_both_cohorts(self):
        for params in (C.HMP2, C.MSK):
            cohort, space, enc = build(params)
            accept.identity(cohort)
            accept.rosters(cohort, space)
            for c in K.COMPARISONS:
                lists = tasks.c_lists(cohort, cohort.train, total=SMALL_C)[0] if c == "C" else None
                for repeat in (0, 2):
                    accept.schedule(cohort, space, enc, c, repeat, passes=4, lists=lists)
                accept.panel_check(cohort, space, enc, c)
            for c in "AB":
                accept.panel_check(cohort, space, enc, c, "nonewborn")
                accept.schedule(cohort, space, enc, c, 1, "nonewborn", passes=2)

    def test_schedule_is_a_pure_function_of_seed_and_step(self):
        cohort, _, enc = build()
        for c in "AB":
            a, b = (tasks.Plan(c, cohort, enc, cohort.train, 5) for _ in range(2))
            for s in (1, 7, 40):
                a.step(3)
                self.assertEqual(a.step(s)[2], b.step(s)[2])
            other = tasks.Plan(c, cohort, enc, cohort.train, 6)
            self.assertNotEqual(a.step(1)[2], other.step(1)[2])

    def test_schedule_is_shared_across_models(self):
        cohort, space, enc = build()
        runs = [PT.Run(cohort, space, enc, "A", m, 0) for m in M.MODELS]
        for s in (1, 5):
            self.assertEqual(runs[0].plan.step(s)[2], runs[1].plan.step(s)[2])
        self.assertEqual(runs[0].panel.audit, runs[1].panel.audit)

    def test_c_lists_are_exact(self):
        cohort, _, _ = build()
        lists, q = tasks.c_lists(cohort, cohort.train, total=SMALL_C)
        self.assertEqual(sum(q.values()), SMALL_C)
        for linked, single in lists.values():
            self.assertEqual((len(linked), len(single)), (SMALL_C, 4 * SMALL_C))
            weeks = lambda items: Counter((cohort.pool[k].source, int(cohort.pool[k].segments[s][0][i]) // 7) for k, s, i in items)  # noqa: E731
            self.assertEqual(weeks([(k, s, i) for k, (s, v) in linked.items() for i in v]),
                             weeks([(k, s, i) for k, (s, i) in single.items()]))
            self.assertFalse((set(linked) | set(single)) & (cohort.val | set(cohort.down)))
        with self.assertRaises(ValueError):
            tasks.c_lists(cohort, cohort.train, total=200)

    def test_newborn_variant(self):
        cohort, _, _ = build()
        train, val = PT.people_for(cohort, "nonewborn")
        self.assertFalse(any(cohort.pool[k].newborn for k in train | val))
        self.assertTrue(train < cohort.train and val < cohort.val)
        with self.assertRaises(ValueError):
            PT.people_for(cohort, "other")

    def test_panel_loss_is_patient_equal(self):
        cohort, space, enc = build()
        panel = tasks.Panel("A", cohort, enc, cohort.val)
        by = Counter()
        for row, w in zip(panel.audit, panel.weights):
            by[row[0]] += w
        np.testing.assert_allclose(list(by.values()), 1 / len(by))
        # hand-computed: a predictor whose per-example loss is the number of visible visits
        got = panel.loss(lambda b: b["visit_mask"].sum(1).numpy().astype(float), 0, 5)
        want = np.mean([np.mean([len(cohort.pool[k].segments[cohort.pool[k].longest()][0])]) for k in sorted(cohort.val)])
        self.assertAlmostEqual(got, want)

    def test_panel_weights_with_unequal_visit_counts(self):
        cohort, space, enc = build()
        short = sorted(cohort.val)[0]
        s = cohort.pool[short].longest()
        d, x = cohort.pool[short].segments[s]
        cohort.pool[short].segments = {s: (d[:2], x[:2])}
        panel = tasks.Panel("A", cohort, C.encode(cohort, space, [cohort.pool[k] for k in sorted(cohort.pool)]), cohort.val)
        rows = Counter(r[0] for r in panel.audit)
        self.assertEqual(rows[short], 2 * tasks.PANELS)
        self.assertEqual(max(rows.values()), 4 * tasks.PANELS)
        by = Counter()
        for row, w in zip(panel.audit, panel.weights):
            by[row[0]] += w
        np.testing.assert_allclose(list(by.values()), 1 / len(by))

    def test_zero_sum_reference(self):
        cohort, space, enc = build()
        panel = tasks.Panel("A", cohort, enc, cohort.val)
        b = panel.baselines(0, space)
        self.assertGreater(b["training_mean"], 0)
        e, ex = panel.items[0][0]
        row = int(np.flatnonzero(ex["target_mask"].any(1))[0])
        clr = space.to_clr(e.Z[row])
        self.assertLess(abs(clr.sum()), 1e-3)

    # ---- fault injection: each corrupted batch must be rejected
    def corrupt(self, comparison, edit, arm):
        cohort, space, enc = build()
        lists = tasks.c_lists(cohort, cohort.train, total=SMALL_C)[0][K.SEEDS[0]] if comparison == "C" else None
        plan = tasks.Plan(comparison, cohort, enc, cohort.train, K.SEEDS[0], lists)
        original = plan.step

        def bad(step):
            batches, ids, audits = original(step)
            batches = [dict(b) for b in batches]
            out = edit(batches[arm], batches, audits)
            return tuple(batches), ids, out or audits

        truth = accept.Truth(cohort, space)
        accept.step_check(truth, plan, 1, lists)
        plan.step = bad
        with self.assertRaises(ValueError):
            accept.step_check(truth, plan, 1, lists)

    def test_injected_faults(self):
        def move_mask(b, *_):
            b["target_mask"] = b["target_mask"].roll(1, 2)

        def reveal(b, *_):
            b["cell_mask"] = torch.ones_like(b["cell_mask"])

        def shift_time(b, *_):
            b["times"] = b["times"] + 1

        def wrong_target(b, *_):
            b["targets"] = b["targets"] + .5

        def linked_view(b, batches, _):
            batches[1] = batches[0]

        def leak_value(b, *_):
            b["values"] = b["values"] + 1

        def wrong_query(b, *_):
            b["q_times"] = b["q_times"] + 1

        def same_person(_, batches, audits):
            a = copy.deepcopy(audits)
            a[0][1][0] = a[0][0][0]
            return a

        def other_history(b, *_):
            """Times, masks and targets stay; only the abundances of visible visits are exchanged."""
            b["values"] = b["values"].roll(1, 0) * b["cell_mask"]

        def drop_one(_, batches, audits):
            for k in list(batches[1]):
                batches[1][k] = batches[1][k][:-1]
            a = copy.deepcopy(audits)
            return a[0], a[1][:-1]

        def other_person(_, batches, audits):
            a = copy.deepcopy(audits)
            a[1][0][0] = a[1][1][0] + "x"
            return a

        for c, edit, arm in (("B", other_history, 0), ("A", other_history, 0), ("C", other_history, 0), ("C", drop_one, 1),
                             ("A", drop_one, 1), ("C", other_person, 1),
                             ("A", move_mask, 1), ("A", reveal, 0), ("A", shift_time, 1), ("A", wrong_target, 1),
                             ("A", linked_view, 1), ("A", leak_value, 1), ("B", wrong_query, 0), ("B", wrong_target, 0),
                             ("B", shift_time, 1), ("B", shift_time, 0), ("B", reveal, 1), ("B", same_person, 0),
                             ("C", linked_view, 1), ("C", reveal, 0), ("C", leak_value, 1), ("A", same_person, 0)):
            with self.subTest(comparison=c, fault=edit.__name__, arm=arm):
                self.corrupt(c, edit, arm)

    def test_c_batches_have_equal_sizes_at_every_step(self):
        rng = np.random.default_rng(0)
        linked = {f"p{i:03d}": [(f"p{i}", j) for j in range(4)] for i in range(179)}
        single = {f"q{i:03d}": [(f"q{i}", 0)] for i in range(716)}
        for _ in range(20):
            a, b = K.paired_blocks(linked, single, rng)
            self.assertEqual([len(x) for x in a], [len(x) for x in b])
            self.assertEqual(sorted(t for x in b for _, t in x), sorted(t for v in single.values() for t in v))
        self.assertEqual(Counter(len(x) for x in a), {16: 41, 15: 4})
        with self.assertRaises(ValueError):
            K.paired_blocks(linked, dict(list(single.items())[:-1]), rng)

    def test_c_plan_uses_equal_batches_when_blocks_are_uneven(self):
        """17 blocks: 68 targets in 5 batches of 13 or 14; every update of every seed must use the same size in both arms."""
        cohort, space, enc = build()
        lists, _ = tasks.c_lists(cohort, cohort.train, total=17)
        sizes = Counter()
        for repeat in range(3):
            plan = tasks.Plan("C", cohort, enc, cohort.train, K.SEEDS[repeat], lists[K.SEEDS[repeat]])
            self.assertEqual(plan.S, 5)
            for step in range(1, 101):
                (a, b), ids, _ = plan.step(step)
                self.assertEqual((len(a["pids"]), len(ids[0])), (len(b["pids"]), len(ids[1])))
                sizes[len(a["pids"])] += 1
        self.assertEqual(set(sizes), {13, 14})

    def test_c_source_or_week_exchange_is_detected(self):
        cohort, space, enc = build()
        lists, _ = tasks.c_lists(cohort, cohort.train, total=SMALL_C)
        accept.schedule(cohort, space, enc, "C", 0, passes=1, lists=lists)
        linked, single = lists[K.SEEDS[0]]
        for k, (s, i) in single.items():                                    # same number of targets, another week
            d = cohort.pool[k].segments[s][0]
            j = next((j for j in range(len(d)) if d[j] // 7 != d[i] // 7), None)
            if j is not None:
                break
        bad = {**lists, K.SEEDS[0]: (linked, {**single, k: (s, j)})}
        with self.assertRaises(ValueError):
            accept.schedule(cohort, space, enc, "C", 0, passes=1, lists=bad)
        others = [p for p in sorted(cohort.train) if p not in single and cohort.pool[p].source != cohort.pool[k].source]
        swapped = {x: v for x, v in single.items() if x != k}
        o = others[0]
        swapped[o] = (cohort.pool[o].longest(), 0)
        with self.assertRaises(ValueError):
            accept.schedule(cohort, space, enc, "C", 0, passes=1, lists={**lists, K.SEEDS[0]: (linked, swapped)})

    def test_tampering_with_the_last_panel_items_is_detected(self):
        cohort, space, enc = build()
        truth = accept.Truth(cohort, space)
        for c in K.COMPARISONS:
            for arm in (0, 1):
                panel = tasks.Panel(c, cohort, enc, cohort.val)
                accept.check_panel_tensors(truth, panel, cohort.val)
                e, ex = panel.items[arm][-1]
                z = e.Z.copy()
                z[ex["inp"][0]] += .5
                panel.items[arm][-1] = C.Encoded(e.pid, e.weeks, z), ex
                with self.subTest(comparison=c, arm=arm), self.assertRaises(ValueError):
                    accept.check_panel_tensors(truth, panel, cohort.val)

    def test_panels_use_two_different_masks(self):
        cohort, space, enc = build(taxa=3)
        for c in K.COMPARISONS:
            p = tasks.Panel(c, cohort, enc, cohort.val)
            half = len(p.audit) // 2
            self.assertTrue(all(p.audit[i][4] != p.audit[i + half][4] for i in range(half)))

    def test_wrong_encoding_is_detected(self):
        """The acceptance does not trust the plan's encodings: a shifted time axis or another scaling must fail."""
        cohort, space, enc = build()
        shifted = {s: C.Encoded(s, e.weeks + 1, e.Z) for s, e in enc.items()}
        scaled = {s: C.Encoded(s, e.weeks, e.Z * 1.01) for s, e in enc.items()}
        for bad in (shifted, scaled):
            with self.assertRaises(ValueError):
                accept.schedule(cohort, space, bad, "A", 0, passes=1)
            with self.assertRaises(ValueError):
                accept.panel_check(cohort, space, bad, "A")

    def test_identity_near_duplicates_and_accessions(self):
        cohort, _, _ = build()
        a, b = sorted(cohort.train)[0], sorted(cohort.val)[0]
        with self.assertRaises(ValueError):
            accept.identity(cohort, {a: {"SRR1"}, b: {"SRR1"}})
        out = accept.identity(cohort, {a: {"SRR1"}, b: {"SRR2"}})
        self.assertEqual(out["training people without run accession"], len(cohort.train) - 1)

        def put(profile_a, profile_b):
            c = synthetic.make()
            for k, v in ((a, profile_a), (b, profile_b)):
                s = c.pool[k].longest()
                d, x = c.pool[k].segments[s]
                x = x.copy()
                x[0] = v / v.sum()
                c.pool[k].segments[s] = (d, x)
            return c

        base = np.linspace(1, 3, 12)
        near = base.copy()
        near[0] *= 1.001
        with self.assertRaises(ValueError):                                 # no dominating taxon, nearly equal
            accept.identity(put(base, near))
        c = put(base, near)
        self.assertEqual(accept.identity(c, fine=lambda k, d: {k: 1.0})["training/validation near-identical pairs told apart at the finer level"], 1)
        with self.assertRaises(ValueError):                                 # the finer level agrees as well
            accept.identity(c, fine=lambda k, d: {"same": 1.0})
        dom = np.full(12, 1e-4)
        dom[0] = 1.0
        dom2 = dom.copy()
        dom2[1] *= 1.5
        out = accept.identity(put(dom, dom2))                               # two people dominated by the same taxon
        self.assertEqual(out["training/validation near-identical pairs dominated by one taxon (listed only)"], 1)
        one, mixed = np.zeros(12), base / base.sum()
        one[0] = 1.0
        exact = "training/validation of which exactly equal profiles (listed only)"
        self.assertEqual(out[exact], 0)
        for v in (dom, one):                                                # dominated and exactly equal: listed, counted apart
            got = accept.identity(put(v, v))
            self.assertEqual((got["training/validation near-identical pairs dominated by one taxon (listed only)"], got[exact]), (1, 1))
        with self.assertRaises(ValueError):                                 # exactly equal, not dominated, nothing finer
            accept.identity(put(mixed, mixed))
        c, told = put(mixed, mixed), "training/validation near-identical pairs told apart at the finer level"
        self.assertEqual(accept.identity(c, fine=lambda k, d: {k: 1.0})[told], 1)
        with self.assertRaises(ValueError):
            accept.identity(c, fine=lambda k, d: {"same": 1.0})
        half = np.full(12, .2 / 11)                                         # 80% of one taxon is not domination
        half[0] = .8
        self.assertEqual(accept.identity(put(half, half), fine=lambda k, d: {k: 1.0})[told], 1)
        edge = np.full(12, .05 / 11)                                        # 96% on both sides: never compared any further
        edge[0] = .96
        self.assertEqual(accept.identity(put(edge, edge), fine=lambda *_: self.fail("compared"))[exact], 1)
        with self.assertRaises(ValueError):                                 # accessions decide independently of domination
            accept.identity(put(dom, dom), {a: {"SRR1"}, b: {"SRR1"}})

    def test_future_visits_never_enter_p2(self):
        cohort, _, enc = build()
        plan = tasks.Plan("B", cohort, enc, cohort.train, 5)
        (p2, _), _, audits = plan.step(1)
        for i, (_, s, j, cut, _) in enumerate(audits[0]):
            n = int(p2["visit_mask"][i].sum())
            np.testing.assert_allclose(p2["times"][i, :n].numpy(), enc[s].weeks[:cut + 1], atol=1e-5)
            self.assertLess(cut, j)

    def test_identity_detects_shared_samples(self):
        cohort, _, _ = build()
        k, v = sorted(cohort.pool)[0], sorted(cohort.down)[0]
        s = next(iter(cohort.pool[k].segments))
        d, x = cohort.pool[k].segments[s]
        x = x.copy()
        x[0] = cohort.down[v].segments[v][1][0]
        cohort.pool[k].segments[s] = (d, x)
        with self.assertRaises(ValueError):
            accept.identity(cohort)


class Stopping(unittest.TestCase):
    """Expected steps are computed by hand, not by calling the implementation."""

    @staticmethod
    def drive(s, curve, covered=1, base=(1., 1.)):
        stop = PairedStop(s, base)
        stop.cover(0, covered), stop.cover(1, covered)
        interval = 64 if s < 64 else s
        points = sorted(set(range(interval, 300 * s + 1, interval)) | {150 * s, 300 * s})
        for p in points:
            if stop.feed(p, curve(p))[0] != "running":
                return stop, p
        raise AssertionError("did not finish")

    def test_flat_curve_hand_steps(self):
        # S=45: interval 64, first eligible point 640, patience 640 -> stop at 1280, best 640
        stop, p = self.drive(45, lambda t: (.9, .9))
        self.assertEqual((p, stop.best_step, stop.status), (1280, 640, "stopped"))
        # S=100: points at multiples of 100, first eligible 700, patience 1000 -> 1700
        stop, p = self.drive(100, lambda t: (.9, .9))
        self.assertEqual((p, stop.best_step), (1700, 700))
        # S=313: first eligible 939 (3 S), patience 3130 -> 4069 = 13 S
        stop, p = self.drive(313, lambda t: (.9, .9))
        self.assertEqual((p, stop.best_step), (4069, 939))

    def test_late_coverage_delays_eligibility(self):
        stop, p = self.drive(100, lambda t: (.9, .9), covered=1001)
        self.assertEqual((stop.best_step, p), (1100, 2100))

    def test_extension_and_truncation(self):
        stop, p = self.drive(10, lambda t: (1 - t / 4000, 1 - t / 4000))     # S=10: caps 1500 and 3000
        self.assertEqual((p, stop.status, stop.extended, stop.best_step), (3000, "budget-truncated", True, 3000))
        stop, p = self.drive(10, lambda t: (max(.5, 1 - t / 3000),) * 2)     # flat from 1500 on
        self.assertTrue(stop.extended and stop.status == "stopped")
        self.assertEqual(stop.best_step, 1500)
        self.assertEqual(p, 2176)                                           # first multiple of 64 with p - 1500 >= 640

    def test_boundary_points(self):
        stop = PairedStop(10, (1, 1))
        self.assertTrue(stop.is_point(1500) and stop.is_point(3000) and stop.is_point(64) and not stop.is_point(10))
        self.assertFalse(stop.is_point(0))
        stop = PairedStop(64, (1, 1))
        self.assertTrue(stop.is_point(64) and stop.is_point(9600))           # periodic point coincides with the cap

    def test_stop_exactly_on_the_first_cap(self):
        # S=64: points every 64; anchor at 8960 = 9600 - 640; the stop falls on 150 S and must not extend
        stop, p = self.drive(64, lambda t: (1 - .002 * t / 64,) * 2 if t <= 8960 else (.99,) * 2)
        self.assertEqual((p, stop.status, stop.extended), (9600, "stopped", False))

    def test_stop_exactly_on_the_second_cap(self):
        stop, p = self.drive(64, lambda t: (1 - .002 * t / 64,) * 2 if t <= 18560 else (.99,) * 2)
        self.assertEqual((p, stop.status, stop.extended), (19200, "stopped", True))

    def test_best_point_follows_tiny_improvements_but_patience_does_not(self):
        stop, p = self.drive(45, lambda t: (.9 - 1e-8 * t,) * 2)
        self.assertEqual((p, stop.best_step), (1280, 1280))

    def test_exact_reset_threshold(self):
        # 2**-10 steps are exact in binary: a decrease below RESET does not reset, one at or above it does
        stop, p = self.drive(64, lambda t: (.75 if t < 1000 else .75 - 2 ** -11,) * 2)
        self.assertEqual(p, 1280)
        stop, p = self.drive(64, lambda t: (.75 if t < 1000 else .75 - 2 ** -9,) * 2)
        self.assertEqual(p, 1664)                                           # reset at 1024

    def test_ties_keep_the_earlier_step(self):
        stop, _ = self.drive(45, lambda t: (.5, .5) if t in (704, 832) else (.6, .6))
        self.assertEqual(stop.best_step, 704)

    def test_normalisation_is_per_arm(self):
        stop, _ = self.drive(45, lambda t: (2. * .8, 10. * .6), base=(2., 10.))
        self.assertAlmostEqual(stop.best, .7)

    def test_arm_flags_and_gaps(self):
        stop, p = self.drive(45, lambda t: (.8 - .02 * t / 640, .8 + .02 * t / 640))
        self.assertEqual((stop.arm_flags(), p), ([True, False], 1280))
        self.assertGreater(stop.gaps()[0], 0)
        fresh = PairedStop(45, (1, 1))
        fresh.cover(0, 1), fresh.cover(1, 1)
        fresh.feed(64, (.9, .9))
        self.assertEqual(fresh.arm_flags(), [None, None])

    def test_invalid_input(self):
        for base in ((0, 1), (1, float("nan")), (1,), (1, 1, 1), (-1, 1), (float("inf"), 1)):
            with self.assertRaises(ValueError):
                PairedStop(10, base)
        s = PairedStop(64, (1, 1))
        for losses in ((float("nan"), 1), (1, float("inf")), (1,), (-.1, 1), (1, 1, 1)):
            with self.assertRaises(ValueError):
                s.feed(64, losses)
        s.feed(64, (1, 1))
        for step in (64, 100, 0):                                           # repeated, off-schedule, zero
            with self.assertRaises(ValueError):
                s.feed(step, (1, 1))
        with self.assertRaises(ValueError):
            PairedStop(4, (1, 1)).check_feasible()                          # 150 S = 600 < 640

    def test_no_eligible_point_is_an_error(self):
        s = PairedStop(64, (1, 1))
        s.cover(0, 1)                                                       # arm 2 never covered
        with self.assertRaises(ValueError):
            for p in range(64, 300 * 64 + 1, 64):
                s.feed(p, (1, 1))

    def test_state_round_trip_mid_run(self):
        curve = lambda t: (.9 * np.exp(-t / 900) + .1 + .001 * np.sin(t), .5 + .4 * np.exp(-t / 700))  # noqa: E731
        ref, end = self.drive(20, curve)
        for cut in (1, 5, 11):
            s = PairedStop(20, (1., 1.))
            s.cover(0, 1), s.cover(1, 1)
            pts = sorted(set(range(64, 6001, 64)) | {3000, 6000})
            for i, p in enumerate(pts):
                if s.feed(p, curve(p))[0] != "running":
                    break
                if i == cut:
                    s = PairedStop.restore(json.loads(json.dumps(s.state())))
            self.assertEqual((p, s.state()), (end, ref.state()))


RESUME = """
import sys, torch
torch.set_num_threads(2)
from pathlib import Path
from benchmarks.unified_abc_v1_frozen import synthetic, pretrain as PT, cohorts as C, stopping
stopping.MIN_STEPS = 64
cohort = synthetic.make(n_pool=120, n_down=100)
space, enc = synthetic.encoded(cohort)
run = PT.Run(cohort, space, enc, sys.argv[2], sys.argv[3], 0, c_total=16)
stop_at = int(sys.argv[4])
d = Path(sys.argv[1]); ck = d / "checkpoint.pt"
if ck.exists():
    run.restore(torch.load(ck, weights_only=False))
while run.running and run.step < stop_at:
    run.advance()
PT.write_atomic(ck, run.state())
print(run.step, flush=True)
"""


SLICES = """
import sys, torch
torch.set_num_threads(2)
from pathlib import Path
from benchmarks.unified_abc_v1_frozen import synthetic, pretrain as PT, stopping
stopping.MIN_STEPS, stopping.FIRST, stopping.LAST = 32, 6, 12
cohort = synthetic.make(n_pool=120, n_down=100)
space, enc = synthetic.encoded(cohort)
make = lambda: PT.Run(cohort, space, enc, "B", "TPG", 0)
dest = Path(sys.argv[1])
if sys.argv[2] == "slices":
    sys.exit(PT.execute(make, dest, {"x": 1}, 1e9))
run = make()
while run.running:
    run.advance()
dest.mkdir(exist_ok=True)
PT.write_atomic(dest / "checkpoint.pt", run.state())
PT.publish(run, dest, {"x": 1})
"""


class Training(unittest.TestCase):
    def test_formal_entry_crosses_the_first_budget_in_a_new_process(self):
        """Exit 75 at 150 S, a new process continues from disk; everything equals an uninterrupted run."""
        with tempfile.TemporaryDirectory() as d:
            d, codes = Path(d), []
            (d / "a").mkdir()
            call = lambda x, mode: subprocess.run([sys.executable, "-B", "-W", "ignore", "-c", SLICES, str(d / x), mode],  # noqa: E731
                                                  capture_output=True, text=True, cwd=P.ROOT)
            while not codes or codes[-1] == 75:
                out = call("a", "slices")
                codes.append(out.returncode)
                self.assertIn(out.returncode, (0, 75), out.stderr[-1500:])
                self.assertLess(len(codes), 6)
                if len(codes) == 1:
                    half = torch.load(d / "a" / "checkpoint_0.pt", weights_only=False)
            self.assertEqual(codes, [75, 0])
            self.assertTrue(half["stop"]["extended"])
            self.assertEqual(half["step"], 6 * half["stop"]["S"])
            self.assertEqual(call("b", "whole").returncode, 0)
            x, y = (json.loads((d / n / "audit.json").read_text()) for n in "ab")
            self.assertEqual(x, y)
            self.assertEqual(x["total_updates"] > half["step"], True)
            self.assertEqual(len((d / "a" / "slices.txt").read_text().splitlines()), 2)
            for f in sorted((d / "b").glob("encoder_*.pt")):
                self.equal(torch.load(f, weights_only=True), torch.load(d / "a" / f.name, weights_only=True))

    def small(self):
        cohort, space, enc = build(n_pool=40)
        return lambda: PT.Run(cohort, space, enc, "A", "TPG", 0)

    def test_interrupted_publication_is_repeated(self):
        make = self.small()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(stopping, "MIN_STEPS", 16), mock.patch.object(stopping, "FIRST", 2), \
                mock.patch.object(stopping, "LAST", 3), mock.patch.object(PairedStop, "interval", 8), \
                mock.patch.object(PairedStop, "patience", 8):
            d, real = Path(d) / "t", P.write_json_atomic

            def die(path, obj):
                if Path(path).name == "audit.json":
                    raise KeyboardInterrupt
                real(path, obj)

            with mock.patch.object(P, "write_json_atomic", die), self.assertRaises(KeyboardInterrupt):
                while PT.execute(make, d, {"x": 1}, 1e9) == 75:
                    pass
            self.assertTrue(list(d.glob("encoder_common_*.pt")))
            self.assertFalse((d / "audit.json").exists())
            with self.assertRaises(ValueError):
                PT.execute(make, d, {"x": 2}, 1e9)                          # other inputs may not finish the task
            self.assertEqual(PT.execute(make, d, {"x": 1}, 1e9), 0)
            PT.load_encoder(d, "common", 0)
            with self.assertRaises(FileExistsError):
                PT.execute(make, d, {"x": 1}, 1e9)

    def test_single_retry_after_a_nonfinite_value(self):
        make, made = self.small(), []

        def broken():
            run = make()
            made.append(run)
            real = run.advance

            def advance():
                if run.step == 2:
                    raise FloatingPointError("synthetic")
                return real()
            run.advance = advance
            return run

        with tempfile.TemporaryDirectory() as d:
            d = Path(d) / "t"
            self.assertEqual([PT.execute(broken, d, {"x": 1}, 1e9) for _ in range(3)], [76, 1, 1])
            self.assertEqual(len(list(d.glob("failure_*.json"))), 2)
            self.assertEqual(len(made), 2)                                  # no third attempt
            self.assertFalse((d / "audit.json").exists())

    def test_nonfinite_untrained_loss_counts_as_a_failed_attempt(self):
        cohort, space, enc = build(n_pool=40)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(PT, "panel_loss", lambda *a: float("nan")):
            d = Path(d) / "t"
            make = lambda: PT.Run(cohort, space, enc, "A", "TPG", 0)  # noqa: E731
            self.assertEqual([PT.execute(make, d, {"x": 1}, 1e9) for _ in range(3)], [76, 1, 1])
            self.assertEqual(sorted(f.name for f in d.glob("failure_*.json")), ["failure_1.json", "failure_2.json"])

    def test_a_failed_attempt_never_continues_from_its_checkpoint(self):
        """Whatever happens after the failure record, the retry starts from step 0 with the original seeds."""
        make, starts = self.small(), []

        def spy(limit):
            def build_run():
                run = make()
                real = run.advance

                def advance():
                    starts.append(run.step) if not starts or starts[-1] is None else None
                    if run.step == limit:
                        raise FloatingPointError("synthetic")
                    return real()
                run.advance = advance
                return run
            return build_run

        with tempfile.TemporaryDirectory() as d, mock.patch.object(PairedStop, "interval", 2):
            d = Path(d) / "t"
            self.assertEqual(PT.execute(spy(5), d, {"x": 1}, 1e9), 76)
            self.assertTrue((d / "checkpoint_0.pt").exists())               # still there: an interruption right here is harmless
            self.assertTrue((d / "failure_1.json").exists())
            starts.clear()
            starts.append(None)
            self.assertEqual(PT.execute(make, d, {"x": 1}, 0.0), 75)        # second attempt, first time slice
            self.assertIn("attempt 1 starts at step 0", (d / "slices.txt").read_text())
            first = torch.load(d / "checkpoint_1.pt", weights_only=False)
            self.assertEqual(first["step"], 2)

    def test_two_processes_cannot_share_a_task(self):
        make = self.small()
        with tempfile.TemporaryDirectory() as d:
            d = Path(d) / "t"
            d.mkdir()
            with P.exclusive(d), self.assertRaises(RuntimeError):
                PT.execute(make, d, {"x": 1}, 1e9)

    def test_time_slices_end_with_the_resume_code(self):
        make = self.small()
        with tempfile.TemporaryDirectory() as d, mock.patch.object(PairedStop, "interval", 4):
            self.assertEqual(PT.execute(make, Path(d) / "t", {"x": 1}, 0.0), 75)
            self.assertTrue((Path(d) / "t" / "checkpoint_0.pt").exists())
    def run_process(self, folder, comparison, model, stop_at):
        out = subprocess.run([sys.executable, "-B", "-c", RESUME, str(folder), comparison, model, str(stop_at)],
                             capture_output=True, text=True, cwd=P.ROOT)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        return torch.load(Path(folder) / "checkpoint.pt", weights_only=False)

    def equal(self, a, b, where=""):
        if torch.is_tensor(a):
            self.assertTrue(torch.equal(a, b), where)
        elif isinstance(a, dict):
            self.assertEqual(list(a), list(b), where)
            for k in a:
                self.equal(a[k], b[k], f"{where}/{k}")
        elif isinstance(a, (list, tuple)):
            self.assertEqual(len(a), len(b), where)
            for i, (x, y) in enumerate(zip(a, b)):
                self.equal(x, y, f"{where}[{i}]")
        else:
            self.assertEqual(a, b, where)

    def test_resume_from_disk_in_a_new_process_is_bitwise_identical(self):
        for comparison, model in (("A", "M2"), ("B", "TPG"), ("C", "M2")):
            with self.subTest(comparison=comparison, model=model), tempfile.TemporaryDirectory() as a, \
                    tempfile.TemporaryDirectory() as b:
                whole = self.run_process(a, comparison, model, 80)
                self.run_process(b, comparison, model, 33)                   # stops between validation points
                parts = self.run_process(b, comparison, model, 80)
                self.assertEqual(whole["step"], 80)
                self.equal({k: v for k, v in whole.items()}, {k: v for k, v in parts.items()})

    def test_arms_start_equal_and_heads_are_copied(self):
        cohort, space, enc = build()
        for m in M.MODELS:
            r = PT.Run(cohort, space, enc, "B", m, 1)
            self.assertEqual(r.initial[0], r.initial[1])
            for n in r.nets:
                self.equal(dict(n.pretext["p1"].state_dict()), dict(n.pretext["p2"].state_dict()))
            other = PT.Run(cohort, space, enc, "B", m, 2)
            self.assertNotEqual(r.initial[0], other.initial[0])
        self.assertEqual(len({json.dumps(M.pretrain_seeds(m, s)) for m in M.MODELS for s in range(3)}), 6)

    def test_micro_batches_do_not_change_the_gradient(self):
        cohort, space, enc = build(n_pool=40)
        for m in M.MODELS:
            run = PT.Run(cohort, space, enc, "A", m, 0)
            batch = run.plan.step(1)[0][0]
            grads = []
            for micro in (1, 4, 16):
                net = M.make(m, space.width, run.seeds, run.width).eval()
                for part, _ in tasks.uniform_parts(batch, micro):
                    (tasks.objective(net, part, False).sum() / len(batch["pids"])).backward()
                grads.append(torch.cat([p.grad.flatten() for p in net.parameters() if p.grad is not None]))
            for g in grads[1:]:
                np.testing.assert_allclose(g.numpy(), grads[0].numpy(), atol=2e-5)

    def test_training_step_uses_the_batch_mean(self):
        """One SGD-like check of train_step itself: the update must not depend on the micro-batch size."""
        cohort, space, enc = build(n_pool=40)
        out = []
        for micro in (1, 16):
            run = PT.Run(cohort, space, enc, "A", "M2", 0)
            net = run.nets[0]
            before = torch.cat([p.detach().flatten().clone() for p in net.parameters()])
            opt = torch.optim.SGD(net.parameters(), lr=1.0)
            PT.train_step(net, opt, run.plan.step(1)[0][0], False, 1, micro)
            out.append(torch.cat([p.detach().flatten() for p in net.parameters()]) - before)
        np.testing.assert_allclose(out[0].numpy(), out[1].numpy(), atol=2e-5)

    def test_parts_never_pad(self):
        cohort, space, enc = build(n_pool=60)
        batch = tasks.Plan("A", cohort, enc, cohort.train, 5).step(1)[0][0]
        seen = []
        for part, idx in tasks.uniform_parts(batch, 4):
            self.assertTrue(bool(part["visit_mask"].all()))
            seen += idx
        self.assertEqual(sorted(seen), list(range(len(batch["pids"]))))
        panel = tasks.Panel("A", cohort, enc, cohort.val)
        for _, b in panel.batches(0, 8):
            self.assertTrue(bool(b["visit_mask"].all()))

    def test_identical_arms_give_identical_results(self):
        """A null comparison (both arms see the same batches) must give exactly zero difference."""
        cohort, space, enc = build(n_pool=40)
        run = PT.Run(cohort, space, enc, "A", "M2", 0)
        original = run.plan.step

        def same(step):
            (a, _), ids, audits = original(step)
            return (a, a), ids, audits

        run.plan.step = same
        run.panel.items = (run.panel.items[0], run.panel.items[0])
        run.stop.base = [1.0, 1.0]
        for _ in range(64):
            run.advance()
        self.equal(dict(run.nets[0].state_dict()), dict(run.nets[1].state_dict()))
        self.assertEqual(run.stop.history[0][1], run.stop.history[0][2])

    def test_resume_rejects_foreign_checkpoints_and_changed_code(self):
        cohort, space, enc = build(n_pool=40)
        a, b = PT.Run(cohort, space, enc, "A", "M2", 0), PT.Run(cohort, space, enc, "A", "M2", 1)
        with self.assertRaises(ValueError):
            b.restore(a.state())
        good = a.state()
        PT.Run(cohort, space, enc, "A", "M2", 0).restore(copy.deepcopy(good))
        for key in good["identity"]:                                        # everything else identical
            bad = copy.deepcopy(good)
            bad["identity"][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                PT.Run(cohort, space, enc, "A", "M2", 0).restore(bad)
        self.assertEqual(set(good["identity"]) >= {"comparison", "model", "repeat", "variant", "sampling_seed", "width", "S",
                                                   "targets", "panel", "space", "initial", "first_pass"}, True)
        with tempfile.TemporaryDirectory() as d:
            P.claim(Path(d) / "e.json", {"code": 1})
            P.claim(Path(d) / "e.json", {"code": 1})
            with self.assertRaises(ValueError):
                P.claim(Path(d) / "e.json", {"code": 2})

    def test_nonfinite_loss_stops_the_run(self):
        cohort, space, enc = build(n_pool=40)
        run = PT.Run(cohort, space, enc, "A", "M2", 0)
        with torch.no_grad():
            next(iter(run.nets[1].encoder.parameters())).fill_(float("nan"))
        with self.assertRaises(FloatingPointError):
            run.advance()


class EndToEnd(unittest.TestCase):
    """A complete miniature pipeline: pretraining -> downstream -> archive -> statistics."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.cohort, cls.space, cls.enc = build(n_pool=40, n_down=110, taxa=8)
        patches = [mock.patch.object(stopping, "MIN_STEPS", 32), mock.patch.object(PairedStop, "interval", 16),
                   mock.patch.object(PairedStop, "patience", 16)]
        for p in patches:
            p.start()
        try:
            make = lambda: PT.Run(cls.cohort, cls.space, cls.enc, "B", "TPG", 0)  # noqa: E731
            cls.folder = PT.folder_for(cls.root, "HMP2", "main", "TPG", "B", 0)
            cls.done = 75
            while cls.done == 75:
                cls.done = PT.execute(make, cls.folder, {"code": "x"}, 1e9)
            cls.make = staticmethod(make)
        finally:
            for p in patches:
                p.stop()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def go(self, source, evaluate=True, r=0, f=0, root=None):
        return DS.execute(root or self.root, self.cohort, self.space, "TPG", r, f, 0, source, {"code": "x"}, levels=(8, 16),
                          patience=(1, 4), limit=(2, 8), evaluate=evaluate)

    def test_pipeline(self):
        self.assertEqual(self.done, 0)
        audit = json.loads((self.folder / "audit.json").read_text())
        for key in ("common", "own0", "own1", "short"):
            self.assertIn(key, audit["encoders"])
        self.assertEqual(audit["target_visit_coverage"][0] <= audit["target_visit_coverage"][1], True)
        with self.assertRaises(FileExistsError):
            PT.execute(self.make, self.folder, {"code": "x"}, 1)
        with mock.patch.object(DS.Fold, "test", side_effect=AssertionError("test patients were touched")):
            dry = self.go(("main", "B"), evaluate=False)
        self.assertFalse(dry["evaluated"] or (DS.folder_for(self.root, "HMP2", "TPG", 0, 0, "dry_main_B_0") / "predictions.npz").exists())
        s = self.go(None)
        b = self.go(("main", "B"))
        self.assertEqual(sorted(b["fits"]), sorted(["B.P2|8", "B.P2|16", "B.P1|8", "B.P1|16", "B.P2.own|8", "B.P1.own|8"]))
        self.assertEqual({x["head_init_sha256"] for x in s["fits"].values()}, {x["head_init_sha256"] for x in b["fits"].values()})
        self.assertEqual(s["fingerprint"], b["fingerprint"])
        self.assertEqual({x["roster_sha256"] for x in s["fits"].values()}, {x["roster_sha256"] for x in b["fits"].values()})
        enc = PT.load_encoder(self.folder, "common", 1)[0]
        self.assertEqual(b["fits"]["B.P1|8"]["encoder_init_sha256"], PT.state_digest(enc))
        folder = DS.folder_for(self.root, "HMP2", "TPG", 0, 0, "main_B_0")
        self.assertEqual(len(list(folder.glob("weights_*.pt"))), 6)
        # independent recomputation of one patient's MSE from raw compositions
        a = np.load(folder / "predictions.npz")
        mse = DS.recompute(folder / "predictions.npz")
        i, key = 3, str(a["people"][3])
        d, x = self.cohort.down[key].segments[key]
        truth = self.space.clr(self.space.compose(x[d > 56]))
        pred = a["pred|B.P1|16"][a["row_person"] == i]
        self.assertAlmostEqual(mse["B.P1"]["16"][key], float(((pred - truth) ** 2).mean()), places=4)
        # a tampered archive must be rejected by the loader
        ctx = self.context()
        with self.assertRaises(ValueError):                                 # five levels expected, two present
            stats.load(ctx, "HMP2", "TPG", 0, 0, "main_B_0")
        patch = mock.patch.object(stats, "LEVELS", {"HMP2": (8, 16)})
        patch.start()
        self.addCleanup(patch.stop)
        audit, loaded, truth = stats.load(ctx, "HMP2", "TPG", 0, 0, "main_B_0")
        path, keep = folder / "audit.json", (folder / "audit.json").read_text()
        for change in ({"fits": {k: v for k, v in audit["fits"].items() if k != "B.P1|8"}},
                       {"fits": {**audit["fits"], "A.linked|8": audit["fits"]["B.P1|8"]}}, {"targets": "z"},
                       {"evaluated": False}, {"kind": "main_A_0"}, {"entry": {"code": "other", "manifest": "wrong", "release": "wrong"}},
                       {"fingerprint": "z"}, {"transform": "z"}, {"repeat": 1}, {"encoders": {}},
                       {"encoders": {**audit["encoders"], "B.P1": ["common", 1, 999, audit["encoders"]["B.P1"][3]]}},
                       {"encoders": {**audit["encoders"], "B.P1": audit["encoders"]["B.P2"]}},
                       {"fits": {**audit["fits"], "B.P1|8": {**audit["fits"]["B.P1|8"], "encoder_init_sha256": "z"}}},
                       {"fits": {**audit["fits"], "B.P1|8": {**audit["fits"]["B.P1|8"], "updates": 999}}}):
            path.write_text(json.dumps({**audit, **change}))
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                stats.load(ctx, "HMP2", "TPG", 0, 0, "main_B_0")
        path.write_text(keep)
        bad = self.context()
        bad.manifest["HMP2"]["report"]["rosters"]["test"]["00"] = K.digest(["somebody else"])
        with self.assertRaisesRegex(ValueError, "frozen ones"):
            stats.load(bad, "HMP2", "TPG", 0, 0, "main_B_0")
        for part, value in (("8", "z"), ("validation", "z")):
            bad = self.context()
            bad.manifest["HMP2"]["report"]["rosters"]["fits"]["00"][part] = value
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, "frozen rosters"):
                stats.load(bad, "HMP2", "TPG", 0, 0, "main_B_0")
        for name, edit in (("fit_B.P1_8.json", lambda f: f.unlink()), ("weights_B.P1_8.pt", lambda f: f.unlink()),
                           ("weights_B.P1_8.pt", lambda f: f.write_bytes((f.parent / "weights_B.P2_8.pt").read_bytes()))):
            old = (folder / name).read_bytes()
            edit(folder / name)
            with self.subTest(file=name), self.assertRaises((ValueError, FileNotFoundError)):
                stats.load(ctx, "HMP2", "TPG", 0, 0, "main_B_0")
            (folder / name).write_bytes(old)
        for where in (0, 1):                                                # Scratch encoder, head of any arm
            bad = self.context()
            bad.initial = lambda *a: tuple("z" if i == where else v for i, v in enumerate(ctx.initial(*a)))  # noqa: B023
            with self.subTest(initial=where), self.assertRaises(ValueError):
                stats.load(bad, "HMP2", "TPG", 0, 0, "scratch_0")
        for change in ({"comparison": "A"}, {"repeat": 2}, {"entry": {"code": "y"}}, {"status": "running"}, {"transform": "z"}):
            bad, pa = self.context(), self.folder / "audit.json"
            old = pa.read_text()
            pa.write_text(json.dumps({**json.loads(old), **change}))
            try:
                with self.subTest(change=change), self.assertRaises(ValueError):
                    stats.load(bad, "HMP2", "TPG", 0, 0, "main_B_0")
            finally:
                pa.write_text(old)
        self.assertEqual(truth.shape, a["truth_clr"].shape)
        res = stats.Results()
        res.add(*stats.load(ctx, "HMP2", "TPG", 0, 0, "scratch_0"), 0)
        res.add(audit, loaded, truth, 0)
        for change, t in (({"targets": "z"}, truth), ({}, truth + .5), ({"entry": {"code": "y"}}, truth)):
            res = stats.Results()
            res.add(*stats.load(ctx, "HMP2", "TPG", 0, 0, "scratch_0"), 0)
            with self.assertRaises(ValueError):
                res.add({**audit, **change}, loaded, t, 0)
        self.assertEqual(sorted(loaded), sorted({"B.P2", "B.P1", "B.P2.own", "B.P1.own"}))
        with open(folder / "predictions.npz", "ab") as fh:
            fh.write(b"0")
        with self.assertRaises(ValueError):
            stats.load(ctx, "HMP2", "TPG", 0, 0, "main_B_0")

    def context(self):
        ctx = object.__new__(stats.Context)
        if not hasattr(type(self), "frozen"):
            type(self).frozen = accept.rosters(self.cohort, self.space)
        rosters = copy.deepcopy(self.frozen)
        ctx.root, ctx.pre = self.root, {}
        ctx.entry = {("HMP2", m): {"code": "x"} for m in M.MODELS}
        ctx.manifest = {"HMP2": {"report": json.loads(json.dumps({"transform": self.space.digest(), "rosters": rosters}))}}
        ctx.cohort, ctx.space, ctx.sheets = {"HMP2": self.cohort}, {"HMP2": self.space}, {}
        return ctx

    def test_published_encoder_files_are_verified(self):
        """The audit alone is not enough: every stored encoder must exist, be the published one and nothing else may be there."""
        import shutil
        key = "HMP2", "main", "TPG", "B", 0
        self.context().pretraining(*key)

        def weights(f):
            s = torch.load(f, weights_only=True)
            k = next(iter(s["state"]))
            s["state"][k] = s["state"][k] + 1e-6
            torch.save(s, f)

        def step(f):
            s = torch.load(f, weights_only=True)
            torch.save({**s, "step": s["step"] + 1}, f)

        def other_arm(f):
            g = f.with_name(f.name.replace("_0.pt", "_x.pt").replace("_1.pt", "_0.pt").replace("_x.pt", "_1.pt"))
            shutil.copy(g, f)

        names = [f"encoder_{n}_{a}.pt" for n in ("common", "own", "short") for a in (0, 1)]
        faults = [(n, e) for n in names for e in (Path.unlink, weights, step)] + [(n, other_arm) for n in names[:4]]
        for name, edit in faults + [("encoder_extra_0.pt", lambda f: f.write_bytes(b"0"))]:
            with tempfile.TemporaryDirectory() as d, self.subTest(name=name, edit=getattr(edit, "__name__", "")):
                shutil.copytree(self.root / "pretrain", Path(d) / "pretrain")
                ctx = self.context()
                ctx.root = Path(d)
                edit(PT.folder_for(Path(d), *key) / name)
                with self.assertRaises((ValueError, FileNotFoundError)):
                    ctx.pretraining(*key)
        with tempfile.TemporaryDirectory() as d:                            # audit and files consistently without the own-step arms
            shutil.copytree(self.root / "pretrain", Path(d) / "pretrain")
            ctx, folder = self.context(), PT.folder_for(Path(d), *key)
            ctx.root, a = Path(d), json.loads((folder / "audit.json").read_text())
            a["encoders"].pop("own1")
            (folder / "encoder_own_1.pt").unlink()
            (folder / "audit.json").write_text(json.dumps(a))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                ctx.pretraining(*key)

    def test_a_visit_missing_everywhere_is_detected(self):
        """One target (or history) visit of one patient is dropped from all artefacts of a fold; the patient stays."""
        for field in ("target", "history"):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(stats, "LEVELS", {"HMP2": (8, 16)}):
                d, short = Path(d), copy.deepcopy(self.cohort)
                fold = DS.Fold(self.cohort, self.space, 2, 2)
                pid = fold.test()[1][0]["pid"]
                (days, x), = short.down[pid].segments.values()
                idx = (short.target_index if field == "target" else short.history_index)(days)
                keep = np.arange(len(days)) != (idx[-1] if field == "target" else idx[0])
                short.down[pid].segments = {pid: (days[keep], x[keep])}
                self.assertEqual(short.roster(2, 2), self.cohort.roster(2, 2))      # same patients, same fingerprint
                run = lambda cohort: DS.execute(d, cohort, self.space, "TPG", 2, 2, 0, None, {"code": "x"}, levels=(8, 16),  # noqa: E731
                                                patience=(1, 4), limit=(2, 8))
                run(short)
                ctx = self.context()
                ctx.root = d
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "not the frozen ones"):
                    stats.load(ctx, "HMP2", "TPG", 2, 2, "scratch_0")
                ctx = self.context()                                        # the inputs at report time lost it as well
                ctx.root, ctx.cohort = d, {"HMP2": short}
                with self.subTest(field=field, inputs=True), self.assertRaisesRegex(ValueError, "accepted manifest"):
                    stats.load(ctx, "HMP2", "TPG", 2, 2, "scratch_0")

    def test_wrong_abundances_in_the_archive_are_detected(self):
        """Same patients, visits and days, other compositions: consistent in every artefact, but not those of the inputs."""
        for which in ("target", "history"):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(stats, "LEVELS", {"HMP2": (8, 16)}):
                d, other = Path(d), copy.deepcopy(self.cohort)
                pid = DS.Fold(self.cohort, self.space, 2, 2).test()[1][0]["pid"]
                (days, x), = other.down[pid].segments.values()
                x = x.copy()
                i = (other.target_index if which == "target" else other.history_index)(days)[0]
                x[i] = x[i][::-1]
                other.down[pid].segments = {pid: (days, x)}
                DS.execute(d, other, self.space, "TPG", 2, 2, 0, None, {"code": "x"}, levels=(8, 16), patience=(1, 4), limit=(2, 8))
                ctx = self.context()
                ctx.root = d
                with self.subTest(which=which), self.assertRaisesRegex(ValueError, "not those of the inputs"):
                    stats.load(ctx, "HMP2", "TPG", 2, 2, "scratch_0")

    def test_sheet_equals_the_archive_of_both_cohorts(self):
        for params in (C.HMP2, C.MSK):
            cohort, space, _ = build(params, n_pool=40)
            for r, f in ((0, 0), (2, 4)):
                fold = DS.Fold(cohort, space, r, f)
                enc, rows = fold.test()
                with tempfile.TemporaryDirectory() as d:
                    DS.archive(Path(d) / "a.npz", cohort, space, rows, enc, {})
                    got, truth = DS.target_record(Path(d) / "a.npz")
                    want, true, past = accept.sheet(cohort, space, r, f)
                    self.assertEqual(got, want)
                    np.testing.assert_allclose(truth, true, atol=1e-4)
                    np.testing.assert_allclose(np.load(Path(d) / "a.npz")["history_clr"], past, atol=1e-4)

    def test_context_binds_inputs_code_and_environment(self):
        """The report refuses to run from other inputs, another code version or another environment than the training did."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)

            def manifest(**change):
                for c in stats.COHORTS:
                    (d / f"space_{c}.npz").unlink(missing_ok=True)
                    self.space.save(d / f"space_{c}.npz")
                    m = {"cohort": c, "content": self.cohort.content_digest(), "code": P.code_digest(), "environment": P.environment(),
                         "space": P.sha(d / f"space_{c}.npz"), "report": {"transform": self.space.digest()}}
                    (d / f"manifest_{c}.json").write_text(json.dumps({**m, **(change if c == "MSK" else {})}))

            from . import report
            with mock.patch.object(F, "formal_entry", lambda *a: {"wide": False}),                     mock.patch.object(C, "load", lambda name: copy.deepcopy(self.cohort)):
                manifest()
                stats.Context(d)
                for change in ({"content": "z"}, {"space": "z"}, {"report": {"transform": "z"}}, {"code": {}}, {"environment": {}}, {"cohort": "z"}):
                    manifest(**change)
                    with self.subTest(change=change), self.assertRaises(ValueError):
                        stats.Context(d)
                manifest()
                code, env = P.code_digest(), P.environment()
                for name, value in (("code_digest", {**code, "unified_abc_v1_frozen/stats.py": "x"}), ("code_digest", {**code, "paper1_results_v1/nb.py": "x"}),
                                    ("environment", {**env, "torch": "other"})):
                    with mock.patch.object(P, name, lambda value=value: value), self.subTest(name=name),                             self.assertRaisesRegex(ValueError, "accepted manifest"):
                        report.build(d, d.parent / "never_written")
                self.assertFalse((d.parent / "never_written").exists())

    def test_initial_weights_follow_the_registered_width(self):
        ctx = self.context()
        fold = DS.Fold(self.cohort, self.space, 1, 3)
        blank = fold.network("TPG", 2)
        self.assertEqual(ctx.initial("HMP2", "TPG", 1, 3, 2),
                         (PT.state_digest(blank.encoder.state_dict()), PT.state_digest(blank.heads.state_dict())))
        narrow = ctx.initial("HMP2", "TPG", 1, 3, 2)
        ctx.entry["HMP2", "TPG"] = {"wide": True}
        self.assertNotEqual(ctx.initial("HMP2", "TPG", 1, 3, 2)[0], narrow[0])

    def test_roster_fingerprint_equals_the_fold(self):
        f = DS.Fold(self.cohort, self.space, 1, 3)
        self.assertEqual(accept.rosters(self.cohort, self.space)["fingerprint"]["13"], f.fingerprint)

    def test_missing_or_foreign_folders_are_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = object.__new__(stats.Context)
            ctx.root = Path(d)
            pre, down = ctx.names()
            self.assertEqual((len(pre), len(down)), (48, 900))
            for n in pre:
                (ctx.root / "pretrain" / n).mkdir(parents=True)
            for n in down:
                (ctx.root / "downstream" / n).mkdir(parents=True)
            (ctx.root / "downstream" / "HMP2_M2_r0_f0_dry_main_A_0").mkdir()
            ctx.check_complete()
            for sub, name, make in (("pretrain", "other_main_M2_A_0", True), ("downstream", "HMP2_M2_r0_f0_main_D_0", True),
                                    ("pretrain", sorted(pre)[0], False), ("downstream", sorted(down)[0], False)):
                q = ctx.root / sub / name
                q.mkdir() if make else q.rmdir()
                with self.subTest(name=name), self.assertRaises(ValueError):
                    ctx.check_complete()
                q.rmdir() if make else q.mkdir()

    def test_target_fingerprint_sees_every_field(self):
        fold = DS.Fold(self.cohort, self.space, 2, 2)
        enc, rows = fold.test()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.npz"
            DS.archive(path, self.cohort, self.space, rows, enc, {})
            ref, _ = DS.target_record(path)
            for field in ("row_day", "row_visit", "row_person", "history_day", "people", "features", "observed"):
                a = dict(np.load(path))
                a[field] = a[field][::-1].copy() if field != "observed" else np.zeros_like(a[field])
                if field in ("row_day", "row_visit", "history_day"):
                    a[field] = a[field] + 1
                np.savez(Path(d) / "b.npz", **a)
                with self.subTest(field=field):
                    self.assertNotEqual(DS.target_record(Path(d) / "b.npz")[0], ref)

    def test_foreign_encoders_and_choices_are_rejected(self):
        import shutil
        for change in ({"comparison": "A"}, {"model": "M2"}, {"repeat": 1}, {"variant": "nonewborn"}, {"sampling_seed": 1},
                       {"entry": {"code": "other"}}, {"status": "running"}, {"transform": "z"}, {"arms": ["P1", "P2"]}):
            with tempfile.TemporaryDirectory() as d, self.subTest(change=change):
                d = Path(d)
                shutil.copytree(self.root / "pretrain", d / "pretrain")
                p = PT.folder_for(d, "HMP2", "main", "TPG", "B", 0) / "audit.json"
                p.write_text(json.dumps({**json.loads(p.read_text()), **change}))
                with self.assertRaises(ValueError):
                    self.go(("main", "B"), r=2, f=4, root=d)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = lambda rep, entry: DS.execute(d, self.cohort, self.space, "TPG", 2, 1, rep, None, entry, levels=(8,),  # noqa: E731
                                                patience=(1, 4), limit=(2, 8))
            run(0, {"code": "x"})
            with self.assertRaises(ValueError):
                run(1, {"code": "other inputs"})
            path = DS.folder_for(d, "HMP2", "TPG", 2, 1, "scratch_0") / "audit.json"
            good = json.loads(path.read_text())
            for i, change in enumerate(({"f": 0}, {"r": 0}, {"model": "M2"}, {"kind": "main_A_0"}, {"repeat": 1}, {"fingerprint": "z"})):
                path.write_text(json.dumps({**good, **change}))
                with self.subTest(change=change), self.assertRaises(ValueError):
                    DS.first_repeat(d, "HMP2", "TPG", 2, 1, "scratch_1", DS.Fold(self.cohort, self.space, 2, 1), {"code": "x"})

    def test_stored_fit_of_another_task_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fold = DS.Fold(self.cohort, self.space, 0, 3)
            net, rec = fold.select("TPG", 8, None, (1, 4), (2, 8))
            PT.write_atomic(d / "weights_x_8.pt", net.state_dict())
            P.write_json_atomic(d / "fit_x_8.json", rec)
            blank = fold.network("TPG", 0)
            enc, head = PT.state_digest(blank.encoder.state_dict()), PT.state_digest(blank.heads.state_dict())
            good = (8, 0, enc, head, None)
            self.assertIsNotNone(DS.stored_fit(d, "x_8", *good))
            for bad in ((16, *good[1:]), (8, 1, enc, head, 1.0), (8, 0, "z", head, None), (8, 0, enc, "z", None)):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    DS.stored_fit(d, "x_8", *bad)
            stored = json.loads((d / "fit_x_8.json").read_text())
            other = {1.0: .1, .1: 1.0}[stored["encoder_lr_ratio"]]
            for change in ({"encoder_init_sha256": "z"}, {"head_init_sha256": "z"}, {"encoder_lr_ratio": other}, {"tried": stored["tried"][:1]},
                           {"tried": stored["tried"][::-1]}, {"best_val": stored["best_val"] * 2},
                           {"tried": [stored["tried"][0], [.1, float(stored["tried"][0][1]) * .5, *stored["tried"][1][2:]]]
                            if stored["encoder_lr_ratio"] == 1.0 else [stored["tried"][0], [.1, float(stored["tried"][0][1]) * 2, *stored["tried"][1][2:]]]}):
                (d / "fit_x_8.json").write_text(json.dumps({**stored, **change}))
                with self.subTest(change=list(change)), self.assertRaises(ValueError):
                    DS.stored_fit(d, "x_8", *good)
            later = {k: v for k, v in stored.items() if k != "tried"} | {"repeat": 1, "encoder_lr_ratio": 1.0}
            DS.check_fit(later, 8, 1, enc, head, 1.0)
            for bad in ((8, 1, enc, head, .1), (8, 1, enc, head, None), (8, 2, enc, head, 1.0)):
                with self.assertRaises(ValueError):
                    DS.check_fit(later, *bad)
            with self.assertRaises(ValueError):
                DS.check_fit({**later, "tried": []}, 8, 1, enc, head, 1.0)

    def test_consistent_but_wrong_scratch_records_are_rejected_on_resume(self):
        """All stored fits agree with each other but come from another initialisation: the task must refuse them."""
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            run = lambda: DS.execute(d, self.cohort, self.space, "TPG", 1, 4, 0, None, {"code": "x"}, levels=(8, 16),  # noqa: E731
                                     patience=(1, 4), limit=(2, 8))
            run()
            folder = DS.folder_for(d, "HMP2", "TPG", 1, 4, "scratch_0")
            (folder / "audit.json").unlink()
            for key in ("encoder_init_sha256", "head_init_sha256"):
                keep = {f: f.read_text() for f in folder.glob("fit_*.json")}
                for f, old in keep.items():
                    f.write_text(json.dumps({**json.loads(old), key: "consistently wrong"}))
                with self.subTest(key=key), self.assertRaises(ValueError):
                    run()
                for f, old in keep.items():
                    f.write_text(old)
            run()

    def test_learning_rate_rule_on_records(self):
        t = lambda a, b: [[1.0, a, 1, 1, False, 0.], [.1, b, 1, 1, False, 0.]]  # noqa: E731
        self.assertEqual([DS.chosen_ratio(t(4., b))[0] for b in (3.95, 3.96, 3.97, 4., 5.)], [.1, .1, 1.0, 1.0, 1.0])
        for bad in ([t(1, 1)[0]], t(1, 1)[::-1], t(float("nan"), 1.)):
            with self.assertRaises(ValueError):
                DS.chosen_ratio(bad)

    def test_scratch_is_deterministic_and_batch_independent(self):
        fold = DS.Fold(self.cohort, self.space, 1, 2)
        a, ra = fold.fit("TPG", 8, 0, None, 1.0, (1, 4), (2, 8))
        b, rb = fold.fit("TPG", 8, 0, None, 1.0, (1, 4), (2, 8))
        self.assertNotEqual(ra["final_sha256"], fold.fit("TPG", 8, 1, None, 1.0, (1, 4), (2, 8))[1]["final_sha256"])
        self.assertEqual(ra["final_sha256"], rb["final_sha256"])
        enc, rows = fold.test()
        one = DS.predict(a, rows, enc)
        rev = DS.predict(a, rows[::-1], enc)[::-1]
        for x, y in zip(one, rev):
            np.testing.assert_array_equal(x, y)

    def test_levels_are_nested_and_effective(self):
        for r, f in itertools.product(range(3), range(5)):
            fold = DS.Fold(self.cohort, self.space, r, f)
            elig = set(self.cohort.eligible())
            self.assertTrue(set(fold.train[:64]) <= elig and set(fold.val) <= elig)
            self.assertEqual([fold.train[:n] for n in C.HMP2.levels], [fold.train[:64][:n] for n in C.HMP2.levels])

    def test_interrupted_task_resumes_fit_by_fit(self):
        """A task killed after two fits must end with exactly the results of an uninterrupted task."""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copytree(self.root / "pretrain", d / "pretrain")
            whole = self.go(("main", "B"), r=1, f=1)
            count, real = [0], DS.Fold.fit

            def killed(fold, *a, **k):
                count[0] += 1
                if count[0] == 4:                                           # inside the second fit's selection
                    raise KeyboardInterrupt
                return real(fold, *a, **k)

            with mock.patch.object(DS.Fold, "fit", killed), self.assertRaises(KeyboardInterrupt):
                self.go(("main", "B"), r=1, f=1, root=d)
            again = self.go(("main", "B"), r=1, f=1, root=d)
            for k in whole["fits"]:
                self.assertEqual(whole["fits"][k]["final_sha256"], again["fits"][k]["final_sha256"])
            folder = DS.folder_for(d, "HMP2", "TPG", 1, 1, "main_B_0")
            a = DS.recompute(folder / "predictions.npz")
            b = DS.recompute(DS.folder_for(self.root, "HMP2", "TPG", 1, 1, "main_B_0") / "predictions.npz")
            self.assertEqual(a, b)
            with self.assertRaises(FileExistsError):
                self.go(("main", "B"), r=1, f=1, root=d)

    def test_encoder_learning_rate_is_selected_on_validation_only(self):
        fold = DS.Fold(self.cohort, self.space, 2, 3)
        # 1% margin: 3.96 and 3.95 replace the default of 4, 3.97 (0.75% better), ties and worse values do not
        for low, want in ((3.95, 0.1), (3.96, 0.1), (3.97, 1.0), (4., 1.0), (5., 1.0), (1., 0.1)):
            losses = iter([(4., 1.0), (low, 0.1)])

            def fake(model, level, repeat, state, ratio, *a):
                v, expected = next(losses)
                self.assertEqual((ratio, repeat), (expected, 0))
                return object(), {"best_val": v, "encoder_lr_ratio": ratio, "best_update": 1, "updates": 1, "at_limit": False, "seconds": 1.}
            with mock.patch.object(fold, "fit", side_effect=fake):
                self.assertEqual(fold.select("TPG", 8, None)[1]["encoder_lr_ratio"], want)
        # a ratio of zero would freeze the encoder: the ratio must act on the encoder and only on the encoder
        net, rec = fold.fit("TPG", 8, 0, None, 0.0, (1, 4), (2, 8))
        start = fold.network("TPG", 0)
        wd = lambda m: {k: v for k, v in m.encoder.state_dict().items()}  # noqa: E731
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(wd(net).values(), wd(start).values())))
        self.assertFalse(all(torch.equal(x, y) for x, y in zip(net.heads.state_dict().values(), start.heads.state_dict().values())))

    def test_later_repeats_reuse_the_choice_of_repeat_0(self):
        import shutil
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copytree(self.root / "pretrain", d / "pretrain")
            run = lambda rep: DS.execute(d, self.cohort, self.space, "TPG", 2, 0, rep, None, {"code": "x"}, levels=(8,),  # noqa: E731
                                         patience=(1, 4), limit=(2, 8))
            with self.assertRaises(FileNotFoundError):
                run(1)
            first = run(0)
            self.assertEqual(len(first["fits"]["Scratch|8"]["tried"]), 2)
            folder = DS.folder_for(d, "HMP2", "TPG", 2, 0, "scratch_0")
            path, fit, weights = folder / "audit.json", folder / "fit_Scratch_8.json", folder / "weights_Scratch_8.pt"
            rec = json.loads(fit.read_text())
            other = {1.0: .1, .1: 1.0}[rec["encoder_lr_ratio"]]
            tried = rec["tried"] if other == 1.0 else [rec["tried"][0], [.1, rec["tried"][0][1] * .5, *rec["tried"][1][2:]]]

            def write(audit_rec, fit_rec):
                path.write_text(json.dumps({**first, "fits": {"Scratch|8": audit_rec}}))
                fit.write_text(json.dumps(fit_rec))

            def refused(why):
                with self.subTest(why=why), self.assertRaises((ValueError, FileNotFoundError, KeyError)):
                    run(1)

            # the audit alone, then audit and fit record together, then with a rewritten validation record
            for why, change in (("ratio", {"encoder_lr_ratio": other}), ("ratio and losses", {"encoder_lr_ratio": other, "tried": tried}),
                                ("ratio, losses and best", {"encoder_lr_ratio": other, "tried": tried, "best_val": tried[1][1]}),
                                ("initial encoder", {"encoder_init_sha256": "z"}), ("initial head", {"head_init_sha256": "z"}),
                                ("roster", {"roster_sha256": "z"}), ("validation roster", {"validation_sha256": "z"}),
                                ("best step", {"best_update": rec["best_update"] + 1}), ("trace", {"trace": rec["trace"] + [[99, 1., 0.]]}),
                                ("limit", {"at_limit": not rec["at_limit"]}), ("weights", {"final_sha256": "z"})):
                write({**rec, **change}, rec)
                refused(f"audit: {why}")
                write({**rec, **change}, {**rec, **change})
                refused(f"audit and fit: {why}")
            write(rec, rec)
            path.write_text(json.dumps({**first, "fits": {"Scratch|8": rec, "Scratch|16": rec}}))
            refused("extra fit")
            write(rec, rec)
            held = weights.read_bytes()
            weights.unlink()
            refused("missing weights")
            weights.write_bytes(held)
            fit.unlink()
            refused("missing fit")
            write(rec, rec)
            self.assertEqual(run(1)["fits"]["Scratch|8"]["encoder_lr_ratio"], rec["encoder_lr_ratio"])

    def test_later_repeats_check_the_encoders_of_repeat_0(self):
        """An arm of repeat 0 that was fitted from another encoder must not pass its learning rate on."""
        import shutil
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            shutil.copytree(self.root / "pretrain", d / "pretrain")
            self.go(("main", "B"), r=2, f=0, root=d)
            fold, arms = DS.Fold(self.cohort, self.space, 2, 0), DS.arms_of("main", "B")
            call = lambda: DS.reused_choices(d, "TPG", "main_B_1", fold, {"code": "x"}, ("main", "B"), arms, (8, 16))  # noqa: E731
            good = call()
            self.assertEqual(set(good), DS.expected_fits("main", "B", (8, 16)))
            folder = DS.folder_for(d, "HMP2", "TPG", 2, 0, "main_B_0")
            audit, keep = json.loads((folder / "audit.json").read_text()), {f: f.read_bytes() for f in folder.glob("*_B.P?_8.*")}
            for end in ("json", "pt"):                                      # both arms exchanged, consistently in every file
                x, y = (folder / f"{'fit' if end == 'json' else 'weights'}_B.{n}_8.{end}" for n in ("P2", "P1"))
                a, b = x.read_bytes(), y.read_bytes()
                x.write_bytes(b), y.write_bytes(a)
            fits = {**audit["fits"], "B.P2|8": audit["fits"]["B.P1|8"], "B.P1|8": audit["fits"]["B.P2|8"]}
            (folder / "audit.json").write_text(json.dumps({**audit, "fits": fits}))
            with self.assertRaises(ValueError):
                call()
            for f, v in keep.items():
                f.write_bytes(v)
            (folder / "audit.json").write_text(json.dumps(audit))
            self.assertEqual(call(), good)
            enc = PT.folder_for(d, "HMP2", "main", "TPG", "B", 0) / "encoder_own_1.pt"
            enc.unlink()
            with self.assertRaises(FileNotFoundError):
                call()

    def test_reused_ratio_is_the_one_of_the_stored_fit(self):
        """With the rule turned around both outcomes occur, and repeat 1 follows each of them."""
        for margin, want in ((-9., .1), (1.1, 1.0)):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(DS, "LR_MARGIN", margin):
                run = lambda rep: DS.execute(Path(d), self.cohort, self.space, "TPG", 2, 0, rep, None, {"code": "x"}, levels=(8,),  # noqa: E731
                                             patience=(1, 4), limit=(2, 8))["fits"]["Scratch|8"]["encoder_lr_ratio"]
                self.assertEqual([run(0), run(1), run(2)], [want] * 3)

    def test_update_based_early_stopping(self):
        fold = DS.Fold(self.cohort, self.space, 0, 1)
        values = iter([5., 4., 3.] + [3.5] * 1000)
        with mock.patch.object(DS, "evaluate_loss", side_effect=lambda *a: next(values)):
            rec = fold.fit("TPG", 8, 0, None, 1.0, (1, 20), (1000, 1000))[1]
        # 8 patients: one update per epoch, validation every 4 updates: best at 12, patience 20 -> stop at 32
        self.assertEqual((rec["interval"], rec["patience"], rec["best_update"], rec["updates"]), (4, 20, 12, 32))
        values = iter([5.] * 1000)
        with mock.patch.object(DS, "evaluate_loss", side_effect=lambda *a: next(values)):
            rec = fold.fit("TPG", 64, 0, None, 1.0, (10, 8), (2, 8))[1]
        # 64 patients: 4 updates per epoch; patience max(40, 8); limit max(8, 8) = 8 updates
        self.assertEqual((rec["patience"], rec["limit"], rec["updates"], rec["best_update"], rec["at_limit"]), (40, 8, 8, 4, True))

    def test_best_weights_are_restored(self):
        """The returned network must be the one of the best validation point, not the last one."""
        fold = DS.Fold(self.cohort, self.space, 0, 1)
        values = iter([2.] + [5.] * 1000)                                   # best at update 4, training goes on to 24
        with mock.patch.object(DS, "evaluate_loss", side_effect=lambda *a: next(values)):
            net, rec = fold.fit("TPG", 8, 0, None, 1.0, (1, 20), (1000, 1000))
        self.assertEqual((rec["best_update"], rec["updates"]), (4, 24))
        values = iter([2.] * 10)
        with mock.patch.object(DS, "evaluate_loss", side_effect=lambda *a: next(values)):
            short, rec4 = fold.fit("TPG", 8, 0, None, 1.0, (1, 20), (1, 4))
        self.assertEqual(rec4["updates"], 4)
        for x, y in zip(net.state_dict().values(), short.state_dict().values()):
            self.assertTrue(torch.equal(x, y))

    def test_stop_inside_an_epoch(self):
        """48 patients: 3 updates per epoch, validation every 4; the stop must not wait for the end of the epoch."""
        fold = DS.Fold(self.cohort, self.space, 0, 1)
        values = iter([2.] + [5.] * 1000)
        with mock.patch.object(DS, "evaluate_loss", side_effect=lambda *a: next(values)):
            rec = fold.fit("TPG", 48, 0, None, 1.0, (1, 12), (1000, 1000))[1]
        self.assertEqual((rec["interval"], rec["best_update"], rec["updates"]), (4, 4, 16))

    def test_default_patience_is_at_least_100_updates_at_every_level(self):
        for level in (8, 16, 32, 48, 64, 128):
            per = -(-level // T.BATCH)
            self.assertGreaterEqual(max(DS.PATIENCE[0] * per, DS.PATIENCE[1]), 100)
            self.assertGreaterEqual(max(DS.LIMIT[0] * per, DS.LIMIT[1]), 1200)

    def test_encoder_digest_is_enforced(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "audit.json").write_text((self.folder / "audit.json").read_text())
            s = torch.load(self.folder / "encoder_common_0.pt", weights_only=True)
            k = next(iter(s["state"]))
            s["state"][k] = s["state"][k] + 1
            torch.save(s, d / "encoder_common_0.pt")
            with self.assertRaises(ValueError):
                PT.load_encoder(d, "common", 0)


def fake_results(effect=0.0, n=40, seed=0, cohorts=stats.COHORTS, tpg_extra=0.0):
    """Results object with known effects. Every A/B/C arm equals Scratch plus noise; arm 1 gets `effect` added."""
    rng, res = np.random.default_rng(seed), stats.Results()
    for c in cohorts:
        ids = [f"{c}{i:03d}" for i in range(n)]
        for r in range(3):
            for i, p in enumerate(ids):
                res.fold[c][p, r] = i % 5
        for m in M.MODELS:
            for level in stats.LEVELS[c]:
                base = {p: rng.uniform(4, 8) for p in ids}
                for p in ids:
                    for r in range(3):
                        for s in range(3):
                            res.scratch[c, m, level][p][r, s] = base[p] + rng.normal(0, .1)
                for comp, arms in K.COMPARISONS.items():
                    for j, a in enumerate(arms):
                        shift = effect * (j == 0) + tpg_extra * (j == 0 and m == "TPG")
                        for suffix in ("", ".own", ".nonewborn"):
                            for p in ids:
                                for r in range(3):
                                    for s in range(3):
                                        res.arm[c, m, f"{comp}.{a}{suffix}", level][p][r, s] = base[p] + shift + rng.normal(0, .1)
    res.check()
    return res


class Statistics(unittest.TestCase):
    def test_nb_degenerate_cases(self):
        z = stats.nb_test([0.0] * 15)
        self.assertEqual((z["t"], z["p_nb"], z["degenerate"]), (0.0, 1.0, True))
        c = stats.nb_test([-.5] * 15)
        self.assertEqual((c["t"], c["p_nb"], c["degenerate"], c["favourable_folds"]), (None, None, True, 15))
        n = stats.nb_test(np.arange(15) - 3.)
        self.assertFalse(n["degenerate"])
        # hand: mean 4, s^2 = 20, se = sqrt((1/15 + 1/4) * 20)
        self.assertAlmostEqual(n["t"], 4 / np.sqrt((1 / 15 + .25) * 20), places=10)
        json.dumps([z, c, n], allow_nan=False)

    def test_complete_publication_including_identical_arms(self):
        from benchmarks.small_sample_stats_v1.run import publish
        from . import report
        res = fake_results(effect=-.2, n=20)
        for m in M.MODELS:
            for lv in stats.LEVELS["HMP2"]:
                res.arm["HMP2", m, "A.single", lv] = copy.deepcopy(res.arm["HMP2", m, "A.linked", lv])
        res.fits = [{"cohort": "HMP2", "model": "M2", "r": 0, "f": f, "fit": "Scratch|8", "repeat": 0, "best_update": 10, "updates": 110,
                     "at_limit": f == 0, "encoder_lr_ratio": .1 if f == 1 else 1.0, "seconds": 100. if f == 2 else 1.} for f in range(5)]
        summary, main, extras = report.documents(res, [{"x": 1}], {"HMP2": {}})
        with tempfile.TemporaryDirectory() as d:
            publish(Path(d) / "out", summary, main, extras)
            for name in ("summary.json", "nb.json", "curves.json", "fits.json"):
                json.loads((Path(d) / "out" / name).read_text(encoding="utf-8"))
            fit = json.loads((Path(d) / "out" / "fits.json").read_text(encoding="utf-8"))[0]
        self.assertEqual((fit["at_limit"], fit["share_small_encoder_lr"], fit["slower_than_3x_median"]), (1, .2, 1))
        self.assertNotIn("NB p", main)
        self.assertNotIn('"nb"', json.dumps(summary))
        self.assertIn("degenerate", extras["NB.md"])
        self.assertIn("Primary analysis", extras["NEWBORN.md"])
        self.assertEqual(extras["CURVES.md"].count("\n| HMP2 |") + extras["CURVES.md"].count("\n| MSK |"), 180)
        self.assertTrue(all("ci95" in r and "share_first_better" in r for r in summary["primary"]))

    def test_expected_fits(self):
        self.assertEqual(DS.expected_fits(None, None, (8, 16)), {"Scratch|8", "Scratch|16"})
        self.assertEqual(len(DS.expected_fits("main", "A", C.HMP2.levels)), 14)
        self.assertEqual(DS.expected_fits("nonewborn", "B", C.HMP2.levels),
                         {"B.P2.nonewborn|8", "B.P2.nonewborn|64", "B.P1.nonewborn|8", "B.P1.nonewborn|64"})

    def test_primary_list(self):
        rows = stats.primary_list()
        self.assertEqual(len(rows), 210)
        self.assertEqual(Counter(r[1] for r in rows), {"M2": 90, "TPG": 90, "M2 − TPG": 30})

    def test_hand_computed_paired_difference(self):
        res = stats.Results()
        res.scratch["HMP2", "M2", 8] = {"p": {(r, s): [1., 2., 4.][r] + [-1, 0, 1][s] for r in range(3) for s in range(3)}}
        res.arm["HMP2", "M2", "A.linked", 8] = {"p": {(r, s): [2., 2., 2.][r] + s for r in range(3) for s in range(3)}}
        d = stats.paired(res, "HMP2", "M2", "A.linked", "Scratch", 8)
        self.assertEqual(d["p"][1, 2], 2 + 2 - (2 + 1))                          # same fold and same repeat
        # per repeat: mean over seeds of (2 + s - scratch) = 3 - scratch -> 2, 1, -1; mean 2/3
        self.assertAlmostEqual(stats.patient_mean(d)["p"], 2 / 3)
        res.arm["HMP2", "M2", "A.single", 8] = {"p": {(r, s): 5. for r in range(3) for s in range(3)}}
        d = stats.paired(res, "HMP2", "M2", "A.linked", "A.single", 8)
        self.assertAlmostEqual(stats.patient_mean(d)["p"], -2.)

    def test_sign_flip_against_exhaustive(self):
        x = np.array([.5, -.2, .9, .4, .3, -.1, .7, .6])
        exact = np.mean([abs(np.mean(np.array(s) * x)) >= abs(x.mean()) - 1e-12 for s in itertools.product((-1, 1), repeat=8)])
        self.assertAlmostEqual(stats.sign_flip(x, np.random.default_rng(0)), exact, delta=.01)
        self.assertEqual(stats.sign_flip(np.zeros(5), np.random.default_rng(0)), 1.0)
        self.assertEqual(stats.sign_flip(np.ones(60), np.random.default_rng(0)), 1 / 20001)

    def test_bh_against_hand(self):
        rows = stats.add_q([{"p": p} for p in (.01, .04, .03, .5)])
        np.testing.assert_allclose([r["q_bh"] for r in rows], [.04, .04 * 4 / 3, .04 * 4 / 3, .5])

    def test_direction_and_difference_in_differences(self):
        res = fake_results(effect=-.5, tpg_extra=-.5)
        rows = stats.primary(res)
        for r in rows:
            if r["model"] in M.MODELS:
                direct = r["first"] in ("linked", "P2")
                want = (-.5 if r["model"] == "M2" else -1.) if direct else 0.
                self.assertAlmostEqual(r["mean_difference"], want, delta=.12)
                self.assertEqual(r["share_first_better"] > .9, direct)
            else:
                self.assertAlmostEqual(r["mean_difference"], .5, delta=.12)   # M2 - TPG = -.5 - (-1.)
                self.assertLess(r["p"], .01)
        self.assertEqual(len(stats.newborn(res)), 24)
        self.assertEqual(len(stats.own_step(res)), 72)

    def test_null_is_not_systematically_detected(self):
        p = [stats.row(fake_results(0., n=30, seed=s, cohorts=("HMP2",)), "HMP2", "M2", "A", 8, "linked", "single", s)["p"]
             for s in range(40)]
        self.assertLess(np.mean(np.array(p) < .05), .2)
        self.assertGreater(np.mean(np.array(p) < .6), .35)

    def test_identical_arms_give_exact_zero(self):
        res = fake_results()
        res.arm["HMP2", "M2", "A.single", 8] = copy.deepcopy(res.arm["HMP2", "M2", "A.linked", 8])
        r = stats.row(res, "HMP2", "M2", "A", 8, "linked", "single", 0)
        self.assertEqual((r["mean_difference"], r["p"], r["relative_ci95"]), (0., 1., [0., 0.]))

    def test_faults_are_rejected(self):
        res = fake_results(cohorts=("HMP2",))
        bad = copy.deepcopy(res)
        next(iter(bad.arm["HMP2", "M2", "B.P2", 16].values())).pop((0, 0))
        with self.assertRaises(ValueError):
            bad.check()
        bad = copy.deepcopy(res)
        bad.arm["HMP2", "M2", "B.P2", 16].pop(sorted(bad.arm["HMP2", "M2", "B.P2", 16])[0])
        with self.assertRaises(ValueError):
            bad.check()
        bad = copy.deepcopy(res)
        bad.arm["HMP2", "TPG", "A.linked", 8].pop(sorted(bad.arm["HMP2", "TPG", "A.linked", 8])[0])
        with self.assertRaises((ValueError, KeyError)):
            stats.row(bad, "HMP2", "M2 − TPG", "A", 8, "linked", "single", 0)

    def audit(self, **kw):
        extra = {"best_update": 1, "updates": 2, "at_limit": False, "seconds": 1.}
        fit = {"roster_sha256": "a", "validation_sha256": "b", "head_init_sha256": "c", "repeat": 0, "encoder_lr_ratio": 1.0, **extra}
        return {"cohort": "HMP2", "model": "M2", "r": 0, "f": 0, "repeat": 0, "kind": "scratch", "fingerprint": "f", "transform": "t",
                "targets": "t", "seconds": 1.0, "entry": {"code": {"x": 1}}, "fits": {"Scratch|8": fit, "A.linked|8": dict(fit)}, **kw}

    def test_provenance_mismatches_are_rejected(self):
        mse, truth = {"Scratch": {"8": {"p": 1.}}}, np.zeros((2, 3))
        extra = {"best_update": 1, "updates": 2, "at_limit": False, "seconds": 1.}
        arm = {"A.linked": {"8": {"p": 1.}}}
        for change in ({"fingerprint": "g"}, {"transform": "u"}, {"entry": {"code": {"x": 2}}},
                       {"fits": {"A.linked|8": {"roster_sha256": "z", "validation_sha256": "b", "head_init_sha256": "c", "repeat": 0, "encoder_lr_ratio": 1.0, **extra}}},
                       {"targets": "other"}, {"repeat": 1},
                       {"fits": {"A.linked|8": {"roster_sha256": "a", "validation_sha256": "b", "head_init_sha256": "z", "repeat": 0, "encoder_lr_ratio": 1.0, **extra}}}):
            res = stats.Results()
            res.add(self.audit(), mse, truth, 0)
            with self.subTest(change=change), self.assertRaises(ValueError):
                res.add(self.audit(**change), arm, truth, 0)
        res = stats.Results()
        res.add(self.audit(), mse, truth, 0)
        for rows in ({"q": 1.}, {"p": float("nan")}, {"p": -1.}):
            with self.assertRaises(ValueError):
                res.add(self.audit(), {"A.linked": {"8": rows}}, truth, 0)
        res = stats.Results()
        res.add(self.audit(), mse, truth, 0)
        with self.assertRaises(ValueError):
            res.add(self.audit(), mse, truth, 0)                            # duplicate
        with self.assertRaises(ValueError):
            res.add(self.audit(), arm, truth, 1)                                   # wrong repeat


class Settings(unittest.TestCase):
    def test_side_by_side(self):
        rows = P.side_by_side(C.HMP2, C.MSK)
        self.assertTrue(all(a == b for kind, _, a, b in rows if kind == "shared"))
        with mock.patch.object(P, "settings", side_effect=[{"shared": {"x": 1}}, {"shared": {"x": 2}}]):
            with self.assertRaises(ValueError):
                P.side_by_side(C.HMP2, C.MSK)

    def test_derived_parameters_follow_the_rules(self):
        self.assertEqual((C.HMP2.denominator, C.HMP2.block), (int(np.ceil(57 / 10) * 10) * 7, 8 // 4 * 7))
        self.assertEqual((C.MSK.denominator, C.MSK.block), (int(np.ceil(114 / 10) * 10), int(np.ceil(58 / 4))))

    def test_report_tables(self):
        from . import report
        res = fake_results(effect=-.2, n=20)
        main = stats.primary(res)
        md = report.table("t", main, "n")
        self.assertEqual(md.count("\n| HMP2 |") + md.count("\n| MSK |"), 210)
        c = report.curves(res)
        self.assertEqual(len(c), 2 * 2 * 3 * 5 * 3)
        self.assertTrue(all(x["relative"] == 0 for x in c if x["arm"] == "Scratch"))
        x = next(r for r in main if (r["cohort"], r["model"], r["comparison"], r["level"], r["first"], r["second"])
                 == ("MSK", "TPG", "C", 128, "linked", "Scratch"))
        y = next(r for r in c if (r["cohort"], r["model"], r["comparison"], r["level"], r["arm"]) == ("MSK", "TPG", "C", 128, "linked"))
        self.assertAlmostEqual(x["relative"], y["relative"], places=10)

    def test_frozen_parameters_are_checked_against_the_data(self):
        from dataclasses import replace
        cohort = synthetic.make()
        rows = [(int(d[cohort.history_index(d)].max()), [int(x) for x in d[cohort.target_index(d)]])
                for d in (next(iter(cohort.down[k].segments.values()))[0] for k in cohort.eligible())]
        smallest = min(len(set(cohort.eligible()) - set(t)) for t in cohort.test_fold.values())
        latest = max(int(next(iter(q.segments.values()))[0][-1]) for q in cohort.down.values())
        good = replace(cohort.params, b_window=K.gap_window(rows), nval=smallest // 5,
                       denominator=int(np.ceil(np.ceil(latest / 7) / 10)) * 70)
        cohort.params = good
        self.assertEqual(cohort.check_derived()["b_window"], list(K.gap_window(rows)))
        lo, hi = good.b_window
        for change in ({"b_window": (lo, hi + 1)}, {"b_window": (lo + 1, hi)}, {"nval": good.nval + 1}, {"nval": good.nval - 1},
                       {"levels": (8, smallest)}, {"denominator": good.denominator + 70}, {"block": 21}, {"offset": 1}):
            cohort.params = replace(good, **change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                cohort.check_derived()

    def test_code_digest_excludes_tests(self):
        code = P.code_digest()
        for need in ("paper1_results_v1/nb.py", "paper1_results_v1/build.py", "small_sample_stats_v1/run.py", "hmp2_extpretrain_v2/run_v2.py",
                     "msk_validation_v1/inputs.py", "unified_abc_v1_frozen/freeze.py", "unified_abc_v1_frozen/run.py"):
            self.assertIn(need, code)
        self.assertFalse(any("test_" in k for k in P.code_digest()))
        self.assertIn("unified_abc_v1_frozen/tasks.py", P.code_digest())


class Gates(unittest.TestCase):
    """Manifest, preflight, width and release records with synthetic cohorts."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.load = lambda name, wide=False: synthetic.make(C.MSK if name == "MSK" else C.HMP2, seed=3)
        for target, value in ((F.C, "load"), (F, "holdout_rule"), (F, "accessions"), (F, "check_prior_folds"), (F, "asv_profiles")):
            fake = {"load": lambda *a: self.load(*a), "holdout_rule": lambda c: c.params.holdout,
                    "accessions": lambda: None, "check_prior_folds": lambda: {}, "asv_profiles": lambda: None}[value]
            p = mock.patch.object(target, value, fake)
            p.start()
            self.addCleanup(p.stop)
        self.full = lambda cohort, space, enc, passes, acc, fine: {"transform": space.digest()}
        p = mock.patch.object(F.accept, "full", self.full)
        p.start()
        self.addCleanup(p.stop)
        for name in ("HMP2", "MSK"):
            F.prepare(self.root, name, 300)

    def test_every_changed_input_is_rejected(self):
        F.task(self.root, "HMP2", "M2", False)
        good = self.load
        self.load = lambda *a: synthetic.make(C.HMP2, seed=4)               # another cache, same file names
        with self.assertRaises(ValueError):
            F.task(self.root, "HMP2", "M2", False)
        self.load = good
        with mock.patch.object(P, "environment", lambda: {"torch": "other"}), self.assertRaises(ValueError):
            F.task(self.root, "HMP2", "M2", False)
        code = P.code_digest()
        with mock.patch.object(P, "code_digest", lambda: {**code, "paper1_results_v1/nb.py": "x"}), self.assertRaises(ValueError):
            F.task(self.root, "HMP2", "M2", False)
        (self.root / "space_HMP2.npz").write_bytes((self.root / "space_MSK.npz").read_bytes())
        with self.assertRaises(ValueError):
            F.task(self.root, "HMP2", "M2", False)

    def test_formal_tasks_need_the_release(self):
        with self.assertRaises(FileNotFoundError):
            F.task(self.root, "HMP2", "M2", True)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            RUN.main(["pretrain", "--root", str(self.root), "--index", "0"])          # no --authorized
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            RUN.main(["preflight", "--root", str(self.root)])

    def records(self, hours=10., gib=2., only=None, **changes):
        """Consistent synthetic evidence; `changes` edits the records of one label of HMP2 TPG `only` (default A)."""
        for name in ("HMP2", "MSK"):
            for model in M.MODELS:
                for c in K.COMPARISONS:
                    for label, host in (("a", "n1"), ("b", "n2"), ("whole", "n1"), ("slices", "n1")):
                        w = F.is_wide(self.root, name, model)
                        rec = {"cohort": name, "model": model, "comparison": c, "label": label, "host": host,
                               "entry": {"manifest": P.sha(self.root / f"manifest_{name}.json"), "wide": w, "release": None}}
                        if label in "ab":
                            rec.update(S=7, losses=[1., 2.], base=[1., 1.], stream=["x", "y"], hours={"150": hours / 2, "300": hours}, peak_gib=gib)
                        else:
                            rec.update(state="s", networks="n", optimisers="o", selected="k", S=7, boundary=1050, updates=1088, trained=24,
                                       extended=True, status="running", history=[[1050, 1., 1.], [1088, 1., 1.]], base=[1., 1.],
                                       best_step=1088, arm_best=[[1., 1088]] * 2, stream=["x", "y"],
                                       slices=[] if label == "whole" else [["n1", 1026, 1], ["n1", 1050, 2]])
                        rec.update(copy.deepcopy(changes.get(label, {})) if (name, model, c) == ("HMP2", "TPG", only or "A") else {})
                        p = F.preflight_path(self.root, name, model, c, label)
                        p.parent.mkdir(exist_ok=True)
                        p.write_text(json.dumps(rec))

    def test_release_accepts_only_complete_consistent_evidence(self):
        self.records()
        with self.assertRaises(ValueError):
            F.release(self.root)                                            # width not decided
        self.assertFalse(F.decide_width(self.root))
        good = {"a": {"manifest": "z", "wide": False, "release": None}}
        bad = [{"b": {"host": "n1"}}, {"b": {"losses": [1.001, 2.]}}, {"b": {"losses": [1.]}}, {"a": {"losses": [1., 2., 3.]}},
               {"b": {"losses": [1., None]}}, {"a": {"losses": [1., "x"]}}, {"b": {"losses": [0., 2.]}}, {"b": {"base": [1., 0.]}},
               {"b": {"base": [1., 2.]}}, {"b": {"stream": ["x", "z"]}}, {"a": {"entry": good["a"]}}, {"a": {"label": "b"}},
               {"a": {"comparison": "B"}}, {"slices": {"host": "n3"}}, {"slices": {"slices": [["n1", 1026, 1]]}},
               {"slices": {"slices": [["n1", 1026, 1], ["n2", 1050, 2]]}}, {"slices": {"slices": [["n1", 1026, 1], ["n1", 1051, 2]]}},
               {"slices": {"slices": [["n1", 1026, 1], ["n1", 1050, 1]]}},
               {"slices": {"slices": [["n1", 0, 1], ["n1", 1050, 2]]}}, {"a": {"S": 8}}, {"b": {"S": 8}}]
        for key, value in (("state", "t"), ("networks", "t"), ("optimisers", "t"), ("selected", "t"), ("stream", ["x", "z"]), ("best_step", 1050),
                           ("arm_best", [[1., 1050]] * 2), ("updates", 1089), ("history", [[1050, 1., 1.], [1088, 1., 2.]]), ("base", [1., 2.])):
            bad.append({"slices": {key: value}})
        both = lambda **k: {"whole": k, "slices": k}  # noqa: E731
        early = lambda edge, up: both(boundary=edge, updates=up, history=[[edge, 1., 1.], [up, 1., 1.]])  # noqa: E731
        bad += [both(extended=False), both(status="stopped"), both(trained=0), both(history=[[1088, 1., 1.]]), both(S=8),
                both(history=[[1024, 1., 1.], [1088, 1., 1.]]), both(history=[[1050, 1., 1.], [1087, 1., 1.]]), both(boundary=1049),
                both(updates=1050, history=[[1050, 1., 1.], [1050, 1., 1.]])]
        # the small-budget evidence of the earlier version (1 S -> 2 S) must never be accepted
        old = early(7, 14)
        old["slices"] = {**old["slices"], "slices": [["n1", 0, 1], ["n1", 7, 2]]}
        bad.append(old)
        moved = both(S=6, boundary=900, updates=960, history=[[900, 1., 1.], [960, 1., 1.]])      # consistent, but another task
        moved["slices"] = {**moved["slices"], "slices": [["n1", 876, 1], ["n1", 900, 2]]}
        bad.append(moved)
        other = early(350, 384)                                             # fully consistent, but at 50 S instead of 150 S
        other["slices"] = {**other["slices"], "slices": [["n1", 326, 1], ["n1", 350, 2]]}
        bad.append(other)
        for change in bad:
            self.records(**change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                F.release(self.root)
        self.records()
        F.preflight_path(self.root, "MSK", "M2", "C", "slices").unlink()
        with self.assertRaises(FileNotFoundError):
            F.release(self.root)
        self.records()
        self.assertEqual(len(F.release(self.root)), 12)
        cohort, space, entry = F.task(self.root, "HMP2", "M2", True)
        self.assertEqual(entry, F.formal_entry(self.root, "HMP2", "M2"))
        (self.root / "width.json").write_text(json.dumps({"wide": False}))
        with self.assertRaises(ValueError):
            F.task(self.root, "HMP2", "M2", True)

    def test_release_needs_full_acceptance(self):
        self.records()
        F.decide_width(self.root)
        p = self.root / "manifest_MSK.json"
        p.write_text(json.dumps({**json.loads(p.read_text()), "passes": 10}))
        self.records()                                                      # preflight evidence of exactly these manifests
        with self.assertRaises(ValueError):
            F.release(self.root)
        p.write_text(json.dumps({**json.loads(p.read_text()), "passes": 300}))
        self.records()
        F.release(self.root)

    def test_width_rule(self):
        self.records(hours=241.)
        self.assertTrue(F.decide_width(self.root))
        self.assertTrue(F.is_wide(self.root, "HMP2", "TPG"))
        self.assertFalse(F.is_wide(self.root, "HMP2", "M2") or F.is_wide(self.root, "MSK", "TPG"))
        self.assertEqual(F.task(self.root, "HMP2", "TPG", False)[0].params.block, 28)
        self.assertEqual(F.task(self.root, "HMP2", "M2", False)[0].params.block, 14)
        with self.assertRaises(FileExistsError):
            F.decide_width(self.root)                                       # registered once
        with self.assertRaises(FileNotFoundError):
            F.release(self.root)                                            # the wide configuration was not measured
        self.records(hours=241.)                                            # measured with the wide patches: still too slow
        with self.assertRaisesRegex(ValueError, "exceeds the resource limits"):
            F.release(self.root)
        self.records(hours=100.)
        self.assertEqual(len(F.release(self.root)), 12)

    def test_every_limit_and_every_tpg_task_counts(self):
        for only in "ABC":
            for label in "ab":
                for change in ({"hours": {"150": 100., "300": 240.5}}, {"hours": {"150": 121., "300": 200.}},
                               {"hours": {"150": 50., "300": 171.}}, {"peak_gib": 33.}):
                    with self.subTest(only=only, label=label, change=change):
                        self.records(only=only, **{label: change})
                        self.assertTrue(F.exceeds(F.tpg_cost(self.root, False)))
        self.records(a={"hours": {"150": 120., "300": 240.}, "peak_gib": 32.})
        self.assertFalse(F.exceeds(F.tpg_cost(self.root, False)))
        for change in ({"peak_gib": None}, {"hours": {"150": 1., "300": None}}, {"hours": {"150": 0., "300": 1.}}):
            self.records(a=change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                F.tpg_cost(self.root, False)

    def test_width_record_must_follow_from_the_measurements(self):
        self.records(hours=10.)
        F.decide_width(self.root)
        self.records(hours=241.)                                            # evidence exchanged after the decision
        with self.assertRaises(ValueError):
            F.release(self.root)
        (self.root / "width.json").unlink()
        self.records(hours=10.)                                             # affordable: the exception is not available
        (self.root / "width.json").write_text(json.dumps({"wide": True, "narrow": F.tpg_cost(self.root, False)}))
        self.records(hours=10.)
        with self.assertRaisesRegex(ValueError, "does not follow"):
            F.release(self.root)

    def test_holdout_rule(self):
        mock.patch.stopall()
        c = synthetic.make()

        def lists(cohort, people, ok):
            if len(people) / len(cohort.pool) not in ok:
                raise ValueError("no")

        for ok, want in (((.85, .9), .15), ((.9,), .10)):
            with mock.patch.object(F.tasks, "c_lists", lambda cohort, people: lists(cohort, people, ok)):
                self.assertEqual(ORIGINAL_RULE(c), want)
        with mock.patch.object(F.tasks, "c_lists", lambda cohort, people: lists(cohort, people, ())), self.assertRaises(ValueError):
            ORIGINAL_RULE(c)

    def test_preflight_on_synthetic_inputs_is_releasable_evidence(self):
        """whole / slices cross the real 150 S boundary with unchanged constants; the records satisfy the release sheet."""
        self.records()
        for x in F.LABELS:
            F.preflight_path(self.root, "HMP2", "TPG", "B", x).unlink()
        self.assertEqual(F.preflight(self.root, "HMP2", "TPG", "B", "whole"), 0)
        codes = []
        for pid in (11, 12):                                                # the process number is part of the evidence
            with mock.patch.object(PT.os, "getpid", lambda pid=pid: pid):
                codes.append(F.preflight(self.root, "HMP2", "TPG", "B", "slices"))
        self.assertEqual(codes, [75, 0])
        w, r = (F.read(F.preflight_path(self.root, "HMP2", "TPG", "B", x)) for x in ("whole", "slices"))
        for k in F.SAME:
            self.assertEqual(w[k], r[k], k)
        self.assertEqual((w["boundary"], w["extended"], w["status"]), (150 * w["S"], True, "running"))
        self.assertEqual([x[1] for x in r["slices"]], [w["boundary"] - 24, w["boundary"]])
        self.assertGreater(w["best_step"], w["boundary"] - 1)               # the real losses after 150 S take part in the selection
        with mock.patch.object(P, "peak_gib", lambda: 1.0):                 # not available on every platform
            F.preflight(self.root, "HMP2", "TPG", "B", "a")
        with self.assertRaises(FileExistsError):
            F.preflight(self.root, "HMP2", "TPG", "B", "a")
        a = F.preflight_path(self.root, "HMP2", "TPG", "B", "a")
        a.with_name(a.name.replace("_a.json", "_b.json")).write_text(json.dumps({**F.read(a), "label": "b", "host": "other"}))
        self.assertEqual(F.read(a)["base"], w["base"])
        F.decide_width(self.root)
        self.assertEqual(len(F.release(self.root)), 12)

    def test_boundary_check_detects_a_broken_resume(self):
        """Whatever the restore loses, the two records must differ."""
        self.assertEqual(F.preflight(self.root, "HMP2", "TPG", "B", "whole"), 0)
        whole = F.read(F.preflight_path(self.root, "HMP2", "TPG", "B", "whole"))
        real = PT.Run.restore

        def optimisers(run, s):
            real(run, {**s, "opts": [o.state_dict() for o in run.opts]})

        def networks(run, s):
            keep = [copy.deepcopy(n.state_dict()) for n in run.nets]
            real(run, {**s, "nets": keep})

        def sampling(run, s):
            real(run, s)
            step = run.plan.step
            run.plan.step = lambda n: step(n + 1)

        def selection(run, s):
            real(run, s)
            run.stop.best = 0.0

        def kept(run, s):
            real(run, s)
            run.keep.pop("short")

        for broken in (optimisers, networks, sampling, selection, kept):
            folder = self.root / "preflight" / "HMP2_TPG_B_slices.task"
            import shutil
            shutil.rmtree(folder, ignore_errors=True)
            out = F.preflight_path(self.root, "HMP2", "TPG", "B", "slices")
            out.unlink(missing_ok=True)
            self.assertEqual(F.preflight(self.root, "HMP2", "TPG", "B", "slices"), 75)
            with mock.patch.object(PT.Run, "restore", broken):
                self.assertEqual(F.preflight(self.root, "HMP2", "TPG", "B", "slices"), 0)
            with self.subTest(broken=broken.__name__):
                self.assertNotEqual([whole[k] for k in F.SAME], [F.read(out)[k] for k in F.SAME])

    def test_fast_forward_uses_the_real_schedule_and_rule(self):
        cohort, space, entry = F.task(self.root, "HMP2", "TPG", False)
        enc = F.encode_pool(cohort, space)
        for c in "AB":
            run, plain = (PT.Run(cohort, space, enc, c, "TPG", 0) for _ in range(2))
            F.fast_forward(run, 60)
            for _ in range(60):
                plain.advance()
            self.assertEqual((run.step, run.stream, run.seen, run.cells, run.target_visits, run.stop.covered_at),
                             (plain.step, plain.stream, plain.seen, plain.cells, plain.target_visits, plain.stop.covered_at))
            self.assertEqual([PT.state_digest(n.state_dict()) for n in run.nets], run.initial)      # no update was computed
            self.assertEqual(run.stop.base, plain.stop.base)
        F.fast_forward(run, 150 * run.plan.S - 24)
        self.assertTrue(run.running and not run.stop.extended)
        self.assertGreater(run.stop.best, 2.)
        before = run.initial
        for _ in range(24):
            run.advance()                                                   # the patches are gone: real updates again
        self.assertNotEqual([PT.state_digest(n.state_dict()) for n in run.nets], before)
        self.assertTrue(run.stop.extended and run.running and run.stop.best < 2.)
        self.assertEqual((stopping.FIRST, stopping.LAST, stopping.MIN_STEPS), (150, 300, 640))

    def test_deep_digest_sees_every_part(self):
        a = {"x": torch.arange(4.), "y": [1, {"z": (2., "s")}], "b": True}
        ref = F.deep_digest(a)
        self.assertEqual(F.deep_digest(copy.deepcopy(a)), ref)
        b = copy.deepcopy(a)
        b["x"][3] += 1e-6
        for change in (b, {**a, "y": [1, {"z": (2.5, "s")}]}, {**a, "b": False}, {**a, "c": 1}, {"x": a["x"].double(), "y": a["y"], "b": True}):
            self.assertNotEqual(F.deep_digest(change), ref)

    def test_downstream_jobs_order(self):
        jobs = RUN.downstream_jobs()
        self.assertEqual((len(RUN.pretrain_jobs()), len(jobs), len(set(jobs))), (48, 900, 900))
        self.assertEqual([j[4] for j in jobs], [0] * 300 + [1] * 300 + [2] * 300)


ORIGINAL_RULE = F.holdout_rule


if __name__ == "__main__":
    unittest.main()
