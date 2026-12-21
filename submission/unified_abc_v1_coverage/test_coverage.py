"""Tests of the C coverage diagnosis. Synthetic data only."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import numpy as np  # noqa: E402

from submission.unified_abc_v1 import common as C  # noqa: E402
from submission.unified_abc_v1_posthoc import posthoc as P  # noqa: E402
from . import coverage as V  # noqa: E402

synthetic, tasks, CO, K, stats, DS, M = (C.module(x) for x in ("synthetic", "tasks", "cohorts", "core", "stats", "downstream",
                                                                 "models"))
TOTAL = 12


def world(seed=1):
    out = {}
    for params in (CO.HMP2, CO.MSK):
        co = synthetic.make(params, seed=seed)
        out[params.name] = co, synthetic.encoded(co)[0]
    return out


class Geometry(unittest.TestCase):
    def test_distances_equal_brute_force(self):
        rng = np.random.default_rng(0)
        Q, X = rng.normal(size=(5, 4)), rng.normal(size=(7, 4))
        want = np.sqrt(((Q[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        np.testing.assert_allclose(V.distances(Q, X), want, atol=1e-10)

    def test_near_duplicates_with_large_common_components(self):
        rng = np.random.default_rng(2)
        X = 1e3 + rng.normal(size=(6, 50))
        Q = X[:2] + 1e-6 * rng.normal(size=(2, 50))
        want = np.linalg.norm(Q[:, None, :] - X[None, :, :], axis=-1)
        got = V.distances(Q, X, elements=50)                     # also exercises the chunking
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=0)
        self.assertEqual(int(np.argmin(got[0])), 0)

    def test_four_visits_of_one_person_are_one_neighbour(self):
        # person a holds the four nearest visits; b..f follow at 10..14
        dist = np.array([[1, 2, 3, 4, 10, 11, 12, 13, 14]], float)
        owners = np.array(["a", "a", "a", "a", "b", "c", "d", "e", "f"])
        near = V.nearest(dist, owners)
        self.assertEqual(near["visit_1"][0], 1)
        self.assertAlmostEqual(near["visit_5"][0], (1 + 2 + 3 + 4 + 10) / 5)
        self.assertAlmostEqual(near["people_5"][0], (1 + 10 + 11 + 12 + 13) / 5)

    def test_owner_order_does_not_matter(self):
        rng = np.random.default_rng(1)
        dist = rng.random((3, 12))
        owners = np.array(list("abcdefabcdef"))
        perm = rng.permutation(12)
        a, b = V.nearest(dist, owners), V.nearest(dist[:, perm], owners[perm])
        for m in V.MEASURES:
            np.testing.assert_allclose(a[m], b[m])

    def test_fewer_than_five_people_are_refused(self):
        with self.assertRaises(ValueError):
            V.nearest(np.ones((1, 8)), np.array(list("aabbccdd")))

    def test_diversity_by_hand(self):
        # a: (0,0), (0,1); b: (3,0); c: (3,4)
        X = np.array([[0, 0], [0, 1], [3, 0], [3, 4]], float)
        d = V.diversity(X, np.array(["a", "a", "b", "c"]))
        pairs = {"a-a": 1.0, "a0-b": 3.0, "a0-c": 5.0, "a1-b": np.sqrt(10), "a1-c": np.sqrt(18), "b-c": 4.0}
        self.assertAlmostEqual(d["pairwise_all"], np.mean(list(pairs.values())))
        self.assertAlmostEqual(d["pairwise_different_people"], np.mean([v for k, v in pairs.items() if k != "a-a"]))
        self.assertAlmostEqual(d["pairwise_same_person"], 1.0)
        self.assertEqual(d["same_person_pairs"], 1)
        self.assertAlmostEqual(d["nearest_other_person_median"], np.median([3.0, np.sqrt(10), 3.0, 4.0]))
        single = V.diversity(X, np.array(list("abcd")))
        self.assertIsNone(single["pairwise_same_person"])
        self.assertEqual(single["pairwise_all"], single["pairwise_different_people"])


class Inputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.world = world()
        cls.cohorts = {k: v[0] for k, v in cls.world.items()}
        cls.spaces = {k: v[1] for k, v in cls.world.items()}
        cls.summary = V.inputs_summary(cls.cohorts, cls.spaces, total=TOTAL)

    def test_patients_are_the_evaluated_roster(self):
        for name, co in self.cohorts.items():
            want = set()
            for f in range(5):
                want |= set(co.roster(0, f)[2])
            hist = V.evaluated(co)
            self.assertEqual(set(hist), want)
            self.assertEqual(set(hist), set(P.schedule(co)))
            self.assertEqual(self.summary["cohorts"][name]["evaluated_patients"], len(want))

    def test_a_smaller_roster_changes_the_denominator(self):
        co = copy.deepcopy(self.cohorts["HMP2"])
        drop = sorted(V.evaluated(co))[0]
        (sid, (days, x)), = co.down[drop].segments.items()
        keep = co.target_index(np.asarray(days).astype(int))
        co.down[drop].segments = {sid: (days[keep], x[keep])}          # no history visit left: not evaluated
        self.assertNotIn(drop, V.evaluated(co))
        s = V.inputs_summary({"HMP2": co}, {"HMP2": self.spaces["HMP2"]}, total=TOTAL)
        self.assertEqual(s["cohorts"]["HMP2"]["evaluated_patients"], self.summary["cohorts"]["HMP2"]["evaluated_patients"] - 1)

    def test_every_arm_has_the_budget_and_each_seed_its_own_lists(self):
        for name in self.cohorts:
            seeds = self.summary["cohorts"][name]["seeds"]
            self.assertEqual([s["sampling_seed"] for s in seeds], list(K.SEEDS))
            for s in seeds:
                comp = s["composition"]
                self.assertEqual(comp["linked"], {**comp["linked"], "people": TOTAL, "visits": 4 * TOTAL})
                self.assertEqual((comp["single"]["people"], comp["single"]["visits"]), (4 * TOTAL, 4 * TOTAL))
            self.assertNotEqual(seeds[0]["composition"], seeds[1]["composition"])

    def test_visits_per_source_and_week_are_checked(self):
        for name, co in self.cohorts.items():
            for s in self.summary["cohorts"][name]["seeds"]:
                sw = s["composition"]["visits_by_source_and_week"]
                self.assertTrue(sw["matched"])
                self.assertEqual(sum(c[2] for c in sw["cells"]), 4 * TOTAL)
        co, space = self.world["MSK"]
        lists, _ = tasks.c_lists(co, co.train, total=TOTAL)
        rows = V.arm_rows(co, lists[K.SEEDS[0]])
        x, owners, days = rows["single"]
        # same total, but one single visit moves to a person of the other source
        src = co.pool[owners[0]].source
        other = next(k for k in sorted(co.train) if co.pool[k].source != src and k not in set(owners.tolist()))
        d, comp = co.pool[other].segments[co.pool[other].longest()]
        moved = owners.copy().astype(object)
        moved[0] = other
        bad = {**rows, "single": (np.vstack([comp[:1], x[1:]]), moved, np.concatenate([d[:1], days[1:]]))}
        self.assertEqual(len(bad["single"][0]), len(rows["single"][0]))
        with self.assertRaises(ValueError):
            V.source_week(co, bad)
        # same total and source, but one visit moves to another week
        shifted = days.copy()
        shifted[0] += 21
        with self.assertRaises(ValueError):
            V.source_week(co, {**rows, "single": (x, owners, shifted)})

    def test_diversity_seed_mean(self):
        for name in self.cohorts:
            entry = self.summary["cohorts"][name]
            for kind in V.SPACES:
                for a in V.ARMS:
                    m = entry["diversity_seed_mean"][kind][a]
                    per = [s["diversity"][kind][a] for s in entry["seeds"]]
                    for k, v in m.items():
                        if a == "single" and k == "pairwise_same_person":
                            self.assertIsNone(v)
                        else:
                            self.assertAlmostEqual(v, float(np.mean([e[k] for e in per])))

    def test_the_whole_pool_is_never_farther(self):
        for name in self.cohorts:
            for s in self.summary["cohorts"][name]["seeds"]:
                for kind in V.SPACES:
                    for m in V.MEASURES:
                        c = s["coverage"][kind][m]
                        for a in V.ARMS:
                            self.assertLessEqual(c["pool"]["mean"], c[a]["mean"] + 1e-12)

    def test_paired_difference_by_hand(self):
        co, space = self.world["MSK"]
        hist, lists, cov = V.coverage_by_seed(co, space, TOTAL)
        rows = V.arm_rows(co, lists[K.SEEDS[1]])
        p = sorted(hist)[3]
        for a in V.ARMS:
            X = V.embed(space, rows[a][0], "standardized")
            d = V.distances(V.embed(space, hist[p], "standardized"), X)
            self.assertAlmostEqual(cov[1]["standardized"][a]["visit_1"][p], float(d.min(1).mean()))
        ids = sorted(hist)
        delta = [cov[1]["standardized"]["linked"]["visit_1"][q] - cov[1]["standardized"]["single"]["visit_1"][q] for q in ids]
        got = self.summary["cohorts"]["MSK"]["seeds"][1]["coverage"]["standardized"]["visit_1"]["linked_minus_single"]
        self.assertAlmostEqual(got["mean"], float(np.mean(delta)))
        self.assertAlmostEqual(got["share_linked_closer"], float(np.mean(np.array(delta) < 0)))

    def test_targets_and_future_visits_are_not_read(self):
        cohorts = copy.deepcopy(self.cohorts)
        for co in cohorts.values():
            for p in co.down.values():
                (sid, (days, x)), = p.segments.items()
                t = co.target_index(np.asarray(days).astype(int))
                x = x.copy()
                x[t] = x[t][:, ::-1]
                p.segments = {sid: (days, x)}
        self.assertEqual(V.inputs_summary(cohorts, self.spaces, total=TOTAL), self.summary)

    def test_a_downstream_patient_in_the_pretraining_data_is_refused(self):
        co = copy.deepcopy(self.cohorts["MSK"])
        p = sorted(V.evaluated(co))[0]
        co.pool[p] = co.down[p]
        with self.assertRaises(ValueError):
            V.check_disjoint(co, V.evaluated(co), {0: ({p: ("x", (0, 1, 2, 3))}, {})})
        with self.assertRaises(ValueError):
            V.check_disjoint(co, {**V.evaluated(co), "stranger": np.zeros((1, 3))}, {0: ({}, {})})

    def test_no_patient_identifier_and_reproducible(self):
        text = json.dumps(self.summary)
        for co in self.cohorts.values():
            for p in (*co.down, *co.pool):
                self.assertNotIn(f'"{p}"', text)
        self.assertEqual(V.inputs_summary(self.cohorts, self.spaces, total=TOTAL), self.summary)


class FakeResults:
    def __init__(self):
        self.arm, self.scratch = {}, {}


def fake_results(cohorts, spaces, effect):
    """C differences that follow the coverage difference of the main measure (effect > 0: positive association)."""
    res = FakeResults()
    for name, co in cohorts.items():
        hist, _, cov = V.coverage_by_seed(co, spaces[name], TOTAL)
        for model in M.MODELS:
            for level in DS.SENSITIVITY_LEVELS:
                lk, sg = {}, {}
                for p in hist:
                    lk[p], sg[p] = {}, {}
                    for r in range(3):
                        for s in range(3):
                            x = cov[s]["standardized"]["linked"]["visit_1"][p] - cov[s]["standardized"]["single"]["visit_1"][p]
                            sg[p][r, s] = 5.0 + r
                            lk[p][r, s] = 5.0 + r + effect * x
                res.arm[name, model, "C.linked", level] = lk
                res.arm[name, model, "C.single", level] = sg
                res.scratch[name, model, level] = sg
    return res


class Errors(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        w = world(seed=2)
        cls.cohorts = {"MSK": w["MSK"][0]}
        cls.spaces = {"MSK": w["MSK"][1]}

    def test_positive_spearman_when_closer_linked_means_lower_error(self):
        res = fake_results(self.cohorts, self.spaces, effect=1.0)
        out = V.errors_summary(self.cohorts, self.spaces, res, total=TOTAL)
        cell = out["cohorts"]["MSK"]["models"][M.MODELS[0]]["8"]["standardized"]["visit_1"]
        self.assertEqual(cell["spearman_by_seed"], [1.0, 1.0, 1.0])
        self.assertEqual(cell["spearman_mean"], 1.0)
        res = fake_results(self.cohorts, self.spaces, effect=-1.0)
        cell = V.errors_summary(self.cohorts, self.spaces, res, total=TOTAL)["cohorts"]["MSK"]["models"][M.MODELS[0]]["8"]
        self.assertEqual(cell["standardized"]["visit_1"]["spearman_mean"], -1.0)

    def test_pairing_within_patient_and_seed(self):
        """Shuffling the error differences between seeds of a patient breaks the perfect association."""
        res = fake_results(self.cohorts, self.spaces, effect=1.0)
        for key, rows in res.arm.items():
            if key[2] == "C.linked":
                for p, v in rows.items():
                    rows[p] = {(r, s): v[r, (s + 1) % 3] for r, s in v}
        cell = V.errors_summary(self.cohorts, self.spaces, res, total=TOTAL)["cohorts"]["MSK"]["models"][M.MODELS[0]]["8"]
        self.assertLess(cell["standardized"]["visit_1"]["spearman_mean"], 1.0)

    def test_other_patients_or_missing_repeats_are_refused(self):
        res = fake_results(self.cohorts, self.spaces, effect=1.0)
        key = ("MSK", M.MODELS[0], "C.linked", 8)
        p = sorted(res.arm[key])[0]
        bad = copy.deepcopy(res)
        for k in bad.arm:
            bad.arm[k].pop(p)
        with self.assertRaises(ValueError):
            V.errors_summary(self.cohorts, self.spaces, bad, total=TOTAL)
        bad = copy.deepcopy(res)
        for k in bad.arm:
            bad.arm[k][p].pop((2, 1))
        with self.assertRaises(ValueError):
            V.errors_summary(self.cohorts, self.spaces, bad, total=TOTAL)

    def test_association_ties_constants_and_resampling(self):
        ids = [f"p{i}" for i in range(30)]
        x = {s: {p: float(i // 10) for i, p in enumerate(ids)} for s in range(3)}       # three tied groups
        y = {s: {p: float(i) for i, p in enumerate(ids)} for s in range(3)}
        out = V.association(x, y, ids, np.random.default_rng(0))
        for t in out["tertiles_by_seed"]:
            self.assertEqual([g["patients"] for g in t["groups"]], [10, 10, 10])
            self.assertEqual([g["mean_error_difference"] for g in t["groups"]], [4.5, 14.5, 24.5])
            self.assertEqual([g["coverage_range"] for g in t["groups"]], [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])
            self.assertEqual(t["cut_points"], [0.0, 1.0])
        const = {s: {p: 1.0 for p in ids} for s in range(3)}
        out = V.association(const, y, ids, np.random.default_rng(0))
        self.assertIsNone(out["spearman_mean"])
        self.assertIsNone(out["spearman_mean_ci95"])
        self.assertEqual(out["undefined_draws"], V.BOOT)
        self.assertEqual([g["patients"] for g in out["tertiles_by_seed"][0]["groups"]], [30, 0, 0])
        self.assertIsNone(out["tertiles_by_seed"][0]["groups"][1]["mean_error_difference"])
        self.assertIsNone(out["tertiles_by_seed"][0]["groups"][1]["coverage_range"])
        a = V.association(x, y, ids, np.random.default_rng(5))
        b = V.association(x, y, ids, np.random.default_rng(5))
        self.assertEqual(a, b)


class Run(unittest.TestCase):
    def test_output_rules(self):
        w = world(seed=3)

        class Ctx:
            def __init__(self, root):
                self.cohort = {k: v[0] for k, v in w.items()}
                self.space = {k: v[1] for k, v in w.items()}
        orig = V.inputs_summary
        V.inputs_summary = lambda c, s: orig(c, s, total=TOTAL)
        try:
            with tempfile.TemporaryDirectory() as d:
                root, out = Path(d) / "run", Path(d) / "out" / "coverage_inputs.json"
                root.mkdir()
                V.run("inputs", root, out, context_class=Ctx)
                self.assertTrue(out.exists())
                with self.assertRaises(FileExistsError):
                    V.run("inputs", root, out, context_class=Ctx)
                with self.assertRaises(ValueError):
                    V.run("inputs", root, root / "x.json", context_class=Ctx)
        finally:
            V.inputs_summary = orig


if __name__ == "__main__":
    unittest.main()
