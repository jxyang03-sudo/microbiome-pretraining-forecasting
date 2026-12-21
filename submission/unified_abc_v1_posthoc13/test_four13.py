"""Synthetic tests of four13: python -B -m unittest submission.unified_abc_v1_posthoc13.test_four13"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import zlib
from unittest import mock

import numpy as np

from submission.unified_abc_v1_detection import decompose as D
from submission.unified_abc_v1_posthoc6 import paired6 as P6
from submission.unified_abc_v1_posthoc9 import b_context as BC
from submission.unified_abc_v1_posthoc11 import c_frozen as CF
from submission.unified_abc_v1_posthoc13 import four13 as F

COHORT, MODEL = "MSK", "TPG"
LEVELS = F.LEVELS[COHORT]
PEOPLE, ROWS, WIDTH = 4, 2, 3
SHIFT = {"Scratch": 0.0, "Ah15": -0.20, "As15": -0.10, "P2p": -0.15, "P1h15": -0.05, "linked": -0.12, "single": -0.08}
TAG_ARM = {t: a for x in F.LINES.values() for a, t in x["arms"].items()} | {"Scratch": "Scratch"}
ROOTS = {"frozen": "frozen", "A": "a_root", "B": "b_root"}


def truth_of(f, j):
    rng = np.random.default_rng(100 * f + j)
    return rng.normal(size=(ROWS, WIDTH))


PATTERNS = ([0, 0, 0, 0, 1, 3], [0, 0, 3, 3, 3, 2], [3, 3, 3, 3, 3, 0], [0, 1, 2, 3, 3, 3])     # unequal, class 1 rare


def code_pattern(j):
    return np.array(PATTERNS[j]).reshape(ROWS, WIDTH)


def prediction(tag, level, f, j, r, s):
    """Truth plus an error that depends on the arm, the level, the patient and the class of the cell."""
    arm = TAG_ARM.get(tag, tag.replace(".own", ""))
    scale = 1.0 + SHIFT.get(arm, -0.1) - 0.002 * int(level)
    rng = np.random.default_rng(zlib.crc32(repr((tag, level, f, j, r, s)).encode()))
    return truth_of(f, j) + scale * (0.5 + 0.2 * code_pattern(j)) * (1 + 0.1 * rng.normal(size=(ROWS, WIDTH)))


class FakeRuns:
    """Stands in for four13.load: folder -> (errors by tag and level, audit, fixed arrays, predictions, raw)."""

    def __init__(self):
        self.changes = {}

    def __call__(self, folder):
        name = Path(folder).name
        parts = name.split("_")
        c, m, r, f, s = parts[0], parts[1], int(parts[2][1:]), int(parts[3][1:]), int(parts[-1])
        kind = "_".join(parts[4:])
        people = [f"{f}{x}" for x in "abcd"]
        owner = np.repeat(np.arange(PEOPLE), ROWS)
        truth = np.concatenate([truth_of(f, j) for j in range(PEOPLE)])
        fixed = {"truth_clr": truth, "row_person": owner, "people": np.array(people)}
        audit = {"cohort": c, "model": m, "r": r, "f": f, "fingerprint": "x", "transform": "t", "targets": "g",
                 "n_test": PEOPLE, "n_train": 10, "n_val": 2, "evaluated": True}
        full = [str(v) for v in F.LEVELS[c]]
        if kind.startswith("scratch"):
            audit["kind"], tags = kind, {"Scratch": full}
        elif kind.startswith("main_C"):
            audit["kind"], tags = kind, CF.tag_levels(c)
        else:
            arm = "_".join(parts[4:-1])
            tag = F.LINES["A" if Path(folder).parent.name == "a_root" else "B"]["arms"][arm]
            audit.update(arm=arm, tag=tag)
            tags = {tag: full}
        preds = {f"pred|{t}|{lv}": np.concatenate([prediction(t, lv, f, j, r, s) for j in range(PEOPLE)])
                 for t, lvs in tags.items() for lv in lvs}
        res = {}
        for key, pred in preds.items():
            _, t, lv = key.split("|")
            row = ((pred - truth) ** 2).mean(1)
            res.setdefault(t, {})[lv] = {p: float(row[owner == i].mean()) for i, p in enumerate(people)}
        out = (res, audit, fixed, preds, None)
        fn = self.changes.get((kind, r, f, s))
        return fn(*out) if fn else out


def fake_codes(cohort, r, f, fixed, raw):
    return np.concatenate([code_pattern(j) for j in range(PEOPLE)])


def read_fake(runs=None, codes=fake_codes, cohort=COHORT, model=MODEL):
    return F.read_setting(cohort, model, ROOTS, runs or FakeRuns(), codes, P6.SAME_AUDIT, P6.check_pair, CF.check_pair,
                          CF.tag_levels)


def independent_rows(store, levels, boot, seed=F.SEED):
    """Main rows of fig_data.py for every line, written out independently of four13.summarise."""
    rng = np.random.default_rng(seed)
    out = {line: {} for line in F.LINES}
    for lv in sorted(levels):
        ids = sorted(store.scalar["Scratch", lv])
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        pm = {a: np.array([np.mean([np.mean([store.scalar[a, lv][p][r, s] for s in range(3)]) for r in range(3)])
                           for p in ids]) for a in SHIFT}
        sc = (pm["Scratch"].mean(), pm["Scratch"][idx].mean(1))
        for line, spec in F.LINES.items():
            out[line][str(lv)] = {"n_test_patients": len(ids),
                                  "macro_mse": {a: [float(pm[a].mean()), *BC.q(pm[a][idx].mean(1))] for a in ("Scratch", *spec["arms"])},
                                  "contrasts": [BC.contrast(a, b, pm[a] - pm[b], idx, sc) for a, b in spec["main"]]}
    return out


class Reader(unittest.TestCase):
    def test_accepts_complete_runs(self):
        store = read_fake()
        self.assertEqual(len(store.scalar["Scratch", 128]), 20)
        self.assertEqual(sorted({a for a, _ in store.vector}), sorted(SHIFT))
        self.assertEqual(len(store.vector["single", 64]["3b"]), 9)
        np.testing.assert_allclose(store.shares["2c"], D.share(code_pattern(2)))

    def test_contributions_recomputed_independently(self):
        store = read_fake()
        f, j, r, s, lv = 3, 1, 2, 1, 32
        err = (prediction("A.P1.Ah15", str(lv), f, j, r, s) - truth_of(f, j)) ** 2
        want = [err[code_pattern(j) == k].sum() / err.size for k in range(4)]
        np.testing.assert_allclose(store.vector["Ah15", lv]["3b"][r, s], want, rtol=1e-12)
        self.assertAlmostEqual(sum(want), store.scalar["Ah15", lv]["3b"][r, s], places=12)

    def _refused(self, key, fn, codes=fake_codes):
        runs = FakeRuns()
        runs.changes[key] = fn
        with self.assertRaises(ValueError):
            read_fake(runs, codes)

    def test_pairing_is_checked(self):
        self._refused(("Ah15_1", 1, 2, 1), lambda res, audit, fixed, preds, raw: (res, dict(audit, transform="u"), fixed, preds, raw))
        self._refused(("P1h15_0", 0, 0, 0), lambda res, audit, fixed, preds, raw: (res, dict(audit, arm="P2p"), fixed, preds, raw))
        self._refused(("main_C_2", 2, 4, 2), lambda res, audit, fixed, preds, raw: (res, dict(audit, kind="main_C_0"), fixed, preds, raw))
        self._refused(("main_C_0", 0, 1, 0),
                      lambda res, audit, fixed, preds, raw: (res, audit, dict(fixed, truth_clr=fixed["truth_clr"] + 1), preds, raw))

    def test_error_must_match_predictions(self):
        def bump(res, audit, fixed, preds, raw):
            res = copy.deepcopy(res)
            res["B.P2.P2p"]["16"]["1a"] *= 1 + 1e-6
            return res, audit, fixed, preds, raw
        self._refused(("P2p_2", 1, 1, 2), bump)

    def test_levels_of_predictions_are_checked(self):
        def drop(res, audit, fixed, preds, raw):
            preds = dict(preds)
            preds.pop("pred|C.single|64")
            return res, audit, fixed, preds, raw
        self._refused(("main_C_1", 0, 3, 1), drop)

    def test_patient_cells_must_agree(self):
        def codes(cohort, r, f, fixed, raw):
            out = fake_codes(cohort, r, f, fixed, raw)
            if (r, f) == (2, 1):
                out = out.copy()
                out[0, 0] = (out[0, 0] + 1) % 4
            return out
        with self.assertRaises(ValueError):
            read_fake(codes=codes)

    def test_codes_must_cover_cells(self):
        with self.assertRaises(ValueError):
            read_fake(codes=lambda *a: fake_codes(*a)[:, :2])


class Summary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = read_fake()
        cls.rows = F.summarise(cls.store, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=300)
        cls.ref = independent_rows(cls.store, LEVELS, boot=300)

    def test_main_rows_match_independent_draws(self):
        for line in F.LINES:
            F.check_main(self.rows[line], self.ref[line], line)

    def test_gate_catches_changes(self):
        for path in (("macro_mse", "Ah15", 2), ("contrasts", 0, "relative_pct_ci95", 0)):
            ref = copy.deepcopy(self.ref["A"])
            cell = ref["64"]
            for k in path[:-1]:
                cell = cell[k]
            cell[path[-1]] += 1e-9
            with self.assertRaises(ValueError):
                F.check_main(self.rows["A"], ref, "A")
        ref = copy.deepcopy(self.ref["C"])
        ref["8"]["contrasts"] = ref["8"]["contrasts"][1:]
        with self.assertRaises(ValueError):
            F.check_main(self.rows["C"], ref, "C")

    def test_checked_v2_format(self):
        """A and B references (checked_v2) record no relative interval; every other field is still compared."""
        for line in "AB":
            ref = copy.deepcopy(self.ref[line])
            for row in ref.values():
                for c in row["contrasts"]:
                    del c["relative_pct_ci95"]
            F.check_main(self.rows[line], ref, line)
            for field, k in (("ci95", 0), ("mean_difference", None), ("share_first_better", None)):
                bad = copy.deepcopy(ref)
                c = bad["16"]["contrasts"][1]
                if k is None:
                    c[field] += 1e-9
                else:
                    c[field][k] += 1e-9
                with self.assertRaises(ValueError):
                    F.check_main(self.rows[line], bad, line)
        ref = copy.deepcopy(self.ref["C"])
        del ref["32"]["contrasts"][0]["relative_pct_ci95"]
        with self.assertRaisesRegex(ValueError, "relative interval"):
            F.check_main(self.rows["C"], ref, "C")

    def test_extra_reference_contrasts_are_ignored(self):
        ref = copy.deepcopy(self.ref["C"])
        ref["64"]["contrasts"].append(dict(ref["64"]["contrasts"][0], first="linked_own", second="single_own"))
        F.check_main(self.rows["C"], ref, "C")

    def test_components_add_up(self):
        for line, rows in self.rows.items():
            for lv, row in rows.items():
                for arm, cls in row["classes"].items():
                    self.assertAlmostEqual(sum(x[0] for x in cls["contribution"]), row["macro_mse"][arm][0], places=10)
                for comp, total in zip(row["components"], row["contrasts"]):
                    self.assertEqual((comp["first"], comp["second"]), (total["first"], total["second"]))
                    self.assertAlmostEqual(sum(x["mean_difference"] for x in comp["by_class"]), total["mean_difference"], places=10)
                    self.assertAlmostEqual(sum(x["relative_pct_of_scratch"] for x in comp["by_class"]),
                                           total["relative_pct_of_scratch"], places=8)

    def test_class_interval_uses_the_shared_draws(self):
        rng = np.random.default_rng(F.SEED)
        ids = sorted(self.store.scalar["Scratch", 8])
        rng.integers(0, len(ids), size=(300, len(ids)))
        idx = rng.integers(0, len(ids), size=(300, len(ids)))                 # level 16, the second level
        x = np.array([D.patient_mean({p: self.store.vector["P2p", 16][p]})[p] for p in ids])
        y = np.array([D.patient_mean({p: self.store.vector["P1h15", 16][p]})[p] for p in ids])
        want = BC.contrast("P2p", "P1h15", (x - y)[:, 3], idx,
                           (np.array([P6.patient_mean(self.store.scalar["Scratch", 16][p]) for p in ids]).mean(),
                            np.array([P6.patient_mean(self.store.scalar["Scratch", 16][p]) for p in ids])[idx].mean(1)))
        got = self.rows["B"]["16"]["components"][0]["by_class"][3]
        for k in ("mean_difference", "ci95", "relative_pct_of_scratch", "relative_pct_ci95", "share_first_better"):
            np.testing.assert_allclose(got[k], want[k], rtol=1e-12)

    def test_within_class_and_shares(self):
        row = self.rows["A"]["32"]
        share = np.array([self.store.shares[p] for p in sorted(self.store.shares)])
        np.testing.assert_allclose(row["cell_share"]["estimate"], share.mean(0), rtol=1e-12)
        self.assertAlmostEqual(sum(row["cell_share"]["estimate"]), 1.0, places=12)
        for k in range(4):
            w = row["classes"]["As15"]["within_class_mse"][k]
            self.assertAlmostEqual(w["estimate"], row["classes"]["As15"]["contribution"][k][0] / share[:, k].mean(), places=12)
        self.assertIs(row["cell_share"], self.rows["C"]["32"]["cell_share"])

    def test_ratio_edge_cases(self):
        idx = np.random.default_rng(0).integers(0, 5, size=(2000, 5))
        self.assertIsNone(F.ratio(np.ones(5), np.zeros(5), idx))
        rare = F.ratio(np.ones(5), np.array([0, 0, 0, 0, 0.2]), idx)
        self.assertIsNone(rare["ci95"])
        self.assertLess(rare["valid_draws"], F.MIN_VALID)
        full = F.ratio(np.arange(1, 6.0), np.full(5, 0.5), idx)
        self.assertEqual(full["valid_draws"], 2000)
        self.assertAlmostEqual(full["estimate"], 6.0)

    def test_patient_mismatch(self):
        store = copy.deepcopy(self.store)
        store.vector["single", 32].pop("0a")
        with self.assertRaises((ValueError, KeyError)):
            F.summarise(store, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=50)

    def test_vector_and_scalar_must_agree(self):
        store = copy.deepcopy(self.store)
        store.vector["Ah15", 8]["1c"][0, 0] = store.vector["Ah15", 8]["1c"][0, 0] * 1.01
        with self.assertRaisesRegex(ValueError, "classes do not add up to the patient mean"):
            F.summarise(store, LEVELS, P6.patient_mean, BC.contrast, BC.q, boot=50)


class CodesCheck(unittest.TestCase):
    class Space:
        names = ["x", "y", "z"]

    def setUp(self):
        self.space = self.Space()
        seen, before = np.array([[1, 0, 1]], bool), np.array([[1, 1, 0]], bool)
        true, past = np.array([[0.5, -1.0, 0.5]]), np.array([[1.0, 0.0, -1.0]])
        self.sheet = ("digest", true, past)
        self.context = mock.Mock(space={"MSK": self.space}, cohort={"MSK": "cohort"})
        self.context.sheet.return_value = self.sheet
        self.detection = ("digest", true.copy(), past.copy(), seen, before)
        self.fixed = {"features": np.array(["x", "y", "z"]), "history_person": np.array([0]), "row_person": np.array([0]),
                      "history_day": np.array([3]), "people": np.array(["p"]),
                      "truth_clr": (true + 5e-5).astype(np.float32), "history_clr": past.astype(np.float32)}

    def codes(self, digest="digest"):
        return F.Codes(self.context, lambda raw: (digest, None))

    def test_classes(self):
        with mock.patch.object(F.D, "detection", return_value=self.detection):
            got = self.codes()("MSK", 0, 0, self.fixed, b"")
        np.testing.assert_array_equal(got, [[3, 2, 1]])

    def test_foreign_targets_or_features(self):
        with mock.patch.object(F.D, "detection", return_value=self.detection):
            with self.assertRaises(ValueError):
                self.codes("other")("MSK", 0, 0, self.fixed, b"")
            with self.assertRaises(ValueError):
                self.codes()("MSK", 0, 0, dict(self.fixed, features=np.array(["x", "z", "y"])), b"")

    def test_archived_abundances_must_match(self):
        """Digest and feature names unchanged; only the archived CLR values differ (a column swap, a shift)."""
        swapped = self.fixed["truth_clr"][:, [1, 0, 2]]
        for change in ({"truth_clr": swapped}, {"history_clr": self.fixed["history_clr"] + 1e-3},
                       {"history_clr": self.fixed["history_clr"][:, [2, 1, 0]]}, {"truth_clr": self.fixed["truth_clr"][:, :2]}):
            with mock.patch.object(F.D, "detection", return_value=self.detection):
                with self.assertRaisesRegex(ValueError, "abundances"):
                    self.codes()("MSK", 0, 0, dict(self.fixed, **change), b"")

    def test_rebuilt_sheet_must_match(self):
        bad = ("digest", np.ones((1, 3)), np.zeros((1, 3)), *self.detection[3:])
        with mock.patch.object(F.D, "detection", return_value=bad):
            with self.assertRaisesRegex(ValueError, "frozen sheet"):
                self.codes()("MSK", 0, 0, self.fixed, b"")


class EndToEnd(unittest.TestCase):
    """Archives -> stores -> summaries -> gates -> exclusive file, for all four settings."""

    @classmethod
    def setUpClass(cls):
        cls.stores = {(c, m): read_fake(cohort=c, model=m) for c in F.COHORTS for m in F.MODELS}
        cls.refs = {(c, m): independent_rows(cls.stores[c, m], F.LEVELS[c], boot=200) for c in F.COHORTS for m in F.MODELS}
        for ref in cls.refs.values():                                   # A and B references in the checked_v2 format
            for line in "AB":
                for row in ref[line].values():
                    for c in row["contrasts"]:
                        del c["relative_pct_ci95"]

    def make(self, refs):
        return lambda: F.build(lambda c, m: self.stores[c, m], lambda line, c, m: refs[c, m][line], P6.patient_mean,
                               BC.contrast, BC.q, {"x": "y"}, boot=200)

    def test_published_once_without_patients(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "four13.json"
            F.produce(out, self.make(self.refs))
            text = out.read_text(encoding="utf-8")
            got = json.loads(text)
            self.assertEqual(sorted(got["settings"]), ["HMP2_M2", "HMP2_TPG", "MSK_M2", "MSK_TPG"])
            self.assertEqual(sorted(got["settings"]["HMP2_TPG"]["lines"]["C"], key=int), [str(v) for v in F.LEVELS["HMP2"]])
            for f in range(5):
                for x in "abcd":
                    self.assertNotIn(f'"{f}{x}"', text)
            with self.assertRaises(FileExistsError):
                F.produce(out, self.make(self.refs))

    def test_failed_gate_publishes_nothing(self):
        refs = copy.deepcopy(self.refs)
        refs["MSK", "TPG"]["C"]["128"]["contrasts"][2]["ci95"][1] += 1e-9            # the last setting checked
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "four13.json"
            with self.assertRaises(ValueError):
                F.produce(out, self.make(refs))
            self.assertEqual(list(Path(d).iterdir()), [])


class Reference(unittest.TestCase):
    def test_c_reference_hash(self):
        with self.assertRaises(ValueError):
            F.read_c_reference(Path(__file__), F.C_SHA256)

    def test_constants(self):
        self.assertEqual((F.BOOT, F.SEED), (CF.BOOT, CF.SEED))
        self.assertEqual(F.LEVELS, CF.LEVELS)
        self.assertEqual(F.LINES["C"]["main"], CF.MAIN)
        self.assertEqual(tuple(D.CLASSES), ("not_detected->not_detected", "not_detected->detected",
                                            "detected->not_detected", "detected->detected"))


if __name__ == "__main__":
    unittest.main()
