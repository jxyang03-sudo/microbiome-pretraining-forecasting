import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

from benchmarks.hmp2_pretrain_v1.data import genus_of
from submission.feature_map_v1 import feature_map_v1 as T


def person(*segments):
    """segments: lists of visits (lists of values)."""
    return NS(segments={f"s{i}": (np.arange(len(v)), np.array(v, float)) for i, v in enumerate(segments)})


def det_of(n, sets, width):
    """(n x width) bool table: column j detected in the people of sets[j]."""
    d = np.zeros((n, width), bool)
    for j, who in enumerate(sets):
        d[list(who), j] = True
    return d


def assign(*cols, width):
    M = np.zeros((len(cols), width))
    for j, c in enumerate(cols):
        M[j, c] = 1.0
    return M


# HMP2-like: A|s1 common; B|s2, B|s3 rare, pooled genus B reaches 10%; C|s4 rare, pool C below; F|s5 forced
FEATURES = ["g__A|s__1", "g__B|s__2", "g__B|s__3", "g__C|s__4", "g__F|s__5"]
NAMES = ["g__A|s__1", "g__B" + T.AGG, T.RESIDUAL]
M = assign(0, 1, 1, 2, 2, width=3)
FORCED = {"g__F|s__5"}
SMALL = {"HMP2": {"inputs": 5, "width": 3, "n_train": 20,
                  "types": {"species": 1, T.POOL_TYPE: 1, "residual": 1}}}


def people20():
    out = []
    for i in range(20):
        v = [1.0 if i < 5 else 0.0, 1.0 if i == 0 else 0.0, 1.0 if i == 1 else 0.0, 0.0, 1.0]
        z = [0.0] * 5
        out.append(person([z, v]) if i % 2 else person([v], [z]))     # detection in another visit or segment
    return out


class TestRows(unittest.TestCase):
    def test_detection_once_per_person(self):
        d = T.detection(people20())
        self.assertEqual(d.dtype, bool)
        self.assertEqual(d.sum(0).tolist(), [5, 1, 1, 0, 20])
        twice = T.detection([person([[1.0], [1.0]], [[1.0]])])         # repeated visits and a second segment
        self.assertEqual(twice.sum(0).tolist(), [1])

    def test_rows_hmp2(self):
        rows = T.rows_for("HMP2", FEATURES, NAMES, M, T.detection(people20()), FORCED, genus_of)
        R = T.REASONS
        self.assertEqual([r["assignment_reason"] for r in rows],
                         [R["kept"], R["pooled"], R["pooled"], R["rare_HMP2"], R["forced"]])
        self.assertEqual([r["feature_index"] for r in rows], [1, 2, 2, 3, 3])
        self.assertEqual(rows[1]["prevalence_input"], "0.0500")
        self.assertEqual(rows[1]["prevalence_feature"], "0.1000")
        self.assertEqual((rows[1]["input_meets_threshold"], rows[1]["feature_meets_threshold"]), ("no", "yes"))
        self.assertEqual((rows[3]["n_detected_input"], rows[3]["prevalence_input"]), (0, "0.0000"))
        self.assertEqual(rows[4]["n_detected_feature"], 20)
        self.assertEqual(list(rows[0]), T.FIELDS)

    def test_union_not_sum(self):
        feats, names = ["g__B|s__2", "g__B|s__3", "g__F|s__5"], ["g__B" + T.AGG, T.RESIDUAL]
        d = det_of(30, [{0, 1}, {1, 2}, set(range(30))], 3)            # 2/30 each, union 3/30 = 10%
        rows = T.rows_for("HMP2", feats, names, assign(0, 0, 1, width=2), d, {"g__F|s__5"}, genus_of)
        self.assertEqual(rows[0]["n_detected_feature"], 3)              # not 4
        d = det_of(30, [{0, 1}, {0, 1}, set(range(30))], 3)            # union 2/30: below the threshold
        with self.assertRaises(SystemExit):
            T.rows_for("HMP2", feats, names, assign(0, 0, 1, width=2), d, {"g__F|s__5"}, genus_of)
        rows = T.rows_for("HMP2", feats, [T.RESIDUAL], assign(0, 0, 0, width=1), d, {"g__F|s__5"}, genus_of)
        self.assertEqual(rows[0]["assignment_reason"], T.REASONS["rare_HMP2"])

    def test_common_species_does_not_lift_its_genus_pool(self):
        feats = ["g__B|s__1", "g__B|s__2", "g__B|s__3"]
        d = det_of(30, [set(range(10)), {0}, {11}], 3)                 # rare pool {0, 11}: 2/30
        ok = T.rows_for("HMP2", feats, ["g__B|s__1", T.RESIDUAL], assign(0, 1, 1, width=2), d, set(), genus_of)
        self.assertEqual([r["assignment_reason"] for r in ok][1:], [T.REASONS["rare_HMP2"]] * 2)
        with self.assertRaises(SystemExit):
            T.rows_for("HMP2", feats, ["g__B|s__1", "g__B" + T.AGG, T.RESIDUAL], assign(0, 1, 1, width=3), d,
                       set(), genus_of)

    def test_missing_genus_uses_the_real_fallback(self):
        feats = ["k__Bacteria|s__x", "k__Bacteria|s__y", "g__|s__z"]
        self.assertEqual((genus_of(feats[0]), genus_of(feats[2])), ("g__unknown", "g__"))
        d = det_of(20, [{0}, {1}, set()], 3)
        rows = T.rows_for("HMP2", feats, ["g__unknown" + T.AGG, T.RESIDUAL], assign(0, 0, 1, width=2), d, set(),
                          genus_of)
        self.assertEqual([r["feature_name"] for r in rows], ["g__unknown" + T.AGG] * 2 + [T.RESIDUAL])

    def test_msk(self):
        feats = ["g__A", "g__B", "g__gut metagenome", "g__unclassified"]
        forced = {"g__gut metagenome", "g__unclassified"}
        d = det_of(20, [{0, 1}, {2}, {3, 4}, set(range(20))], 4)
        rows = T.rows_for("MSK", feats, ["g__A", T.RESIDUAL], assign(0, 1, 1, 1, width=2), d, forced, genus_of)
        R = T.REASONS
        self.assertEqual([r["assignment_reason"] for r in rows], [R["kept"], R["rare_MSK"], R["forced"], R["forced"]])
        self.assertEqual({r["feature_type"] for r in rows}, {"genus", "residual"})
        with self.assertRaises(SystemExit):                             # a forced label kept on its own
            T.rows_for("MSK", feats, ["g__A", "g__unclassified", T.RESIDUAL], assign(0, 2, 2, 1, width=3), d,
                       forced, genus_of)

    def test_threshold_boundaries(self):
        feats, forced = ["g__A|s__1", "g__F|s__5"], {"g__F|s__5"}
        kept, residual = (["g__A|s__1", T.RESIDUAL], assign(0, 1, width=2)), ([T.RESIDUAL], assign(0, 0, width=1))
        for n, below, at in ((1536, 153, 154), (792, 79, 80), (20, 1, 2)):
            for k, right, wrong in ((at, kept, residual), (below, residual, kept)):
                d = det_of(n, [set(range(k)), set(range(n))], 2)
                T.rows_for("HMP2", feats, right[0], right[1], d, forced, genus_of)
                with self.assertRaises(SystemExit):
                    T.rows_for("HMP2", feats, wrong[0], wrong[1], d, forced, genus_of)

    def test_bad_inputs(self):
        for bad in (np.array([[0.5, 0.5]]), np.array([[0.0, 0.0]]), np.array([[1.0, 1.0]]), np.ones((1, 1, 1))):
            with self.assertRaises(SystemExit):
                T.column_of(bad)
        d = T.detection(people20())
        for feats, mat, table in ((FEATURES[:4], M[:4], d),            # an input missing from the table
                                  (FEATURES, M, d.astype(float)),       # not a boolean table
                                  (FEATURES, M, d[:0])):                # no people
            with self.assertRaises(SystemExit):
                T.rows_for("HMP2", feats, NAMES, mat, table, FORCED, genus_of)


class TestSummaryAndExport(unittest.TestCase):
    def rows(self):
        return T.rows_for("HMP2", FEATURES, NAMES, M, T.detection(people20()), FORCED, genus_of)

    def test_summary_gates(self):
        rows = self.rows()
        self.assertEqual(T.summarize("HMP2", rows, NAMES, SMALL)["inputs"], 5)
        with self.assertRaises(SystemExit):
            T.summarize("HMP2", rows, NAMES)                            # 3 features and 5 inputs, not 261 and 1,674
        with self.assertRaises(SystemExit):
            T.summarize("HMP2", rows[:-1], NAMES, SMALL)                # incomplete
        with self.assertRaises(SystemExit):
            T.summarize("HMP2", rows[1:] + rows[:1], NAMES, SMALL)      # misordered
        dup = [dict(r) for r in rows]
        dup[1]["input_name"] = dup[0]["input_name"]
        with self.assertRaises(SystemExit):
            T.summarize("HMP2", dup, NAMES, SMALL)
        with self.assertRaises(SystemExit):
            T.summarize("HMP2", [dict(r, feature_index=1) for r in rows], NAMES, SMALL)
        with self.assertRaises(SystemExit):                             # a model column without any input
            T.summarize("HMP2", rows, NAMES[:2] + ["g__X" + T.AGG, T.RESIDUAL], SMALL)

    def fixtures(self):
        people = people20()
        pool = {f"PERSON_SENTINEL_{i:02d}": p for i, p in enumerate(people)}
        cohort = NS(pool=pool, train=set(pool), features=FEATURES, force_other=frozenset(FORCED))
        space = NS(names=list(NAMES), M=M.copy(), n_people=20, digest=lambda: "D")
        refit = NS(names=list(NAMES), M=M.copy())
        return cohort, space, refit

    def test_export_cohort_gates(self):
        cohort, space, refit = self.fixtures()
        rows, s = T.export_cohort("HMP2", cohort, space, ["D", "D"], refit, genus_of, SMALL)
        self.assertEqual((len(rows), s["transform_digest"]), (5, "D"))
        for change in ("audit", "names", "M", "people"):
            c, sp, rf = self.fixtures()
            audits = ["D", "E"] if change == "audit" else ["D", "D"]
            if change == "names":
                rf.names = list(reversed(rf.names))
            if change == "M":
                rf.M = assign(0, 1, 2, 2, 2, width=3)
            if change == "people":
                sp.n_people = 19
            with self.assertRaises(SystemExit):
                T.export_cohort("HMP2", c, sp, audits, rf, genus_of, SMALL)

    def test_write_outputs(self):
        cohort, space, refit = self.fixtures()
        rows, s = T.export_cohort("HMP2", cohort, space, ["D", "D"], refit, genus_of, SMALL)
        with tempfile.TemporaryDirectory() as tmp:
            final = T.write_outputs(tmp, rows, {"cohorts": {"HMP2": s}})
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [T.RESULT])
            text = (final / T.CSV_NAME).read_text(encoding="utf-8") + (final / T.JSON_NAME).read_text(encoding="utf-8")
            self.assertNotIn("PERSON_SENTINEL", text)
            with open(final / T.CSV_NAME, encoding="utf-8", newline="") as f:
                back = list(csv.DictReader(f))
            self.assertEqual(list(back[0]), T.FIELDS)
            self.assertEqual(back[0]["n_detected_input"], "5")
            self.assertEqual(json.loads((final / T.JSON_NAME).read_text(encoding="utf-8"))["cohorts"]["HMP2"]["inputs"], 5)
            before = {p.name: p.read_bytes() for p in final.iterdir()}
            with self.assertRaises(SystemExit):
                T.write_outputs(tmp, rows, {"cohorts": {"HMP2": s}})
            self.assertEqual({p.name: p.read_bytes() for p in final.iterdir()}, before)
        with tempfile.TemporaryDirectory() as tmp:                      # inconsistent summary: nothing published
            with self.assertRaises(SystemExit):
                T.write_outputs(tmp, rows, {"cohorts": {"HMP2": dict(s, inputs=4)}})
            self.assertFalse((Path(tmp) / T.RESULT).exists())
            self.assertEqual(len([p for p in Path(tmp).iterdir() if p.name.startswith(".staging_")]), 1)

if __name__ == "__main__":
    unittest.main()
