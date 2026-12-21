import unittest
from types import SimpleNamespace as NS

import numpy as np

from submission.corpus_table_v2 import corpus_table_v2 as T


def person(source, days):
    return NS(source=source, segments={"a": (np.array(days), None)})


class TestCorpusTableV2(unittest.TestCase):
    def test_label(self):
        self.assertEqual(T.label(["control", "", "IBD", "control", "NA"]), "IBD; control")
        self.assertEqual(T.label(["", None]), T.NOT_RECORDED)

    def test_cmd_samples_filters(self):
        meta = [dict(study_name="S", sample_id=s, subject_id=u, body_site=b, days_from_first_collection=d,
                     study_condition="control", age_category="adult")
                for s, u, b, d in [("1", "u", "stool", "0"), ("2", "u", "stool", "0"), ("3", "u", "oral", "5"),
                                   ("4", "u", "stool", ""), ("5", "u", "stool", "7"), ("6", "u", "stool", "9")]]
        out = T.cmd_samples(meta, {"S": (["1", "2", "3", "4", "5", "6", "7"], [1, 1, 1, 1, 1, 0, 1])})
        self.assertEqual([d for d, _, _ in out["S|u"]], [0.0, 0.0, 7.0])   # oral, undated, zero-mass, unknown dropped

    def test_hmp2_rows_and_gate(self):
        c = NS(pool={"S|u": person("S", [0, 7]), "S|v": person("S", [0, 3])}, val={"S|v"})
        s = {"S|u": [(0.0, "control", "adult"), (0.0, "control", "adult"), (7.0, "IBD", "adult")],
             "S|v": [(0.0, "control", "child"), (3.0, "control", "child")]}
        r = T.hmp2_rows(c, s)["S"]
        self.assertEqual((r["participants"], r["sampling_days"], r["samples"]), (2, 4, 5))
        self.assertEqual(r["study_condition"], {"IBD; control": 1, "control": 1})
        self.assertEqual(r["age_category"], {"adult": 1, "child": 1})
        s["S|v"] = s["S|v"][:1]
        with self.assertRaises(SystemExit):
            T.hmp2_rows(c, s)

    def test_msk_counter_and_rows(self):
        dates = {"a": ("p", -3), "b": ("p", -3), "c": ("p", 5), "d": ("q", 1), "e": ("q", 2)}
        counts = {"a": {"g": 2}, "b": {"g": 1}, "c": {"g": 4}, "d": {"g": 1}, "e": {"g": 0}}
        s = T.msk_counter(dates, counts)
        self.assertEqual(sorted(s["MSK|p"]), [-3, -3, 5])
        self.assertEqual(s["MSK|q"], [1])
        c = NS(pool={"MSK|p": person("dev", [-3, 5])}, val=set(), down={"MSK|q": person("downstream", [1])})
        m = T.msk_rows(c, s)
        self.assertEqual(m["training"], {"participants": 1, "sampling_days": 2, "samples": 3})
        self.assertEqual(m["forecasting"], {"participants": 1, "sampling_days": 1, "samples": 1})
        c.down["MSK|q"] = person("downstream", [1, 2])
        with self.assertRaises(SystemExit):
            T.msk_rows(c, s)

    def test_check_refuses_other_counts(self):
        h = {"S": {"participants": 1, "sampling_days": 2}}
        m = {g: {"participants": 1} for g in ("training", "validation", "forecasting")}
        with self.assertRaises(SystemExit):
            T.check(h, m, 1, 0)


if __name__ == "__main__":
    unittest.main()
