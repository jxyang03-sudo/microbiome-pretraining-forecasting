import unittest
from types import SimpleNamespace as NS

import numpy as np

from submission.corpus_table_v1 import corpus_table as T


class TestCorpusTable(unittest.TestCase):
    def test_study_rows(self):
        P = lambda src, days, nb=False: NS(source=src, newborn=nb, segments={"a": (np.arange(days), None)})  # noqa: E731
        c = NS(pool={"x": P("S1", 3, True), "y": P("S1", 2), "z": P("S2", 4)}, val={"y"})
        r = T.study_rows(c)
        self.assertEqual(r["S1"], {"training": 1, "validation": 1, "sampling_days": 5, "newborn": 1})
        self.assertEqual(r["S2"], {"training": 1, "validation": 0, "sampling_days": 4, "newborn": 0})

    def test_panel(self):
        names = ["k__B|g__A|s__A_x", "s__B_y", "k__B|g__C|aggregated_rare", "g__D", "other"]
        self.assertEqual(T.panel(names), {"species": 2, "genus_aggregate": 1, "genus": 1, "residual": 1})

    def test_check_refuses_other_counts(self):
        with self.assertRaises(SystemExit):
            T.check({"S": {"training": 1, "validation": 0, "newborn": 0}}, {"HMP2": {"a": 261}, "MSK": {"a": 153}})


if __name__ == "__main__":
    unittest.main()
