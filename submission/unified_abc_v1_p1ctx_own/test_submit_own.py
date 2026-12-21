"""Tests of the submission commands of the own-best grid. Nothing is submitted."""
import os
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
from . import downstream_own as D, submit_own as S  # noqa: E402


def dep(cmd):
    d = [x for x in cmd if x.startswith("--dependency=")]
    return d[0].split("=", 1)[1] if d else None


class Commands(unittest.TestCase):
    def run_go(self, *args, **kw):
        calls = []

        def fake(cmd):
            calls.append(cmd)
            return str(900 + len(calls))
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                ids = S.submit(*args, go=True, call=fake, **kw)
            finally:
                os.chdir(here)
        return calls, ids

    def test_nothing_without_go(self):
        def refuse(cmd):
            raise AssertionError("submitted")
        for stage in ("replay", "pretrain", "downstream"):
            self.assertEqual(S.submit(stage, 4, "medium", 2, go=False, call=refuse), {})

    def test_pretrain_chains(self):
        calls, _ = self.run_go("pretrain", 10, "medium", 2)
        self.assertEqual(len(calls), 4 * 5 * 3 * 2)                          # the mask-rate cells only when named
        for c in range(60):
            self.assertIsNone(dep(calls[2 * c]))
            self.assertEqual(dep(calls[2 * c + 1]), f"afterany:{901 + 2 * c}")
        self.assertTrue(all("unified_abc_v1_p1ctx_own/logs/" in x for c in calls for x in c if x.startswith("--output=")))
        inner = [c[-1] for c in calls]
        self.assertTrue(all("p1ctx_own.own pretrain --cohort " in x and " --authorized" in x for x in inner))
        self.assertTrue(all("--cohort MSK --model M2 " in x for x in inner[:30]))
        self.assertTrue(all("--cohort HMP2 --model TPG " in x for x in inner[90:]))
        self.assertEqual([x.split("--arm ")[1].split()[0] for x in inner[:30:6]], list(D.G.GRID))
        calls, _ = self.run_go("pretrain", 10, "medium", 1, (("MSK", "M2"),), ("P1f05",))
        self.assertEqual(len(calls), 3)
        calls, _ = self.run_go("pretrain", 10, "medium", 1, (("HMP2", "TPG"),), ("P2f",))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all("--cohort HMP2 --model TPG --arm P2f" in c[-1] for c in calls))

    def test_downstream_dependencies(self):
        calls, _ = self.run_go("downstream", 12, "medium", 1, (("MSK", "TPG"),), ("P1h15", "P2f"))
        self.assertEqual(len(calls), 90)
        tasks = D.tasks()
        idx = [int(c[-1].split("--index ")[1].split()[0]) for c in calls]
        for i, c in zip(idx, calls):
            name, model, r, f, s, arm = tasks[i]
            self.assertEqual((name, model), ("MSK", "TPG"))
            self.assertIn(arm, ("P1h15", "P2f"))
            if s == 0:
                self.assertIsNone(dep(c))
            else:
                first = next(j for j, t in enumerate(tasks) if t == (name, model, r, f, 0, arm))
                self.assertEqual(dep(c), f"afterok:{901 + idx.index(first)}")

    def test_replay(self):
        calls, _ = self.run_go("replay", 2, "express")
        self.assertEqual(len(calls), 4 * 2 * 3)
        calls, _ = self.run_go("replay", 2, "express", 1, (("HMP2", "M2"),), ("P1s15",))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all("--task P1 " in c[-1] for c in calls))
        with self.assertRaises(ValueError):
            S.commands("pretrain", 4, "medium", 1, (("MSK", "M3"),))


if __name__ == "__main__":
    unittest.main()
