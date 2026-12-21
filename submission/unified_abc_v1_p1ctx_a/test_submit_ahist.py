"""Tests of the submission commands of the own-best A cells. Nothing is submitted."""
import os
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
from . import downstream_ahist as D, submit_ahist as S  # noqa: E402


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
        calls, _ = self.run_go("pretrain", 10, "medium", 3)
        self.assertEqual(len(calls), 4 * 3 * 3 * 3)
        for c in range(36):
            self.assertIsNone(dep(calls[3 * c]))
            self.assertEqual(dep(calls[3 * c + 1]), f"afterany:{901 + 3 * c}")
            self.assertEqual(dep(calls[3 * c + 2]), f"afterany:{902 + 3 * c}")
        self.assertTrue(all("unified_abc_v1_p1ctx_a/logs/" in x for c in calls for x in c if x.startswith("--output=")))
        inner = [c[-1] for c in calls]
        self.assertTrue(all("p1ctx_a.ahist pretrain --cohort " in x and " --authorized" in x for x in inner))
        self.assertTrue(all("--cohort MSK --model M2 " in x for x in inner[:27]))
        self.assertTrue(all("--cohort HMP2 --model TPG " in x for x in inner[81:]))
        self.assertEqual([x.split("--arm ")[1].split()[0] for x in inner[:27:9]], list(D.ARMS))
        calls, _ = self.run_go("pretrain", 10, "medium", 1, (("HMP2", "TPG"),), ("Ah15",))
        self.assertEqual(len(calls), 3)
        self.assertTrue(all("--cohort HMP2 --model TPG --arm Ah15" in c[-1] for c in calls))

    def test_downstream_dependencies(self):
        calls, _ = self.run_go("downstream", 12, "medium", 1, (("MSK", "TPG"),), ("Ah15",))
        self.assertEqual(len(calls), 45)
        tasks = D.tasks()
        idx = [int(c[-1].split("--index ")[1].split()[0]) for c in calls]
        for i, c in zip(idx, calls):
            name, model, r, f, s, arm = tasks[i]
            self.assertEqual((name, model, arm), ("MSK", "TPG", "Ah15"))
            if s == 0:
                self.assertIsNone(dep(c))
            else:
                first = next(j for j, t in enumerate(tasks) if t == (name, model, r, f, 0, arm))
                self.assertEqual(dep(c), f"afterok:{901 + idx.index(first)}")

    def test_replay(self):
        calls, _ = self.run_go("replay", 2, "express")
        self.assertEqual(len(calls), 4 * 3)
        self.assertTrue(all("p1ctx_a.ahist replay --cohort " in c[-1] for c in calls))
        with self.assertRaises(ValueError):
            S.commands("pretrain", 4, "medium", 1, (("MSK", "M3"),))
        with self.assertRaises(ValueError):
            S.commands("pretrain", 4, "medium", 1, (("MSK", "M2"),), ("Ax15",))


if __name__ == "__main__":
    unittest.main()
