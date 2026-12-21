"""Tests of the submission commands of the new task x context cells. Nothing is submitted."""
import os
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
from . import downstream_matched as D, submit_matched as S  # noqa: E402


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
        for stage in ("counts", "replay", "pretrain", "downstream"):
            self.assertEqual(S.submit(stage, 4, "medium", 2, go=False, call=refuse), {})

    def test_pretrain_chains_and_logs(self):
        calls, _ = self.run_go("pretrain", 10, "medium", 2)
        self.assertEqual(len(calls), 3 * 3 * 2)
        for c in range(9):
            self.assertIsNone(dep(calls[2 * c]))
            self.assertEqual(dep(calls[2 * c + 1]), f"afterany:{901 + 2 * c}")
        self.assertTrue(all("unified_abc_v1_p1ctx/logs/" in x for c in calls for x in c if x.startswith("--output=")))
        inner = [c[-1] for c in calls]
        self.assertTrue(all("matched pretrain --rate 0.15 --context matched --repeat" in x for x in inner[:6]))
        self.assertTrue(all("p2ctx pretrain --repeat" in x for x in inner[6:12]))
        self.assertTrue(all("matched pretrain --rate 0.15 --context single --repeat" in x for x in inner[12:]))
        self.assertTrue(all(" --authorized" in x for x in inner))

    def test_downstream_dependencies(self):
        calls, ids = self.run_go("downstream", 6, "short", 1, ("P2f",))
        self.assertEqual(len(calls), 45)
        tasks = D.tasks()
        idx = [int(c[-1].split("--index ")[1].split()[0]) for c in calls]
        for i, c in zip(idx, calls):
            r, f, s, arm = tasks[i]
            self.assertEqual(arm, "P2f")
            if s == 0:
                self.assertIsNone(dep(c))
            else:
                first = next(j for j, t in enumerate(tasks) if t == (r, f, 0, arm))
                self.assertEqual(dep(c), f"afterok:{901 + idx.index(first)}")

    def test_counts_and_replay(self):
        calls, _ = self.run_go("counts", 2, "express")
        self.assertEqual(len(calls), 1)
        self.assertNotIn("--authorized", calls[0][-1])
        calls, _ = self.run_go("replay", 2, "express")
        self.assertEqual([c[-1].split("--repeat ")[1].split()[0] for c in calls], ["0", "1", "2"] * 2)
        self.assertEqual([c[-1].split("p1ctx.")[1].split()[0] for c in calls], ["matched"] * 3 + ["p2ctx"] * 3)
        calls, _ = self.run_go("replay", 2, "express", 1, ("P1s15",))
        self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
