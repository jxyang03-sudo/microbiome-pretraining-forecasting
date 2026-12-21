"""Tests of the submission commands of the P1 mask-rate supplement. Nothing is submitted."""
import os
from pathlib import Path
import tempfile
import unittest

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
from . import downstream_rate as D, pretrain_rate as R, submit as S  # noqa: E402


def dep(cmd):
    d = [x for x in cmd if x.startswith("--dependency=")]
    return d[0].split("=", 1)[1] if d else None


class Commands(unittest.TestCase):
    def test_nothing_is_submitted_without_go(self):
        def refuse(cmd):
            raise AssertionError("submitted")
        for stage in ("replay", "pretrain", "downstream"):
            self.assertEqual(S.submit(stage, 4, "medium", 2, go=False, call=refuse), [])

    def test_pretrain_chains(self):
        calls = []

        def fake(cmd):
            calls.append(cmd)
            return f"{100 + len(calls)}\n"
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                jobs = S.submit("pretrain", 10, "medium", 3, go=True, call=fake)
            finally:
                os.chdir(here)
        self.assertEqual(len(jobs), 6 * 3)
        for c in range(6):
            chain = calls[3 * c:3 * c + 3]
            self.assertIsNone(dep(chain[0]))
            self.assertEqual([dep(x) for x in chain[1:]], [f"afterany:{101 + 3 * c}", f"afterany:{102 + 3 * c}"])
            self.assertIn("--max-hours 9.5", chain[0][-1])
            self.assertTrue(chain[0][-1].startswith(f"--wrap=cd {S.PROJECT} && export "))
            self.assertIn("U1_PACKAGE=unified_abc_v1_frozen", chain[0][-1])
        self.assertEqual({x[-1].split("--rate ")[1].split()[0] for x in calls}, {str(r) for r in R.RATES})

    def test_downstream_waits_for_repeat_zero(self):
        calls = []

        def fake(cmd):
            calls.append(cmd)
            return f"{500 + len(calls)}"
        with tempfile.TemporaryDirectory() as d:
            here = os.getcwd()
            os.chdir(d)
            try:
                S.submit("downstream", 6, "short", go=True, call=fake)
            finally:
                os.chdir(here)
        tasks = D.tasks()
        self.assertEqual(len(calls), 90)
        job = {i: str(501 + i) for i in range(90)}
        for i, ((r, f, s, rate), cmd) in enumerate(zip(tasks, calls)):
            self.assertIn(f"--index {i} ", cmd[-1])
            if s == 0:
                self.assertIsNone(dep(cmd))
            else:
                first = next(j for j, t in enumerate(tasks) if t == (r, f, 0, rate))
                self.assertEqual(dep(cmd), f"afterok:{job[first]}")

    def test_finished_run_ends_a_segment_at_once(self):
        with tempfile.TemporaryDirectory() as d:
            for s in range(3):
                (Path(d) / "replay").mkdir(exist_ok=True)
                (Path(d) / "replay" / f"replay_{s}.json").write_text("{}")
            dest = R.folder(d, 0.50, 1)
            dest.mkdir(parents=True)
            (dest / "audit.json").write_text("{}")
            self.assertEqual(R.pretrain(None, d, 0.50, 1, 1.0), 0)
            with self.assertRaises(ValueError):
                R.pretrain(None, d, 0.15, 1, 1.0)
            (Path(d) / "replay" / "replay_2.json").unlink()
            with self.assertRaises(ValueError):
                R.pretrain(None, d, 0.50, 1, 1.0)


if __name__ == "__main__":
    unittest.main()
