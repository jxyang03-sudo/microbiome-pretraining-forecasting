"""Tests of the submission package. No training and no job submission."""
import io
import json
import os
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import torch  # noqa: E402

from . import common as C, driver as D, gate as G, slurm as Q, submit as S  # noqa: E402

HOUR = 3600.0


class Fake(D.Job):
    """Scripted processes: each entry is (exit code, hours used, effect), effect in '' 'ck' 'fail' 'audit'."""

    def __init__(self, script, stop=False, invalid=False):
        self.script, self.t, self.asked, self.events = list(script), 0.0, [], []
        self.ck, self.fails, self.audit, self.stop, self.invalid, self.index = 0, 0, False, stop, invalid, 0

        self.ends, self.rivals, self.held = [], [], False

    def now(self):
        return self.t

    def deadline(self):
        return self.ends.pop(0) if len(self.ends) > 1 else self.ends[0]

    def others(self):
        return self.rivals

    @contextmanager
    def owner(self):
        if self.held:
            raise RuntimeError("held")
        yield

    def finished(self):
        if self.invalid and self.audit:
            raise ValueError("foreign")
        return self.audit

    def failures(self):
        return self.fails

    def progress(self):
        return [self.ck, self.fails]

    def run(self, hours):
        self.asked.append(hours)
        code, used, effect = self.script.pop(0)
        self.t += used * HOUR
        self.ck += effect == "ck"
        self.fails += effect == "fail"
        self.audit = self.audit or effect == "audit"
        return code

    def blocked(self):
        return self.stop

    def record(self, kind, reason):
        self.events.append((kind, reason))

    def say(self, text):
        pass


def drive(script, wall=150, **kw):
    extra = {k: kw.pop(k) for k in ("stop", "invalid") if k in kw}
    job = Fake(script, **extra)
    job.ends = kw.pop("ends", [wall * HOUR])
    job.rivals, job.held = kw.pop("rivals", []), kw.pop("held", False)
    return D.drive(job, **kw), job


class Driver(unittest.TestCase):
    def test_remaining_time_is_recomputed_for_every_process(self):
        code, job = drive([(75, 92, "ck"), (75, 40, "ck"), (0, 5, "audit")])
        self.assertEqual(code, C.DONE)
        self.assertEqual(job.asked, [140.0, 150 - 92 - 3, 150 - 92 - 40 - 3])
        for start, hours in zip((0, 92, 132), job.asked):
            self.assertLessEqual(start + hours, 150 - C.MARGIN + 1e-9)

    def test_requested_time_never_reaches_the_wall(self):
        for wall in (12, 13, 17, 30, 80, 150):
            _, job = drive([(0, 1, "audit")], wall=wall)
            self.assertLessEqual(job.asked[0], min(140, wall - C.MARGIN))
            self.assertGreater(job.asked[0], 0)

    def test_no_process_is_started_without_enough_time(self):
        for last, events in ((False, []), (True, ["unfinished"])):
            code, job = drive([(75, 146.9, "ck"), (0, 1, "audit")], last=last)
            self.assertEqual((code, len(job.asked), [k for k, _ in job.events]), (C.UNFINISHED, 1, events))

    def test_last_job_that_ends_with_75_is_flagged(self):
        code, job = drive([(75, 148, "ck")], last=True)
        self.assertEqual((code, job.events[0][0]), (C.UNFINISHED, "unfinished"))

    def test_nonfinite_restart_is_continued_and_noted(self):
        code, job = drive([(75, 1, "fail"), (0, 1, "audit")])
        self.assertEqual((code, [k for k, _ in job.events]), (C.DONE, ["notice"]))

    def test_second_nonfinite_stops(self):
        code, job = drive([(75, 1, "fail"), (1, 1, "fail")])
        self.assertEqual((code, job.events[-1]), (C.ALERT, ("stop", "Two nonfinite failures")))
        self.assertEqual(len(job.asked), 2)

    def test_two_failures_on_record_never_start_again(self):
        job = Fake([(0, 1, "audit")])
        job.fails = 2
        job.ends = [150 * HOUR]
        self.assertEqual((D.drive(job), job.asked), (C.ALERT, []))

    def test_unexpected_codes_alert(self):
        for code in (1, 2, 76, 137, -9, -15):
            out, job = drive([(code, 1, "ck")])
            self.assertEqual((out, job.events[-1]), (C.ALERT, ("stop", f"Unexpected exit code {code}")))

    def test_75_without_progress_alerts(self):
        out, job = drive([(75, 1, "")])
        self.assertEqual((out, job.events[-1][0]), (C.ALERT, "stop"))

    def test_zero_without_audit_alerts(self):
        out, job = drive([(0, 1, "ck")])
        self.assertEqual((out, job.events[-1]), (C.ALERT, ("stop", "Exit code 0 without a finished result")))

    def test_finished_task_starts_nothing(self):
        job = Fake([])
        job.audit = True
        self.assertEqual((D.drive(job), job.asked), (C.DONE, []))

    def test_invalid_audit_alerts_before_and_after_a_process(self):
        job = Fake([], invalid=True)
        job.audit = True
        self.assertEqual((D.drive(job), job.events[-1][0]), (C.ALERT, "stop"))
        out, job = drive([(0, 1, "audit")], invalid=True)
        self.assertEqual((out, job.events[-1][0]), (C.ALERT, "stop"))

    def test_stop_marker_blocks_later_jobs(self):
        out, job = drive([(0, 1, "audit")], stop=True)
        self.assertEqual((out, job.asked), (C.ALERT, []))

    def test_pilot_ends_after_one_process(self):
        out, job = drive([(75, 0.02, "ck"), (0, 1, "audit")], wall=13, pilot=C.PILOT_HOURS)
        self.assertEqual((out, job.asked, job.events), (C.UNFINISHED, [C.PILOT_HOURS], []))


    def test_the_end_is_asked_again_before_every_process(self):
        _, job = drive([(75, 10, "ck"), (75, 10, "ck"), (0, 1, "audit")], ends=[150 * HOUR, 60 * HOUR, 200 * HOUR])
        self.assertEqual(job.asked, [140.0, 60 - 10 - 3, 140.0])

    def test_unknown_end_starts_nothing(self):
        for last, kind in ((False, "notice"), (True, "unfinished")):
            code, job = drive([(0, 1, "audit")], ends=[None], last=last)
            self.assertEqual((code, job.asked, [k for k, _ in job.events]), (C.UNFINISHED, [], [kind]))

    def test_end_that_becomes_unknown_hands_over(self):
        code, job = drive([(75, 1, "ck"), (0, 1, "audit")], ends=[150 * HOUR, None])
        self.assertEqual((code, len(job.asked)), (C.UNFINISHED, 1))

    def test_pilot_budget_also_respects_the_end(self):
        _, job = drive([(75, 0.1, "ck")], wall=8, pilot=20.0)
        self.assertEqual(job.asked, [5.0])

    def test_rivals_start_nothing_and_mark_nothing(self):
        for kw in ({"rivals": ["77"]}, {"held": True}):
            code, job = drive([(1, 0, "")], **kw)
            self.assertEqual((code, job.asked, job.events), (C.CONFLICT, [], []))

    def test_silent_scheduler_starts_nothing(self):
        for last, kind in ((False, "notice"), (True, "unfinished")):
            code, job = drive([(0, 1, "audit")], rivals=None, last=last)
            self.assertEqual((code, job.asked, [k for k, _ in job.events]), (C.UNFINISHED, [], [kind]))

    def test_other_runtime_errors_are_not_taken_for_a_rival(self):
        job = Fake([])
        job.ends = [150 * HOUR]
        job.run = mock.Mock(side_effect=RuntimeError("x"))
        self.assertRaises(RuntimeError, D.drive, job)


class Real(unittest.TestCase):
    """Driver with real processes; the training program is replaced by a short script."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.index = C.tasks().index(C.PILOT)
        self.dest = C.folder(self.root, self.index)
        self.dest.mkdir(parents=True)

    def run_codes(self, codes):
        script = self.root / "stub.py"
        script.write_text("import pathlib,sys\nd=pathlib.Path(sys.argv[1]);n=len(list(d.glob('run_*')));(d/f'run_{n}').touch()\n"
                          f"code={codes!r}[n]\nif code==75: (d/'checkpoint_0.pt').write_text('x'*(n+1))\n"
                          "if code==0: (d/'audit.json').write_text('{}')\nsys.exit(code)", encoding="utf-8")
        job = D.Job(self.root, self.index, time.time(), 13)
        job.others, job.deadline = lambda: [], lambda: time.time() + 13 * HOUR
        job.command = lambda hours: [sys.executable, str(script), str(self.dest)]
        job.finished = lambda: (self.dest / "audit.json").exists()
        with redirect_stdout(io.StringIO()):
            return D.drive(job)

    def test_continues_until_finished(self):
        self.assertEqual(self.run_codes([75, 75, 0]), C.DONE)
        self.assertEqual(len(list(self.dest.glob("run_*"))), 3)

    def test_alert_writes_a_marker_that_blocks_the_next_job(self):
        self.assertEqual(self.run_codes([75, 1, 0]), C.ALERT)
        self.assertEqual(C.read(C.marker(self.root, "stop", self.index))["reason"], "Unexpected exit code 1")
        self.assertEqual(self.run_codes([75, 1, 0]), C.ALERT)
        self.assertEqual(len(list(self.dest.glob("run_*"))), 2)

    def test_command_line_is_accepted_by_the_program(self):
        cmd = D.Job(self.root, self.index, 0, 13).command(0.001)
        with mock.patch.object(C.module("run"), "pretrain", return_value=76) as call, redirect_stdout(io.StringIO()):
            code = C.module("run").main(cmd[4:])
        self.assertEqual(code, 75)                              # a first nonfinite failure reaches the driver as 75
        self.assertEqual(call.call_args[0], (self.root, self.index, 0.001))

    def test_two_drivers_of_one_task_run_one_after_the_other_only(self):
        """A second driver leaves without a process and without a marker while the first one works, and may start afterwards."""
        a, b = (D.Job(self.root, self.index, time.time(), 13) for _ in range(2))
        begun, go, out = threading.Event(), threading.Event(), {}

        def slow(hours):
            begun.set()
            go.wait(30)
            (self.dest / "checkpoint_0.pt").write_text("x")
            return 75
        for job in (a, b):
            job.others, job.deadline, job.say = lambda: [], lambda: time.time() + 13 * HOUR, lambda text: None
            job.finished = lambda: False
        a.run, b.run = slow, mock.Mock()
        t = threading.Thread(target=lambda: out.update(a=D.drive(a, pilot=0.001)))
        t.start()
        self.assertTrue(begun.wait(30))
        self.assertEqual(D.drive(b), C.CONFLICT)
        self.assertFalse(b.run.called or C.marker(self.root, "stop", self.index).exists())
        go.set()
        t.join(30)
        self.assertEqual(out["a"], C.UNFINISHED)
        b.run = lambda hours: 1
        self.assertEqual(D.drive(b), C.ALERT)

    def test_end_of_the_allocation(self):
        job = D.Job(self.root, self.index, 1000.0, 13)
        job.id, job.PAUSE, job.TRIES = "5", 0, 3
        for answers, want in (([2000.0], 2000.0), ([1000.0 + 14 * HOUR], 1000.0 + 13 * HOUR), ([None, None, 5000.0], 5000.0), ([None] * 3, None)):
            with mock.patch.object(Q, "end_time", side_effect=answers):
                self.assertEqual(job.deadline(), want)
        job.id = None
        with mock.patch.object(Q, "end_time") as f:
            self.assertIsNone(job.deadline())
        self.assertFalse(f.called)

    def test_other_running_jobs(self):
        job = D.Job(self.root, self.index, 0, 13)
        job.id, job.PAUSE, job.TRIES = "5", 0, 2
        rows = {"5": (self.index, 1, "RUNNING"), "6": (self.index, 2, "PENDING"), "7": (0, 1, "RUNNING")}
        with mock.patch.object(Q, "live", return_value=rows):
            self.assertEqual(job.others(), [])
            rows["8"] = self.index, 1, "RUNNING"
            self.assertEqual(job.others(), ["8"])
        with mock.patch.object(Q, "live", side_effect=subprocess.CalledProcessError(1, "squeue")):
            self.assertIsNone(job.others())

    def test_driver_runs_as_a_module(self):
        env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        code = ("import sys;from submission.unified_abc_v1 import driver as D;D.Job.PAUSE=0;D.slurm.live=lambda:{};"
                "sys.exit(D.main(sys.argv[1:]))")
        out = subprocess.run([sys.executable, "-B", "-c", code, "--root", str(self.root), "--index", str(self.index), "--start", "0",
                              "--wall", "13", "--last"], stdout=subprocess.PIPE, universal_newlines=True, env=env)
        self.assertEqual(out.returncode, C.UNFINISHED)
        self.assertIn("another job is needed", out.stdout)


class Scheduler(unittest.TestCase):
    def test_queue_rows(self):
        text = "11|u1p_24_1|RUNNING\n12|u1p_24_2|PENDING\n13|my server|RUNNING\n14|roach_cv5|RUNNING\n15|u1p_03_1|COMPLETING\n16|u1p_x_1|RUNNING\n17|abc_03_1|RUNNING\n"
        self.assertEqual(Q.live(lambda cmd: text), {"11": (24, 1, "RUNNING"), "12": (24, 2, "PENDING")})
        self.assertEqual(Q.live(lambda cmd: ""), {})

    def test_end_time(self):
        stamp = "2026-11-30T18:30:53"
        self.assertEqual(time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(Q.end_time(5, lambda cmd: stamp + "\n"))), stamp)
        for text in ("", "N/A", "Unknown"):
            self.assertIsNone(Q.end_time(5, lambda cmd, text=text: text))
        for error in (subprocess.CalledProcessError(1, "x"), subprocess.TimeoutExpired("x", 1), OSError()):
            self.assertIsNone(Q.end_time(5, mock.Mock(side_effect=error)))

    def test_answer_of_sbatch(self):
        self.assertEqual(Q.submit([], lambda cmd: "123;cluster\n"), "123")
        for text in ("", "Submitted batch job 5", "error"):
            self.assertRaises(ValueError, Q.submit, [], lambda cmd, text=text: text)


class Finished(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        p = mock.patch.object(C.module("freeze"), "formal_entry", lambda root, c, m: {"manifest": c, "wide": False, "release": "r"})
        p.start()
        self.addCleanup(p.stop)
        for c in ("HMP2", "MSK"):
            C.write(self.root / f"manifest_{c}.json", {"report": {"transform": c}})

    def make(self, index, **change):
        pt = C.module("pretrain")
        cohort, variant, model, comparison, repeat = C.tasks()[index]
        dest = C.folder(self.root, index)
        dest.mkdir(parents=True, exist_ok=True)
        states = {f"encoder_{n}_{a}.pt": {"w": torch.full((2,), float(k))} for k, (n, a) in
                  enumerate((n, a) for n in ("common", "own", "short") for a in (0, 1))}
        for f, s in states.items():
            torch.save({"step": 7, "state": s}, dest / f)
        d = {f: pt.state_digest(s) for f, s in states.items()}
        enc = {"common": [7, [d["encoder_common_0.pt"], d["encoder_common_1.pt"]]], "short": [7, [d["encoder_short_0.pt"], d["encoder_short_1.pt"]]],
               "own0": [7, [d["encoder_own_0.pt"]]], "own1": [7, [d["encoder_own_1.pt"]]]}
        a = {"variant": variant, "model": model, "comparison": comparison, "repeat": repeat, "sampling_seed": C.module("core").SEEDS[repeat],
             "entry": {"manifest": cohort, "wide": False, "release": "r"}, "transform": cohort, "status": "stopped", "encoders": enc}
        C.write(dest / "audit.json", dict(a, **change))
        return dest

    def test_accepts_only_the_complete_result(self):
        self.assertFalse(C.finished(self.root, 20))
        self.make(20)
        self.assertTrue(C.finished(self.root, 20))
        self.make(20, status="budget-truncated")
        self.assertTrue(C.finished(self.root, 20))
        for change in ({"status": "running"}, {"entry": {"manifest": "MSK", "wide": False, "release": "other"}}, {"repeat": 1}, {"sampling_seed": 1},
                       {"transform": "x"}, {"variant": "nonewborn"}, {"model": "X"}, {"comparison": "X"}, {"encoders": {"common": [7, ["a", "b"]]}}):
            self.make(20, **change)
            with self.assertRaises(ValueError, msg=str(change)):
                C.finished(self.root, 20)

    def test_rejects_missing_extra_and_altered_weights(self):
        dest = self.make(20)
        (dest / "encoder_own_1.pt").unlink()
        self.assertRaises(ValueError, C.finished, self.root, 20)
        dest = self.make(20)
        torch.save({}, dest / "encoder_extra_0.pt")
        self.assertRaises(ValueError, C.finished, self.root, 20)
        (dest / "encoder_extra_0.pt").unlink()
        torch.save({"step": 7, "state": {"w": torch.zeros(2) - 1}}, dest / "encoder_common_1.pt")
        self.assertRaises(ValueError, C.finished, self.root, 20)

    def test_gate_needs_all_48(self):
        for i in range(48):
            if i:
                self.assertFalse(G.gate(self.root)[2])
            self.make(i)
        rows, extra, ok = G.gate(self.root)
        self.assertTrue(ok and not extra and all(r[2] == "finished" for r in rows))
        (self.root / "pretrain" / "other").mkdir()
        self.assertFalse(G.gate(self.root)[2])
        (self.root / "pretrain" / "other").rmdir()
        self.make(5, status="running")
        rows, _, ok = G.gate(self.root)
        self.assertEqual((ok, rows[5][2]), (False, "INVALID"))

    def test_gate_names_stopped_unfinished_open_and_pending(self):
        C.write(C.marker(self.root, "stop", 1), {"reason": "why"})
        C.write(C.marker(self.root, "unfinished", 2), {"reason": "time"})
        for i in (3,):
            C.folder(self.root, i).mkdir(parents=True)
            (C.folder(self.root, i) / "slices.txt").write_text("c1 11 5 attempt 0 starts at step 0\nc2 12 6 attempt 0 starts at step 64\n")
        rows, _, ok = G.gate(self.root)
        self.assertEqual([r[2] for r in rows[:4]], ["not started", "STOPPED", "UNFINISHED", "NO JOB"])
        live = G.gate(self.root, {0, 1, 2, 3})[0]
        self.assertEqual([r[2] for r in live[:4]], ["queued", "STOPPED", "queued", "active"])
        self.assertIn("2 jobs, 2 processes, last start at step 64", rows[3][3])
        self.assertFalse(ok)
        with mock.patch.object(C, "ROOT", self.root), mock.patch.object(Q, "live", return_value={}), redirect_stdout(io.StringIO()) as out:
            self.assertEqual(G.main(), 1)
        self.assertIn("NOT COMPLETE 0 of 48", out.getvalue())


class FakeSlurm:
    """Accepts jobs; can fail before (`refuse`) or after (`mute`) accepting the n-th submission."""

    def __init__(self):
        self.sent, self.queue, self.records, self.refuse, self.mute, self.hidden, self.hook = [], {}, {}, set(), set(), False, None

    name = staticmethod(Q.name)

    def live(self):
        return {} if self.hidden else dict(self.queue)

    def accounted(self, label, since):
        return {j for j, (x, t) in self.records.items() if x == label and t >= since and not self.hidden}

    def submit(self, cmd):
        n = len(self.sent) + 1
        if self.hook:
            self.hook()
        if n in self.refuse:
            self.refuse.discard(n)
            raise subprocess.CalledProcessError(1, "sbatch")
        self.sent.append(cmd)
        label = next(c for c in cmd if c.startswith("--job-name=")).split("=")[1]
        job = str(1000 + n)
        self.queue[job] = int(label.split("_")[1]), int(label.split("_")[2]), "PENDING"
        self.records[job] = label, time.time()
        if n in self.mute:
            raise subprocess.TimeoutExpired("sbatch", 1)
        return job


class Submission(Finished):
    def setUp(self):
        super().setUp()
        self.first = C.tasks().index(C.PILOT)
        for p in (mock.patch.object(S, "check_inputs", lambda root: None), mock.patch.object(C, "wall", lambda root, i: 13)):
            p.start()
            self.addCleanup(p.stop)
        self.sl, self.clock = FakeSlurm(), 0.0

    def go(self, stage, index=None, go=True):
        with redirect_stdout(io.StringIO()):
            S.submit(self.root, stage, index, go, self.sl, lambda: time.time() + self.clock)

    def fresh(self):
        self.sl, self.clock = FakeSlurm(), 0.0
        path = self.root / "submit" / "ledger.jsonl"
        if path.exists():
            path.unlink()

    def pilot_done(self, text="c1 11 5 attempt 0 starts at step 0\nc2 12 6 attempt 0 starts at step 64\n"):
        (self.make(self.first) / "slices.txt").write_text(text)

    def lines(self):
        return [json.loads(x) for x in (self.root / "submit" / "ledger.jsonl").read_text().splitlines()]

    def check_whole_rest(self):
        """Every part of the 47 tasks exactly once, part 2 chained to part 1 of the same task."""
        want = [(i, p) for i in range(48) if i != self.first for p in (1, 2)]
        labels = [next(c for c in cmd if c.startswith("--job-name=")).split("=")[1] for cmd in self.sl.sent]
        self.assertEqual(sorted(labels), sorted(Q.name(i, p) for i, p in want))
        book = S.ledger(self.root)
        self.assertEqual(sorted(book), want)
        self.assertEqual({r["job"] for r in book.values()}, set(self.sl.queue))
        for label, cmd in zip(labels, self.sl.sent):
            i, p = int(label.split("_")[1]), int(label.split("_")[2])
            dep = [c for c in cmd if c.startswith("--dependency")]
            self.assertEqual(dep, [] if p == 1 else [f"--dependency=afterany:{book[i, 1]['job']}"])
            self.assertIn(f"--index {i} ", cmd[-1])
            self.assertEqual("--last" in cmd[-1], p == 2)
            self.assertNotIn("--pilot", cmd[-1])

    def test_nothing_is_submitted_without_go(self):
        self.go("pilot", go=False)
        self.assertEqual((self.sl.sent, S.ledger(self.root), (self.root / "submit").exists()), ([], {}, False))

    def test_pilot_is_two_chained_jobs(self):
        self.go("pilot")
        a, b = (" ".join(c) for c in self.sl.sent)
        self.assertIn(f"--pilot {C.PILOT_HOURS}", a)
        self.assertNotIn("--last", a)
        self.assertNotIn("dependency", a)
        self.assertIn("--dependency=afterany:1001", b)
        self.assertIn("--last", b)
        self.assertNotIn("--pilot", b)
        self.go("pilot")
        self.assertEqual(len(self.sl.sent), 2)                                 # starting it again adds nothing

    def test_rest_waits_for_the_pilot_across_two_jobs(self):
        self.assertRaises(ValueError, self.go, "rest")
        for text in ("c1 11 5 attempt 0 starts at step 0\n", "c1 11 5 attempt 0 starts at step 0\nc1 11 6 attempt 0 starts at step 64\n",
                     "c1 11 5 attempt 0 starts at step 0\nc1 12 6 attempt 0 starts at step 0\n"):
            self.pilot_done(text)
            self.assertRaises(ValueError, self.go, "rest")
        self.pilot_done()
        (C.folder(self.root, self.first) / "audit.json").unlink()
        self.assertRaises(ValueError, self.go, "rest")
        self.assertEqual(self.sl.sent, [])
        self.pilot_done()
        self.go("rest")
        self.check_whole_rest()
        self.go("rest")
        self.check_whole_rest()

    # ---- partial submissions
    def test_refused_submission_is_completed_by_starting_again(self):
        self.pilot_done()
        for n in (1, 2, 3, 4, 94):
            with self.subTest(n=n):
                self.fresh()
                self.sl.refuse = {n}
                self.assertRaises(subprocess.CalledProcessError, self.go, "rest")
                self.assertEqual(len(self.sl.sent), n - 1)
                self.assertRaises(ValueError, self.go, "rest")                 # too early to say it was not accepted
                self.assertEqual(len(self.sl.sent), n - 1)
                self.clock = S.SETTLE + 1
                self.go("rest")
                self.check_whole_rest()

    def test_accepted_submission_without_answer_is_adopted_once(self):
        self.pilot_done()
        for n in (1, 2, 3, 94):
            for started in (False, True):
                with self.subTest(n=n, started=started):
                    self.fresh()
                    self.sl.mute = {n}
                    self.assertRaises(subprocess.TimeoutExpired, self.go, "rest")
                    gone = self.sl.queue.pop(str(1000 + n)) if started else None   # left the queue: only accounting knows it
                    self.go("rest")
                    if gone:
                        self.assertEqual(S.ledger(self.root)[gone[:2]]["job"], str(1000 + n))
                        self.assertEqual(len({next(c for c in x if c.startswith("--job-name=")) for x in self.sl.sent}), 94)
                        self.assertEqual(len(self.sl.sent), 94)
                    else:
                        self.check_whole_rest()
                    self.assertEqual([r["event"] for r in self.lines()], ["intent", "job"] * 94)

    def test_scheduler_that_shows_nothing_yet_blocks_a_second_submission(self):
        self.sl.mute = {1}
        self.assertRaises(subprocess.TimeoutExpired, self.go, "pilot")
        self.sl.hidden = True
        self.assertRaises(ValueError, self.go, "pilot")
        self.sl.hidden = False
        self.go("pilot")
        self.assertEqual(len(self.sl.sent), 2)

    def test_several_jobs_for_one_submission_are_refused(self):
        self.sl.mute = {1}
        self.assertRaises(subprocess.TimeoutExpired, self.go, "pilot")
        self.sl.records["999"] = Q.name(self.first, 1), time.time()
        self.sl.queue.clear()
        for clock in (0.0, S.SETTLE + 1):
            self.clock = clock
            self.assertRaises(ValueError, self.go, "pilot")
        self.assertEqual((len(self.sl.sent), len(self.lines())), (1, 1))

    def test_job_that_only_the_queue_knows_is_adopted(self):
        self.sl.mute = {1}
        self.assertRaises(subprocess.TimeoutExpired, self.go, "pilot")
        self.sl.records.clear()
        self.clock = S.SETTLE + 1
        self.go("pilot")
        self.assertEqual([next(c for c in x if c.startswith("--job-name=")) for x in self.sl.sent],
                         [f"--job-name={Q.name(self.first, p)}" for p in (1, 2)])

    def test_rest_never_includes_the_pilot(self):
        self.pilot_done()
        rows = S.wanted(self.root, "rest", None, {})
        self.assertEqual([r[:2] for r in rows], [(i, p) for i in range(48) if i != self.first for p in (1, 2)])

    def test_killed_between_submissions(self):
        self.pilot_done()
        real, count = S.note, [0]

        def note(root, event, *a, **k):
            count[0] += 1
            if count[0] == 6:                                                  # the job exists, its id never reached the ledger
                raise KeyboardInterrupt
            real(root, event, *a, **k)
        with mock.patch.object(S, "note", note):
            self.assertRaises(KeyboardInterrupt, self.go, "rest")
        self.assertEqual((len(self.sl.sent), len(self.lines())), (3, 5))
        self.go("rest")
        self.check_whole_rest()

    def test_part_two_without_dependency_once_part_one_has_left_the_queue(self):
        self.sl.refuse = {2}
        self.assertRaises(subprocess.CalledProcessError, self.go, "pilot")
        self.sl.queue.clear()
        self.clock = S.SETTLE + 1
        self.go("pilot")
        self.assertFalse([c for c in self.sl.sent[1] if c.startswith("--dependency")])

    def test_finished_and_stopped_tasks_are_not_completed(self):
        self.pilot_done()
        self.sl.refuse = {2}
        self.assertRaises(subprocess.CalledProcessError, self.go, "rest")
        self.make(0)
        C.write(C.marker(self.root, "stop", 1), {"reason": "x"})
        self.clock = S.SETTLE + 1
        self.go("rest")
        tasks = {int(next(c for c in cmd if c.startswith("--job-name=")).split("_")[1]) for cmd in self.sl.sent[1:]}
        self.assertEqual(tasks, set(range(48)) - {0, 1, self.first})

    def test_inconsistent_ledger_is_refused(self):
        rows = {"i": {"event": "intent", "index": 3, "part": 1, "time": 0}, "j": {"event": "job", "index": 3, "part": 1, "job": "5"}}
        (self.root / "submit").mkdir()
        for order in ("j", "ijj", "iji"):
            (self.root / "submit" / "ledger.jsonl").write_text("".join(json.dumps(rows[k]) + "\n" for k in order))
            self.assertRaises(ValueError, S.ledger, self.root)

    # ---- concurrency
    def test_second_process_is_refused_while_the_first_submits(self):
        seen = []

        def rival():
            self.sl.hook = None
            try:
                S.submit(self.root, "pilot", None, True, self.sl, time.time)
            except RuntimeError as e:
                seen.append(str(e))
        self.sl.hook = rival
        self.go("pilot")
        self.assertEqual((len(seen), len(self.sl.sent)), (1, 2))
        self.assertFalse((self.root / "submit" / "submitting").exists())

    def test_many_simultaneous_processes_submit_every_part_once(self):
        self.pilot_done()
        real, lock, results = self.sl.submit, threading.Lock(), []

        def slow(cmd):
            time.sleep(0.002)
            with lock:
                return real(cmd)
        self.sl.submit = slow

        def one():
            try:
                S.submit(self.root, "rest", None, True, self.sl, time.time)
                results.append("ok")
            except RuntimeError:
                results.append("refused")
        with redirect_stdout(io.StringIO()):
            threads = [threading.Thread(target=one) for _ in range(6)]
            [x.start() for x in threads]
            [x.join(60) for x in threads]
        self.assertEqual(len(results), 6)
        self.assertIn("ok", results)
        self.check_whole_rest()

    def test_separate_processes_exclude_each_other(self):
        code = ("import sys,pathlib;from submission.unified_abc_v1 import submit as S\n"
                "try:\n with S.alone(pathlib.Path(sys.argv[1])): pass\nexcept RuntimeError: sys.exit(9)")
        run = lambda: subprocess.call([sys.executable, "-B", "-c", code, str(self.root)])  # noqa: E731
        self.assertEqual(run(), 0)
        with S.alone(self.root):
            self.assertEqual(run(), 9)
        self.assertEqual(run(), 0)

    def test_lock_is_released_after_an_error(self):
        self.sl.refuse = {1}
        self.assertRaises(subprocess.CalledProcessError, self.go, "pilot")
        self.assertFalse((self.root / "submit" / "submitting").exists())

    def test_unknown_jobs_in_the_queue_are_refused(self):
        self.sl.queue["55"] = 7, 1, "RUNNING"
        self.assertRaises(ValueError, self.go, "pilot")
        self.assertEqual(self.sl.sent, [])

    def test_silent_queue_submits_nothing(self):
        self.sl.live = mock.Mock(side_effect=subprocess.CalledProcessError(1, "squeue"))
        self.assertRaises(subprocess.CalledProcessError, self.go, "pilot")
        self.assertEqual((self.sl.sent, S.ledger(self.root)), ([], {}))

    # ---- one more job
    def test_extra_job(self):
        self.assertRaises(ValueError, self.go, "extra", self.first)
        self.go("pilot")
        self.assertRaises(ValueError, self.go, "extra", self.first)            # still in the queue
        self.sl.queue.clear()
        C.write(C.marker(self.root, "stop", self.first), {"reason": "x"})
        self.assertRaises(ValueError, self.go, "extra", self.first)
        C.marker(self.root, "stop", self.first).unlink()
        self.sl.refuse = {3}
        self.assertRaises(subprocess.CalledProcessError, self.go, "extra", self.first)
        self.clock = S.SETTLE + 1
        self.go("extra", self.first)
        self.assertIn(f"--job-name={Q.name(self.first, 3)}", self.sl.sent[2])
        self.assertIn("--last", self.sl.sent[2][-1])
        self.assertNotIn("--pilot", self.sl.sent[2][-1])
        self.assertRaises(ValueError, self.go, "extra", self.first)
        self.sl.queue.clear()
        self.make(self.first)
        self.assertRaises(ValueError, self.go, "extra", self.first)
        self.assertEqual(len(self.sl.sent), 3)

    def test_job_settings_match_the_preflight(self):
        self.go("pilot")
        for part in ("--constraint=intel", "--cpus-per-task=2", "--mem=12G", "--partition=long", "--time=13:00:00", "--requeue", "--open-mode=append"):
            self.assertIn(part, self.sl.sent[0])
        for part in ("OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "MKL_CBWR=AVX2", "ATEN_CPU_CAPABILITY=avx2", "--wall 13", "--start $START"):
            self.assertIn(part, self.sl.sent[0][-1])


class Inputs(unittest.TestCase):
    def test_changed_missing_or_unlisted_code_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            old = os.getcwd()
            os.chdir(d)
            try:
                pkg, root = Path(f"benchmarks/{C.PACKAGE}"), Path("root")
                pkg.mkdir(parents=True)
                (root / "logs").mkdir(parents=True)
                (pkg / "a.py").write_bytes(b"x")
                sha = "2d711642b726b04401627ca9fbac32f5c8530fb1903cc4db02258717921a4881"
                (root / "logs" / "code.sha256").write_text(f"{sha}  benchmarks/X/a.py\n")
                with mock.patch.object(C.module("freeze"), "formal_entry") as f:
                    S.check_inputs(root)
                    self.assertEqual(f.call_count, 4)
                    (pkg / "b.py").write_bytes(b"x")
                    self.assertRaises(ValueError, S.check_inputs, root)
                    (pkg / "b.py").unlink()
                    (pkg / "a.py").write_bytes(b"y")
                    self.assertRaises(ValueError, S.check_inputs, root)
                    (pkg / "a.py").unlink()
                    self.assertRaises(ValueError, S.check_inputs, root)
            finally:
                os.chdir(old)

    def test_wall_time_from_the_records(self):
        rec = lambda h, s=45, u=0.8, v=23.0: {"S": s, "seconds_per_update": u, "validation_seconds": v, "hours": {"300": h}}  # noqa: E731
        for hours, want in ((4.4, 13), (6.85, 17), (49.7, 81), (128.1, 150), (201.9, 150)):
            with mock.patch.object(C.module("freeze"), "preflight_path", lambda *a: a[-1]), \
                    mock.patch.object(C, "read", lambda p, h=hours: rec(h if p == "b" else 1.0)):
                self.assertEqual(C.wall(Path("."), 0), want)
        with mock.patch.object(C.module("freeze"), "preflight_path", lambda *a: a[-1]), mock.patch.object(C, "read", lambda p: rec(9, 338, 20.0)):
            self.assertRaises(ValueError, C.wall, Path("."), 0)


if __name__ == "__main__":
    unittest.main()
