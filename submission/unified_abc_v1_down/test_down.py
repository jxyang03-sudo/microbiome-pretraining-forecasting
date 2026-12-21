"""Tests of the downstream submission. Synthetic data only, no job submission."""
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
import traceback
import unittest
from unittest import mock

os.environ.setdefault("U1_PACKAGE", "unified_abc_v1")
import torch  # noqa: E402

from submission.unified_abc_v1 import common as C, gate as PG, submit as PS  # noqa: E402
from . import child as K, driver as D, engine as E, gate as G, submit as S, units as U  # noqa: E402

HOUR = 3600.0
DRY = [u[0] for u in U.units("dry")]


def quiet(f, *a, **k):
    with redirect_stdout(io.StringIO()) as out:
        value = f(*a, **k)
    return value, out.getvalue()


def task(**want):
    """Index of the first downstream task with these fields."""
    keys = ("c", "m", "r", "f", "s", "source")
    return next(i for i, j in enumerate(U.jobs()) if all(j[keys.index(k)] == v for k, v in want.items()))


class Units(unittest.TestCase):
    def test_every_task_is_its_own_unit(self):
        self.assertEqual(U.units("formal"), [[t] for t in range(900)])

    def test_later_repeats_wait_for_repeat_0_of_the_same_fold_and_source(self):
        every, children = U.jobs(), {}
        for u in range(900):
            c, m, r, f, s, source = every[u]
            head = every[U.first(u)]
            self.assertEqual((head[:4], head[4], head[5]), ((c, m, r, f), 0, source))
            self.assertEqual(U.first(u) == u, s == 0)
            children.setdefault(U.first(u), []).append(s)
        self.assertEqual(children, {u: [0, 1, 2] for u in range(300)})
        for bad in (-1, 900):
            self.assertRaises(ValueError, U.first, bad)

    def test_dry_units_are_the_first_fold(self):
        every = U.jobs()
        rows = [every[t] for t in DRY]
        self.assertEqual(len(rows), 20)
        self.assertEqual({(r, f, s) for _, _, r, f, s, _ in rows}, {(0, 0, 0)})
        self.assertEqual(len({(c, m, x) for c, m, _, _, _, x in rows}), 20)
        sources = {None, *(("main", x) for x in "ABC"), *(("nonewborn", x) for x in "AB")}
        for c, m in (("HMP2", "M2"), ("HMP2", "TPG")):
            self.assertEqual({x for a, b, *_, x in rows if (a, b) == (c, m)}, sources)
        self.assertEqual({x for a, *_, x in rows if a == "MSK"}, {None, *(("main", x) for x in "ABC")})

    def test_other_task_orders_are_refused(self):
        real = C.module("run").downstream_jobs()
        swapped = real[:300] + real[301:302] + real[300:301] + real[302:]
        for bad in (real[::-1], real[:600], real[1:] + real[:1], real + real[:1], swapped):
            with mock.patch.object(C.module("run"), "downstream_jobs", lambda *a: bad), self.assertRaises(ValueError):
                U.jobs()

    def test_folder_names_are_those_of_the_program(self):
        for i in (0, 299, 300, 899):
            c, m, r, f, s, source = U.jobs()[i]
            for dry in (False, True):
                kind = f"scratch_{s}" if source is None else f"{source[0]}_{source[1]}_{s}"
                self.assertEqual(U.folder("x", i, dry).name, f"{c}_{m}_r{r}_f{f}_{'dry_' if dry else ''}{kind}")


def audit_of(levels, rate, limit, overhead):
    return {"fits": {f"Scratch|{n}": {"tried": [[1.0, 0, 0, 10, limit, 10 * rate], [0.1, 0, 0, 20, False, 20 * rate]], "seconds": 30 * rate,
                                      "updates": 20, "at_limit": False} for n in levels}, "seconds": 30 * rate * len(levels) + overhead}


class Cost(unittest.TestCase):
    def test_both_learning_rates_are_counted(self):
        x = U.cost(audit_of((8, 64), 2.0, True, 50))
        self.assertEqual((x["seconds"], x["trainings"], x["at_limit"], x["rate"], x["overhead"]), (120.0, 4, 2, 2.0, 50.0))
        a = audit_of((8,), 1.0, False, 5)
        a["fits"]["Scratch|8"].pop("tried")
        a["fits"]["Scratch|8"]["seconds"], a["seconds"] = 60, 61
        x = U.cost(a)
        self.assertEqual((x["trainings"], x["seconds"], x["rate"], x["overhead"]), (1, 60, 3.0, 1.0))

    def test_rate_is_the_slowest_update_of_any_training(self):
        a = audit_of((8, 64), 1.0, False, 0)
        a["fits"]["Scratch|64"]["tried"][0][5] = 1000.0
        self.assertEqual(U.cost(a)["rate"], 100.0)

    def test_bound_covers_every_level_at_the_update_limit(self):
        with mock.patch.object(C, "read", lambda p: audit_of((8, 64), 0.36, False, 36)):
            # levels 8, 16, 32, 64 -> 1200 updates each, 128 -> 2400; two rates in repeat 0, one in repeats 1 and 2
            for s, rates in ((0, 2), (1, 1), (2, 1)):
                whole, piece = U.budget("x", task(c="MSK", m="TPG", r=1, f=2, s=s, source=None))
                self.assertAlmostEqual(whole, ((4 * 1200 + 2400) * rates * 0.36 + 36) / 3600 * U.SAFETY + U.OVERHEAD)
                self.assertAlmostEqual(piece, (2400 * rates * 0.36 + 36) / 3600 * U.SAFETY + U.OVERHEAD)
        seen = []
        with mock.patch.object(C, "read", lambda p: seen.append(Path(p).parent.name) or audit_of((8,), 0.1, False, 0)):
            U.budget("x", task(c="HMP2", m="M2", r=2, f=3, s=0, source=("nonewborn", "B")))
            U.budget("x", task(c="MSK", m="TPG", r=1, f=1, s=0, source=("main", "C")))
            U.budget("x", task(c="MSK", m="M2", r=1, f=1, s=2, source=None))
        self.assertEqual(seen, ["HMP2_M2_r0_f0_dry_nonewborn_B_0", "MSK_TPG_r0_f0_dry_main_C_0", "MSK_M2_r0_f0_dry_scratch_0"])

    def resources(self, hours, piece=0.1, **kw):
        with mock.patch.object(U, "budget", lambda root, i: (hours, piece)):
            return U.resources("x", "formal", 0, **kw)

    def test_resources(self):
        for hours, piece, want in ((0.4, 0.1, ("short", 1, 1)), (10.75, 1, ("short", 11, 1)), (10.76, 1, ("medium", 12, 1)),
                                   (46, 1, ("medium", 47, 1)), (46.75, 40, ("medium", 47, 1)), (46.76, 40, ("medium", 48, 3)),
                                   (100, 46, ("medium", 48, 4)), (100, 46.76, ("long", 150, 1)), (200, 90, ("long", 150, 2))):
            self.assertEqual(self.resources(hours, piece), want, (hours, piece))
        self.assertEqual(U.resources("x", "dry", 0), ("medium", U.DRY_WALL, 1))
        self.assertEqual(self.resources(1, long=True), ("long", 150, 1))

    def test_every_job_can_hold_the_longest_piece(self):
        for hours in (0.5, 10, 30, 46.8, 60, 150, 400):
            for piece in (0.1, 10, 46, 47, 100, 145):
                if piece <= hours:
                    partition, wall, n = self.resources(hours, piece)
                    self.assertGreaterEqual(wall - U.MARGIN + 1e-9, min(piece, hours))
                    self.assertGreaterEqual(n * (wall - U.MARGIN) + 1e-9, hours)

    def test_a_piece_that_no_job_can_hold_is_refused(self):
        self.assertRaises(ValueError, self.resources, 300, 149)


class Fake(D.Job):
    """Scripted processes per task: (exit code or None, hours used, fits stored, complete afterwards)."""

    def __init__(self, script, tasks=(0, 300, 600), done=(), wall=48):
        self.script, self.tasks, self.done, self.t = list(script), list(tasks), set(done), 0.0
        self.unit, self.ends, self.rivals, self.held, self.stop = 0, [wall * HOUR], [], False, False
        self.ran, self.budget, self.events, self.fits, self.invalid = [], [], [], 0, set()
        self.reason, self.past, self.host = None, {}, "c1"

    def now(self):
        return self.t

    def entitled(self):
        return self.reason

    def numeric(self, t):
        return self.past.get(t, [])

    def deadline(self):
        return self.ends.pop(0) if len(self.ends) > 1 else self.ends[0]

    def others(self):
        return self.rivals

    @contextmanager
    def owner(self):
        if self.held:
            raise RuntimeError("held")
        yield

    def complete(self, t):
        if t in self.invalid:
            raise ValueError("foreign")
        return t in self.done

    def progress(self, t):
        return self.fits

    def run(self, t, hours):
        self.ran.append(t)
        self.budget.append(hours)
        code, used, fits, done, *bad = self.script.pop(0)
        if bad:
            self.past.setdefault(t, []).append({"host": self.host})
        self.t += used * HOUR
        self.fits += fits
        if done:
            self.done.add(t)
        return code

    def blocked(self):
        return self.stop

    def record(self, kind, reason):
        self.events.append((kind, reason))

    def say(self, text):
        pass


class Driver(unittest.TestCase):
    def test_tasks_run_in_order_and_time_is_recomputed(self):
        job = Fake([(0, 10, 5, True), (0, 5, 5, True), (0, 5, 5, True)])
        self.assertEqual(D.drive(job), C.DONE)
        self.assertEqual((job.ran, job.events), ([0, 300, 600], []))
        self.assertEqual(job.budget, [48 - U.MARGIN, 38 - U.MARGIN, 33 - U.MARGIN])

    def test_complete_tasks_are_not_run_again(self):
        job = Fake([(0, 1, 1, True)], done=(0, 300))
        self.assertEqual((D.drive(job), job.ran), (C.DONE, [600]))
        job = Fake([], done=(0, 300, 600))
        self.assertEqual((D.drive(job), job.ran), (C.DONE, []))

    def test_failure_stops_the_later_repeats(self):
        for code in (1, 2, 75, 76, 137, -9, -15):
            job = Fake([(code, 1, 1, False)])
            self.assertEqual((D.drive(job), job.ran), (C.ALERT, [0]))
            self.assertEqual(job.events, [("stop", f"Task 0: unexpected exit code {code}")])

    def test_zero_without_result_stops(self):
        job = Fake([(0, 1, 5, False)])
        self.assertEqual((D.drive(job), job.ran, job.events[0][0]), (C.ALERT, [0], "stop"))

    def test_invalid_result_stops_before_and_after(self):
        job = Fake([])
        job.invalid = {0}
        self.assertEqual((D.drive(job), job.ran, job.events[0][0]), (C.ALERT, [], "stop"))
        job = Fake([(0, 1, 5, True)])
        run = job.run
        job.run = lambda t, h: (job.invalid.add(t), run(t, h))[1]
        self.assertEqual((D.drive(job), job.ran, job.events[0][0]), (C.ALERT, [0], "stop"))

    def test_time_used_up_hands_over(self):
        for last, kind in ((False, "notice"), (True, "unfinished")):
            job = Fake([(None, 47, 2, False)])
            self.assertEqual((D.drive(job, last), [k for k, _ in job.events]), (C.UNFINISHED, [kind]))
            job = Fake([(0, 47.6, 1, True)])
            self.assertEqual((D.drive(job, last), job.ran, [k for k, _ in job.events]), (C.UNFINISHED, [0], [kind]))

    def test_time_without_a_new_fit_is_never_a_failure(self):
        for hours, fits in ((47, 0), (6, 0), (47, 3)):
            for last, kind in ((False, "notice"), (True, "unfinished")):
                job = Fake([(None, hours, fits, False)], wall=hours + 1)
                self.assertEqual((D.drive(job, last), [k for k, _ in job.events]), (C.UNFINISHED, [kind]))
                self.assertIn(f"0 fits stored before, {fits} now", job.events[0][1])

    def test_nonfinite_value_is_recorded_once_and_ends_the_job(self):
        job = Fake([(76, 1, 2, False, "bad")])
        self.assertEqual((D.drive(job), job.ran, [k for k, _ in job.events]), (U.NUMERIC, [0], ["notice"]))

    def test_repetition_needs_another_node(self):
        job = Fake([(0, 1, 1, True)] * 3)
        job.past = {0: [{"host": "c1"}]}
        self.assertEqual((D.drive(job), job.ran, job.events), (U.ELSEWHERE, [], []))
        job = Fake([(0, 1, 1, True)] * 3)
        job.past = {0: [{"host": "c2"}]}
        self.assertEqual((D.drive(job), job.ran, job.events), (C.DONE, [0, 300, 600], []))

    def test_second_nonfinite_value_is_final(self):
        job = Fake([(76, 1, 0, False, "bad")])
        job.past = {0: [{"host": "c2"}]}
        self.assertEqual((D.drive(job), job.events), (C.ALERT, [("stop", "Task 0: persistent nonfinite value (2 failures)")]))
        job = Fake([(0, 1, 1, True)])
        job.past = {0: [{"host": "c2"}, {"host": "c3"}]}
        self.assertEqual((D.drive(job), job.ran, job.events[0][0]), (C.ALERT, [], "stop"))

    def test_each_task_has_its_own_repetition(self):
        job = Fake([(76, 1, 0, False, "bad")], done=(0,))
        job.past = {0: [{"host": "c1"}]}
        self.assertEqual((D.drive(job), job.ran), (U.NUMERIC, [300]))

    def test_code_76_without_a_record_is_an_unknown_failure(self):
        job = Fake([(76, 1, 0, False)])
        self.assertEqual((D.drive(job), job.events), (C.ALERT, [("stop", "Task 0: unexpected exit code 76")]))

    def test_time_out_and_lost_processes_do_not_use_up_the_repetition(self):
        for code in (None, 1, -9):
            job = Fake([(code, 1, 0, False)])
            D.drive(job)
            self.assertEqual(job.past, {})

    def test_job_without_permission_starts_and_marks_nothing(self):
        job = Fake([(0, 1, 1, True)])
        job.reason = "closed"
        job.owner = mock.Mock(side_effect=AssertionError("the unit was held"))
        self.assertEqual((D.drive(job), job.ran, job.events), (U.REFUSED, [], []))

    def test_permission_is_checked_again_once_the_unit_is_held(self):
        for answers, want, ran in (([None, "changed"], U.REFUSED, []), ([None, None], C.DONE, [0])):
            job = Fake([(0, 1, 1, True)], tasks=(0,))
            job.entitled = mock.Mock(side_effect=answers)
            self.assertEqual((D.drive(job), job.ran, job.events, job.entitled.call_count), (want, ran, [], 2))

    def test_unknown_end_starts_nothing(self):
        job = Fake([(0, 1, 1, True)])
        job.ends = [None]
        self.assertEqual((D.drive(job), job.ran), (C.UNFINISHED, []))
        job = Fake([(0, 1, 1, True), (0, 1, 1, True)])
        job.ends = [48 * HOUR, None]
        self.assertEqual((D.drive(job), job.ran), (C.UNFINISHED, [0]))

    def test_changed_end_is_respected(self):
        job = Fake([(0, 1, 1, True)] * 3)
        job.ends = [48 * HOUR, 11 * HOUR, 12 * HOUR]
        D.drive(job)
        self.assertEqual(job.budget, [47.75, 9.75, 9.75])

    def test_rivals_start_nothing_and_mark_nothing(self):
        for change in ({"rivals": ["77"]}, {"held": True}):
            job = Fake([(0, 1, 1, True)])
            vars(job).update(change)
            self.assertEqual((D.drive(job), job.ran, job.events), (C.CONFLICT, [], []))

    def test_silent_scheduler_and_stop_marker(self):
        job = Fake([(0, 1, 1, True)])
        job.rivals = None
        self.assertEqual((D.drive(job), job.ran), (C.UNFINISHED, []))
        job = Fake([(0, 1, 1, True)])
        job.stop = True
        self.assertEqual((D.drive(job), job.ran), (C.ALERT, []))

    def test_other_runtime_errors_are_not_taken_for_a_rival(self):
        job = Fake([])
        job.run = mock.Mock(side_effect=RuntimeError("x"))
        self.assertRaises(RuntimeError, D.drive, job)


class Process(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)

    def job(self, mode="formal", unit=0):
        job = D.Job(self.root, mode, unit, 1000.0, 13)
        job.id, job.PAUSE, job.TRIES = "5", 0, 3
        return job

    def test_command_is_accepted_by_the_program(self):
        for mode, dry in (("formal", False), ("dry", True)):
            job = self.job(mode)
            cmd = job.command(job.tasks[0])
            self.assertEqual(cmd[2:4], ["-m", "submission.unified_abc_v1_down.child"])
            self.assertEqual(cmd[4:6], [str(U.base(self.root, mode) / f"numeric_{job.tasks[0]:03d}_1.json"), str(job.tasks[0])])
            fr, ds = C.module("freeze"), C.module("downstream")
            with mock.patch.object(fr, "task", return_value=("cohort", "space", "entry")) as t, mock.patch.object(ds, "execute") as x:
                code, _ = quiet(K.main, cmd[4:])
            c, m, r, f, s, source = U.jobs()[job.tasks[0]]
            self.assertEqual((code, t.call_args[0]), (0, (self.root, c, m, True)))
            self.assertEqual(x.call_args[0], (self.root, "cohort", "space", m, r, f, s, source, "entry"))
            self.assertEqual(x.call_args[1], {"levels": ds.SENSITIVITY_LEVELS if dry else None, "evaluate": not dry})

    def test_codes_and_the_end_of_time(self):
        job = self.job()
        for code in (0, 1, 3):
            job.command = lambda t, code=code: [sys.executable, "-c", f"import sys;sys.exit({code})"]
            self.assertEqual(job.run(0, 1), code)
        pid = self.root / "pid"
        job.command = lambda t: [sys.executable, "-c", f"import os,time;open({str(pid)!r},'w').write('x');time.sleep(60)"]
        began = time.time()
        self.assertIsNone(job.run(0, 4 / HOUR))
        self.assertTrue(pid.exists() and time.time() - began < 40)

    def test_interrupted_driver_ends_its_process(self):
        job = self.job()
        job.command = lambda t: [sys.executable, "-c", "import time;time.sleep(60)"]
        child = []
        real = subprocess.Popen

        def popen(*a, **k):
            p = real(*a, **k)
            child.append(p)
            p.wait_real, n = p.wait, [0]

            def wait(timeout=None):
                n[0] += 1
                if n[0] == 1:
                    raise KeyboardInterrupt
                return p.wait_real(timeout)
            p.wait = wait
            return p
        with mock.patch.object(subprocess, "Popen", popen):
            self.assertRaises(KeyboardInterrupt, job.run, 0, 1)
        self.assertIsNotNone(child[0].poll())

    def test_end_of_the_allocation(self):
        job = self.job()
        for answers, want in (([2000.0], 2000.0), ([1000.0 + 14 * HOUR], 1000.0 + 13 * HOUR), ([None, None, 5000.0], 5000.0), ([None] * 3, None)):
            job.queue.end_time = mock.Mock(side_effect=answers)
            self.assertEqual(job.deadline(), want)
        job.id = None
        self.assertIsNone(job.deadline())

    def test_other_running_jobs(self):
        job = self.job()
        rows = {"5": (0, 1, "RUNNING"), "6": (0, 2, "PENDING"), "7": (1, 1, "RUNNING")}
        job.queue.live = lambda: rows
        self.assertEqual(job.others(), [])
        rows["8"] = 0, 1, "RUNNING"
        self.assertEqual(job.others(), ["8"])
        rows["8"] = 0, 1, "COMPLETING"
        self.assertEqual(job.others(), ["8"])
        job.queue.live = mock.Mock(side_effect=subprocess.CalledProcessError(1, "squeue"))
        self.assertIsNone(job.others())

    def test_two_drivers_of_one_unit(self):
        a, b = self.job(), self.job()
        begun, go, out, done = threading.Event(), threading.Event(), {}, set()

        def slow(t, hours):
            begun.set()
            go.wait(30)
            done.add(t)
            return 0
        for job in (a, b):
            job.others, job.deadline, job.say = lambda: [], lambda: time.time() + 13 * HOUR, lambda text: None
            job.complete, job.entitled = lambda t: t in done, lambda: None
        a.run, b.run = slow, mock.Mock()
        t = threading.Thread(target=lambda: out.update(a=D.drive(a)))
        t.start()
        self.assertTrue(begun.wait(30))
        self.assertEqual(D.drive(b), C.CONFLICT)
        self.assertFalse(b.run.called or U.marker(self.root, "formal", "stop", 0).exists())
        go.set()
        t.join(30)
        self.assertEqual((out["a"], D.drive(b), b.run.called), (C.DONE, C.DONE, False))

    def test_stop_marker_blocks_the_next_job_of_this_stage_only(self):
        job = self.job()
        quiet(job.record, "stop", "why")
        self.assertTrue(self.job().blocked())
        self.assertFalse(self.job(unit=1).blocked() or self.job("dry").blocked())
        self.assertEqual(C.read(U.marker(self.root, "formal", "stop", 0))["tasks"], [[0, *U.label(0)]])

    def run_module(self, mode, entitled):
        env = {k: v for k, v in os.environ.items() if k != "SLURM_JOB_ID"}
        code = ("import sys;from submission.unified_abc_v1_down import driver as D;D.Job.PAUSE=0;D.engine.Queue.live=lambda self:{};"
                + ("D.Job.entitled=lambda self:None;" if entitled else "") + "sys.exit(D.main(sys.argv[1:]))")
        return subprocess.run([sys.executable, "-B", "-c", code, "--root", str(self.root), "--mode", mode, "--unit", "3", "--start", "0",
                               "--wall", "12", "--last"], stdout=subprocess.PIPE, universal_newlines=True, env=env)

    def test_driver_runs_as_a_module(self):
        out = self.run_module("dry", True)
        self.assertEqual(out.returncode, C.UNFINISHED)
        self.assertIn("unfinished: The scheduler does not state the end of the job", out.stdout)

    def test_driver_started_by_hand_refuses_both_stages(self):
        for mode in U.MODES:
            out = self.run_module(mode, False)
            self.assertEqual(out.returncode, U.REFUSED)
            self.assertIn("never opened by the submission", out.stdout)
            self.assertFalse((self.root / "submit_down").exists())


class Permission(unittest.TestCase):
    """The driver checks the stage itself, not only the submission."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        for p in ("release.json", "logs/code.sha256"):
            (self.root / p).parent.mkdir(parents=True, exist_ok=True)
            (self.root / p).write_text(p)
        for i in range(48):
            C.write(C.folder(self.root, i) / "audit.json", {"i": i})
        for t in DRY:
            C.write(U.folder(self.root, t, True) / "audit.json", {"t": t})
        for mode in U.MODES:
            S.open_stage(self.root, mode)
            E.note(self.root, mode, "intent", 7, 1)
            E.note(self.root, mode, "job", 7, 1, job="55")

    def entitled(self, mode="formal", unit=7, job="55"):
        return U.entitled(self.root, mode, unit, job, E.ledger(self.root, mode))

    def test_job_of_an_open_stage_may_work(self):
        self.assertEqual((self.entitled("dry"), self.entitled("formal")), (None, None))

    def test_other_jobs_and_units_may_not(self):
        for unit, job in ((7, "56"), (8, "55"), (7, None)):
            self.assertIn("not in the ledger", self.entitled(unit=unit, job=job))
        E.note(self.root, "formal", "intent", 8, 1)                            # an open submission of another unit changes nothing
        self.assertIn("not in the ledger", self.entitled(job="56"))

    def test_open_submission_is_no_permission_for_a_foreign_job(self):
        """The case of the review: unit 7 has a submission without an answer, the driver is started in some other job."""
        E.note(self.root, "formal", "intent", 7, 2)
        self.assertRaises(U.NotYet, self.entitled, job="56")
        self.assertIsNone(self.entitled(job="55"))
        self.assertIn("not in the ledger", self.entitled(job=None))
        job = D.Job(self.root, "formal", 7, 0, 13)
        job.id, job.PAUSE, job.TRIES, job.rest = "56", 0, 4, mock.Mock()
        self.assertIn("not entered in the ledger in time", job.entitled())
        self.assertEqual(job.rest.call_count, 3)
        E.note(self.root, "formal", "job", 7, 2, job="57")                     # the answer was another job
        self.assertIn("not in the ledger", job.entitled())
        job.run = mock.Mock()
        self.assertEqual((quiet(D.drive, job)[0], job.run.called), (U.REFUSED, False))
        self.assertFalse(list(U.base(self.root, "formal").glob("stop_*")) + list(U.base(self.root, "formal").glob("unfinished_*")))

    def test_job_that_starts_before_its_answer_is_written_waits_for_it(self):
        E.note(self.root, "formal", "intent", 7, 2)
        job = D.Job(self.root, "formal", 7, 0, 13)
        job.id, job.TRIES = "56", 4
        calls = []

        def rest():
            calls.append(1)
            if len(calls) == 2:
                E.note(self.root, "formal", "job", 7, 2, job="56")
        job.rest = rest
        self.assertIsNone(job.entitled())
        self.assertEqual(len(calls), 2)

    def test_part_does_not_matter_but_unit_and_stage_do(self):
        E.note(self.root, "dry", "intent", 7, 2)
        E.note(self.root, "dry", "job", 7, 2, job="90")
        self.assertIsNone(self.entitled("dry", job="90"))
        self.assertIn("not in the ledger", self.entitled("formal", job="90"))

    def test_stage_that_was_never_opened(self):
        (U.base(self.root, "formal") / "credential.json").unlink()
        self.assertIn("never opened", self.entitled())
        self.assertIsNone(self.entitled("dry"))

    def test_permission_of_one_stage_is_not_that_of_the_other(self):
        a, b = (U.base(self.root, m) / "credential.json" for m in U.MODES)
        b.write_text(a.read_text())
        self.assertIn("changed", self.entitled())

    def test_every_input_is_bound(self):
        paths = [self.root / "release.json", self.root / "logs" / "code.sha256", *(C.folder(self.root, i) / "audit.json" for i in range(48))]
        trial = [U.folder(self.root, t, True) / "audit.json" for t in DRY]
        for path in paths + trial:
            keep = path.read_text()
            path.write_text(keep + " ")
            self.assertIn("changed", self.entitled())
            self.assertEqual(self.entitled("dry") is None, path in trial)      # the trial stage does not build on the trial
            self.assertRaises(ValueError, S.open_stage, self.root, "formal")
            path.unlink()
            self.assertRaises(OSError, self.entitled)
            path.write_text(keep)
        self.assertIsNone(self.entitled())
        S.open_stage(self.root, "formal")                                      # unchanged: opening it again is harmless

    def test_driver_asks_again_before_it_gives_up_on_an_unreadable_ledger(self):
        job = D.Job(self.root, "formal", 7, 0, 13)
        job.id, job.PAUSE, job.TRIES = "55", 0, 2
        self.assertIsNone(job.entitled())
        real = E.ledger
        with mock.patch.object(E, "ledger", side_effect=[ValueError("half a line"), real(self.root, "formal")]):
            self.assertIsNone(job.entitled())
        with mock.patch.object(E, "ledger", side_effect=ValueError("half a line")):
            self.assertIn("cannot be read", job.entitled())

    def test_unreadable_files_are_asked_for_again_but_a_mismatch_is_final(self):
        job = D.Job(self.root, "formal", 7, 0, 13)
        job.id, job.TRIES, job.rest = "55", 3, mock.Mock()
        real = U.credential
        for error in (OSError("stale"), FileNotFoundError("gone"), PermissionError("x")):
            with mock.patch.object(U, "credential", side_effect=[error, error, real(self.root, "formal")]):
                self.assertIsNone(job.entitled())
        with mock.patch.object(U, "credential", side_effect=OSError("stale")):
            self.assertIn("cannot be read", job.entitled())
        job.rest.reset_mock()
        with mock.patch.object(U, "credential", return_value={}):
            self.assertIn("changed", job.entitled())
        (U.base(self.root, "formal") / "credential.json").unlink()
        self.assertIn("never opened", job.entitled())
        self.assertFalse(job.rest.called)

    def test_numeric_records(self):
        self.assertEqual((U.numeric(self.root, "formal", 5), U.persistent(self.root, "formal", 5)), ([], False))
        for n in (1, 2):
            path = U.numeric_path(self.root, "formal", 5)
            self.assertEqual(path.name, f"numeric_005_{n}.json")
            C.write(path, {"host": f"c{n}"})
            self.assertEqual(len(U.numeric(self.root, "formal", 5)), n)
            self.assertEqual(U.persistent(self.root, "formal", 5), n > 1)
        self.assertEqual(U.numeric(self.root, "dry", 5) + U.numeric(self.root, "formal", 6), [])


class Child(unittest.TestCase):
    """Nonfinite values raised by the real fitting loop are told apart from every other failure."""

    @classmethod
    def setUpClass(cls):
        cls.ds, cls.T = C.module("downstream"), task(c="HMP2", m="TPG", r=0, f=0, s=0, source=None)
        cls.cohort, cls.space, _ = C.module("test_unified").build(n_pool=40, n_down=110, taxa=8)

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.record = self.root / "x" / "numeric_000_1.json"

    def execute(self):
        self.ds.execute(self.root, self.cohort, self.space, "TPG", 0, 0, 0, None, {"code": "x"}, levels=(8,), patience=(1, 4), limit=(2, 8))

    def run_child(self, error=None, run=None):
        main = run or (lambda argv: self.execute() or 0)
        with mock.patch.object(C.module("run"), "main", main), mock.patch.object(traceback, "print_exc"):
            return K.main([str(self.record), str(self.T), "downstream"])

    def test_normal_end_passes_through(self):
        for code in (0, 2, 75):
            self.assertEqual(self.run_child(run=lambda argv, code=code: code), code)
        self.assertFalse(self.record.exists())
        seen = []
        self.run_child(run=lambda argv: seen.append(argv) or 0)
        self.assertEqual(seen, [["downstream"]])

    def test_training_loss(self):
        with mock.patch.object(self.ds, "losses", lambda net, b: net.forecast(b).sum((1, 2)) * float("nan")):
            self.assertEqual(self.run_child(), U.NUMERIC)
        r = C.read(self.record)
        self.assertEqual((r["stage"], r["fit_name"], r["level"], r["ratio"], r["epoch"], r["update"]), ("training loss", "Scratch_8", 8, 1.0, 1, 1))
        self.assertEqual(r["task"][:3], [self.T, "HMP2", "TPG"])
        self.assertFalse([p for p in U.folder(self.root, self.T, False).glob("fit_*")])

    def test_gradient(self):
        real = self.ds.losses

        def losses(net, b):                                                    # finite value, nonfinite gradient
            p = next(net.parameters())
            return real(net, b) + 0 * torch.sqrt((p * 0).abs().sum())
        with mock.patch.object(self.ds, "losses", losses):
            self.assertEqual(self.run_child(), U.NUMERIC)
        self.assertEqual(C.read(self.record)["stage"], "gradient")

    def test_validation_loss(self):
        with mock.patch.object(self.ds, "evaluate_loss", lambda net, vb: float("inf")):
            self.assertEqual(self.run_child(), U.NUMERIC)
        self.assertEqual(C.read(self.record)["stage"], "validation loss")

    def test_second_learning_rate_is_named(self):
        real, n = self.ds.fit_loop, [0]

        def second(net, b):
            return (float("nan") if n[0] else 1.0) * net.forecast(b).square().sum((1, 2))

        def fit_loop(*a, **k):
            out = real(*a, **k)
            n[0] += 1
            return out
        with mock.patch.object(self.ds, "losses", second), mock.patch.object(self.ds, "fit_loop", fit_loop):
            self.assertEqual(self.run_child(), U.NUMERIC)
        self.assertEqual(C.read(self.record)["ratio"], 0.1)

    def test_record_holds_no_loss_or_prediction(self):
        with mock.patch.object(self.ds, "evaluate_loss", lambda net, vb: float("nan")):
            self.run_child()
        self.assertEqual(set(C.read(self.record)), {"task", "stage", "message", "host", "job", "time", "fit_name", "repeat", "kind", "level",
                                                    "ratio", "epoch", "update"})

    def test_everything_else_keeps_its_own_failure(self):
        def outside(argv):
            raise FloatingPointError("nonfinite training loss")                # the same words, not from the fitting loop

        def other_place(argv):
            raise RuntimeError("The total norm of order 2.0 for gradients from `parameters` is non-finite, so it cannot be clipped.")
        for run, error in ((outside, FloatingPointError), (other_place, RuntimeError)):
            self.assertRaises(error, self.run_child, run=run)
        for what, value in (("losses", RuntimeError("x")), ("losses", ValueError("nonfinite training loss")), ("losses", MemoryError()),
                            ("losses", FloatingPointError("nonfinite training loss")), ("evaluate_loss", FloatingPointError("other")),
                            ("evaluate_loss", RuntimeError("The total norm of order 2.0 is non-finite, so it cannot be clipped"))):
            with mock.patch.object(self.ds, what, mock.Mock(side_effect=value)):
                self.assertRaises(type(value), self.run_child)
        self.assertFalse(self.record.exists())

    def test_gradient_error_outside_the_fitting_loop(self):
        def outside(argv):
            p = torch.nn.Parameter(torch.ones(2))
            p.grad = torch.tensor([float("nan"), 1.0])
            torch.nn.utils.clip_grad_norm_([p], 1.0, error_if_nonfinite=True)
        self.assertRaises(RuntimeError, self.run_child, run=outside)
        self.assertFalse(self.record.exists())

    def test_other_error_of_the_clipping_function(self):
        for message in ("something else", "The total norm of order 2.0 is fine", "x is non-finite, so it cannot be clipped"):
            space = {"__name__": "torch.nn.utils.clip_grad", "message": message}
            exec("def clip(*a, **k):\n    raise RuntimeError(message)", space)
            with mock.patch.object(torch.nn.utils, "clip_grad_norm_", space["clip"]):
                self.assertRaises(RuntimeError, self.run_child)
        space["message"] = "The total norm of order 2.0 for gradients is non-finite, so it cannot be clipped."
        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", space["clip"]):
            self.assertEqual(self.run_child(), U.NUMERIC)

    def test_wording_of_the_frozen_program(self):
        """The recognised messages must be the ones the frozen code and this library version raise."""
        text = Path(self.ds.__file__).read_text(encoding="utf-8")
        for message in ("nonfinite training loss", "nonfinite validation loss", "error_if_nonfinite=True"):
            self.assertEqual(text.count(message), 1)
        p = torch.nn.Parameter(torch.ones(2))
        p.grad = torch.tensor([float("nan"), 1.0])
        with self.assertRaises(RuntimeError) as e:
            torch.nn.utils.clip_grad_norm_([p], 1.0, error_if_nonfinite=True)
        self.assertTrue(str(e.exception).startswith(K.GRADIENT[0]) and K.GRADIENT[1] in str(e.exception))


class Real(unittest.TestCase):
    """Completion check against what the downstream program really writes (synthetic cohort, Scratch)."""

    @classmethod
    def setUpClass(cls):
        cls.ds, cls.T = C.module("downstream"), task(c="HMP2", m="TPG", r=0, f=0, s=0, source=None)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cls.patches = [mock.patch.object(cls.ds, "SENSITIVITY_LEVELS", (8,)), mock.patch.object(C.module("stats"), "LEVELS", {"HMP2": (8, 16)}),
                       mock.patch.object(C.module("freeze"), "formal_entry", lambda root, c, m: {"code": "x"})]
        for p in cls.patches:
            p.start()
        cohort, space, _ = C.module("test_unified").build(n_pool=40, n_down=110, taxa=8)
        go = lambda evaluate, repeat=0: cls.ds.execute(cls.root, cohort, space, "TPG", 0, 0, repeat, None, {"code": "x"}, levels=(8, 16) if evaluate else (8,),  # noqa: E731
                                                       patience=(1, 4), limit=(2, 8), evaluate=evaluate)
        cls.dry, cls.formal = go(False), go(True)
        cls.second = go(True, 1)
        C.write(cls.root / "manifest_HMP2.json", {"report": {"transform": space.digest(), "rosters": {
            "fingerprint": {"00": cls.formal["fingerprint"]}, "fits": {"00": {
                "validation": cls.formal["fits"]["Scratch|8"]["validation_sha256"],
                **{n: cls.formal["fits"][f"Scratch|{n}"]["roster_sha256"] for n in ("8", "16")}}}}}})

    @classmethod
    def tearDownClass(cls):
        for p in cls.patches:
            p.stop()
        cls.tmp.cleanup()

    def complete(self, dry, t=None):
        return U.Checker(self.root).complete(self.T if t is None else t, dry)

    def test_accepts_the_real_output(self):
        self.assertTrue(self.complete(True) and self.complete(False) and self.complete(False, self.T + U.PER_REPEAT))
        self.assertFalse(self.complete(False, self.T + 2 * U.PER_REPEAT))
        for a, n in ((self.formal, 4), (self.second, 2)):
            x = U.cost(a)
            self.assertEqual(x["trainings"], n)
            self.assertTrue(0 < x["rate"] < 60 and x["seconds"] > 0 and x["overhead"] > 0)
            self.assertAlmostEqual(x["seconds"], sum(v["seconds"] for v in a["fits"].values()), places=6)

    def test_rejects_every_changed_field(self):
        for dry, a in ((False, self.formal), (True, self.dry)):
            path = U.folder(self.root, self.T, dry) / "audit.json"
            keep = path.read_text()
            one = sorted(a["fits"])[0]
            changes = [{"cohort": "MSK"}, {"model": "M2"}, {"r": 1}, {"f": 1}, {"repeat": 1}, {"kind": "x"}, {"evaluated": dry}, {"entry": {}},
                       {"transform": "x"}, {"fingerprint": "x"}, {"fits": {k: v for k, v in a["fits"].items() if k != one}},
                       {"fits": {**a["fits"], one: {**a["fits"][one], "updates": 999}}}, {"fits": {**a["fits"], "Scratch|99": a["fits"][one]}}]
            changes.append({"archive_sha256": "x"})
            for change in changes:
                path.write_text(json.dumps({**a, **change}))
                with self.subTest(dry=dry, change=list(change)), self.assertRaises(ValueError):
                    self.complete(dry)
            path.write_text(keep)
            self.assertTrue(self.complete(dry))

    def test_rejects_other_rosters(self):
        path = self.root / "manifest_HMP2.json"
        keep = path.read_text()
        for key in ("8", "16", "validation"):
            m = json.loads(keep)
            m["report"]["rosters"]["fits"]["00"][key] = "x"
            path.write_text(json.dumps(m))
            with self.assertRaises(ValueError):
                self.complete(False)
        path.write_text(keep)
        self.assertTrue(self.complete(False))

    def test_rejects_missing_extra_and_changed_files(self):
        for dry in (False, True):
            d = U.folder(self.root, self.T, dry)
            for name in ("fit_Scratch_8.json", "weights_Scratch_8.pt") + (() if dry else ("predictions.npz",)):
                data = (d / name).read_bytes()
                (d / name).unlink()
                with self.subTest(name=name), self.assertRaises((ValueError, FileNotFoundError)):
                    self.complete(dry)
                (d / name).write_bytes(data)
            for name in ("fit_Scratch_99.json", "weights_Scratch_99.pt") + (("predictions.npz",) if dry else ()):
                (d / name).write_text("{}")
                with self.subTest(name=name), self.assertRaises(ValueError):
                    self.complete(dry)
                (d / name).unlink()
        path = U.folder(self.root, self.T, False) / "predictions.npz"
        data = path.read_bytes()
        path.write_bytes(data + b"x")
        self.assertRaises(ValueError, self.complete, False)
        path.write_bytes(data)
        self.assertTrue(self.complete(False))


class FakeQueue(E.Queue):
    """Accepts jobs; can fail before (`refuse`) or after (`mute`) accepting the n-th submission."""

    def __init__(self, mode):
        super().__init__(mode, None)
        self.sent, self.rows, self.records, self.refuse, self.mute, self.hidden, self.hook = [], {}, {}, set(), set(), False, None
        self.deny, self.final, self.lost = set(), True, set()

    def live(self):
        return {} if self.hidden else dict(self.rows)

    def ended(self, job):
        return self.final

    def accounted(self, unit, part, since):
        return {j for j, (x, t) in self.records.items() if x == self.name(unit, part) and t >= since and not self.hidden}

    def submit(self, cmd):
        n = len(self.sent) + 1
        if self.hook:
            self.hook()
        if n in self.deny:
            self.deny.discard(n)
            raise subprocess.CalledProcessError(1, "sbatch", "", "sbatch: error: Batch job submission failed: Invalid partition name specified")
        if n in self.refuse:
            self.refuse.discard(n)
            raise subprocess.CalledProcessError(1, "sbatch")
        self.sent.append(cmd)
        label = next(c for c in cmd if c.startswith("--job-name=")).split("=")[1]
        job = str(1000 + n)
        self.rows[job] = int(label.split("_")[1]), int(label.split("_")[2]), "PENDING"
        self.records[job] = label, time.time()
        if n in self.mute:
            raise subprocess.TimeoutExpired("sbatch", 1)
        return job


def label_of(cmd):
    return next(c for c in cmd if c.startswith("--job-name=")).split("=")[1]


class Submission(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root, self.done, self.clock, self.parts, self.now = Path(self.dir.name), set(), 0.0, 1, 1
        self.gate = mock.Mock(return_value=([], set(), True))
        for p in (mock.patch.object(PS, "check_inputs", lambda root: None), mock.patch.object(PG, "gate", self.gate),
                  mock.patch.object(U, "resources", lambda root, mode, unit, long=False: ("long", 150, 1) if long else ("medium", 12, self.parts)),
                  mock.patch.object(U, "credential", lambda root, mode: {"mode": mode, "now": self.now}),
                  mock.patch.object(U.Checker, "complete", lambda s, t, dry: (t, dry) in self.done)):
            p.start()
            self.addCleanup(p.stop)
        self.fresh()

    def fresh(self, mode="dry"):
        self.mode, self.q, self.clock = mode, FakeQueue(mode), 0.0
        path = U.base(self.root, mode) / "ledger.jsonl"
        if path.exists():
            path.unlink()

    def go(self, mode=None, extra=None, go=True, long=False):
        return quiet(S.submit, self.root, mode or self.mode, extra, go, self.q, long)[1]

    def absent(self, unit, part):
        E.absent(self.root, self.mode, unit, part, self.q, "looked", lambda: time.time() + self.clock)

    def dry_done(self):
        self.done |= {(t, True) for t in DRY}

    def lines(self):
        return [json.loads(x) for x in (U.base(self.root, self.mode) / "ledger.jsonl").read_text().splitlines()]

    def check_all(self, n):
        want = [(u, p) for u in range(n) for p in range(1, self.parts + 1)]
        book = E.ledger(self.root, self.mode)
        self.assertEqual(sorted(book), want)
        self.assertEqual(sorted(label_of(c) for c in self.q.sent), sorted(self.q.name(u, p) for u, p in want))
        self.assertEqual({r["job"] for r in book.values()}, set(self.q.rows))
        for cmd in self.q.sent:
            u, p = int(label_of(cmd).split("_")[1]), int(label_of(cmd).split("_")[2])
            before = ":".join(book[u, k]["job"] for k in range(1, p))
            self.assertEqual([c for c in cmd if c.startswith("--dependency")], [f"--dependency=afterany:{before}"] if before else [])
            self.assertIn(f"--mode {self.mode} --unit {u} ", cmd[-1])
            self.assertEqual("--last" in cmd[-1], p == self.parts)

    def test_last_of_three_waits_for_the_job_still_in_the_queue(self):
        self.parts = 3
        self.interrupted(3, 0, 3)
        self.q.rows.pop("1001")                                                # part 1 has ended, part 2 works
        self.interrupted(4, 1, 1)
        self.assertEqual(label_of(self.q.sent[2]), self.q.name(0, 3))
        self.assertIn("--dependency=afterany:1002", self.q.sent[2])

    def interrupted(self, n, unit, part):
        """The n-th submission is refused; the operator records it as absent."""
        self.q.deny = {n}
        self.assertRaises(subprocess.CalledProcessError, self.go)
        self.clock = E.SETTLE + 1
        self.absent(unit, part)
        self.clock = 0.0

    def test_gates(self):
        self.gate.return_value = ([], set(), False)
        for mode in ("dry", "formal"):
            for go in (False, True):
                self.assertRaises(ValueError, self.go, mode, None, go)
        self.gate.return_value = ([], set(), True)
        self.assertRaises(ValueError, self.go, "formal")
        self.done = {(t, True) for t in DRY[:-1]} | {(t, False) for t in DRY}
        self.assertRaises(ValueError, self.go, "formal")
        self.assertEqual(self.q.sent, [])

    def test_nothing_is_submitted_without_go(self):
        out = self.go(go=False)
        self.assertEqual((self.q.sent, (self.root / "submit_down").exists(), out.count("sbatch")), ([], False, 20))

    def test_dry_and_formal(self):
        self.go()
        self.check_all(20)
        self.go()
        self.check_all(20)
        self.dry_done()
        self.fresh("formal")
        self.go()
        self.check_all(300)
        self.assertEqual({c for c in self.q.sent[0] if "dependency" in c}, set())

    def test_several_jobs_per_unit_are_chained(self):
        self.dry_done()
        self.fresh("formal")
        self.parts = 3
        self.go()
        self.check_all(300)

    def test_denied_submission_is_completed_after_the_operator_looked(self):
        for parts in (1, 2):
            self.parts = parts
            for n in (1, 2, 3, 20):
                with self.subTest(n=n, parts=parts):
                    self.fresh()
                    self.q.deny = {n}
                    self.assertRaises(subprocess.CalledProcessError, self.go)
                    self.assertEqual((len(self.q.sent), self.lines()[-1]["event"]), (n - 1, "intent"))
                    self.assertRaises(ValueError, self.go)
                    self.assertEqual(len(self.q.sent), n - 1)
                    last = self.lines()[-1]
                    self.clock = E.SETTLE + 1
                    self.absent(last["unit"], last["part"])
                    self.go()
                    self.check_all(20)

    def test_unknown_answer_is_never_sent_again_on_its_own(self):
        """The case of the review: accepted, but neither the queue nor the accounting shows the job yet."""
        for n in (1, 2, 20):
            for accepted in (False, True):
                with self.subTest(n=n, accepted=accepted):
                    self.fresh()
                    (self.q.mute if accepted else self.q.refuse).add(n)
                    self.assertRaises((subprocess.CalledProcessError, subprocess.TimeoutExpired), self.go)
                    sent = len(self.q.sent)
                    keep = dict(self.q.rows), dict(self.q.records)
                    for k in [k for k, v in self.q.rows.items() if v[0] == n - 1]:
                        del self.q.rows[k], self.q.records[k]
                    for clock in (0, E.SETTLE + 1, 1e9):
                        self.clock = clock
                        with mock.patch.object(E.time, "time", lambda c=clock: 2e9 + c):
                            self.assertRaises(ValueError, self.go)
                        self.assertEqual(len(self.q.sent), sent)
                    if accepted:                                               # it becomes visible later: adopted, sent once
                        self.q.rows, self.q.records = keep
                        self.go()
                        self.check_all(20)

    def test_operator_states_that_a_job_does_not_exist(self):
        self.q.refuse = {3}
        self.assertRaises(subprocess.CalledProcessError, self.go)
        self.assertRaises(ValueError, self.absent, 2, 1)                       # too early
        self.clock = E.SETTLE + 1
        rows, records = dict(self.q.rows), dict(self.q.records)
        for unit, part in ((0, 1), (2, 2), (9, 1)):                            # answered or never sent
            self.assertRaises(ValueError, self.absent, unit, part)
        self.q.rows.clear()
        self.q.records.clear()
        self.assertRaises(ValueError, self.absent, 0, 1)                       # answered; the scheduler has forgotten it
        self.q.rows.update(rows)
        self.q.records.update(records)
        self.q.rows["77"] = 2, 1, "COMPLETING"
        self.assertRaises(ValueError, self.absent, 2, 1)
        del self.q.rows["77"]
        self.q.records["78"] = self.q.name(2, 1), time.time()
        self.assertRaises(ValueError, self.absent, 2, 1)
        del self.q.records["78"]
        self.q.live = mock.Mock(side_effect=subprocess.CalledProcessError(1, "squeue"))
        self.assertRaises(subprocess.CalledProcessError, self.absent, 2, 1)
        del self.q.live
        self.assertEqual(self.lines()[-1]["event"], "intent")
        with E.alone(self.root):
            self.assertRaises(RuntimeError, self.absent, 2, 1)
        self.absent(2, 1)
        self.assertEqual((self.lines()[-1]["event"], self.lines()[-1]["reason"]), ("absent", "looked"))
        self.go()
        self.check_all(20)

    def test_accepted_submission_without_answer_is_adopted_once(self):
        for n in (1, 2, 20):
            for started in (False, True):
                with self.subTest(n=n, started=started):
                    self.fresh()
                    self.q.mute = {n}
                    self.assertRaises(subprocess.TimeoutExpired, self.go)
                    if started:
                        self.q.rows.pop(str(1000 + n))
                    self.go()
                    self.assertEqual(len({label_of(c) for c in self.q.sent}), len(self.q.sent))
                    self.assertEqual((len(self.q.sent), [r["event"] for r in self.lines()]), (20, ["intent", "job"] * 20))

    def test_job_that_only_the_queue_knows_is_adopted(self):
        self.q.mute = {1}
        self.assertRaises(subprocess.TimeoutExpired, self.go)
        self.q.records.clear()
        self.go()
        self.check_all(20)

    def test_invisible_or_ambiguous_submissions_are_refused(self):
        self.q.mute = {1}
        self.assertRaises(subprocess.TimeoutExpired, self.go)
        self.q.hidden = True
        self.assertRaises(ValueError, self.go)
        self.q.hidden = False
        self.q.records["999"] = self.q.name(0, 1), time.time()
        self.q.rows.clear()
        for clock in (0.0, E.SETTLE + 1):
            self.clock = clock
            self.assertRaises(ValueError, self.go)
        self.assertEqual((len(self.q.sent), len(self.lines())), (1, 1))

    def test_killed_between_submissions(self):
        real, count = E.note, [0]

        def note(root, mode, event, *a, **k):
            count[0] += 1
            if count[0] == 6:
                raise KeyboardInterrupt
            real(root, mode, event, *a, **k)
        with mock.patch.object(E, "note", note):
            self.assertRaises(KeyboardInterrupt, self.go)
        self.assertEqual((len(self.q.sent), len(self.lines())), (3, 5))
        self.go()
        self.check_all(20)

    def test_part_two_after_part_one_has_left_the_queue(self):
        """Without a dependency only if the accounting confirms the end; a job being cleaned up is still waited for."""
        self.parts = 2
        self.interrupted(2, 0, 2)
        self.q.rows["1001"] = 0, 1, "COMPLETING"
        self.interrupted(3, 1, 1)
        self.assertEqual([c for c in self.q.sent[1] if c.startswith("--dependency")], ["--dependency=afterany:1001"])
        self.fresh()
        self.interrupted(2, 0, 2)
        self.q.rows.clear()
        self.q.final = False
        self.assertRaises(ValueError, self.go)
        self.assertEqual((len(self.q.sent), self.lines()[-1]["event"]), (1, "absent"))
        self.q.final = True
        self.go()
        self.assertFalse([c for c in self.q.sent[1] if c.startswith("--dependency")])

    def test_complete_and_stopped_units_are_skipped(self):
        self.done.add((DRY[4], True))
        C.write(U.marker(self.root, "dry", "stop", 5), {"reason": "x"})
        out = self.go()
        self.assertEqual({int(label_of(c).split("_")[1]) for c in self.q.sent}, set(range(20)) - {4, 5})
        self.assertIn("skipped: stopped", out)
        self.assertIn("skipped: complete", out)

    def sent(self):
        return [int(label_of(c).split("_")[1]) for c in self.q.sent]

    def test_later_repeats_are_released_only_after_repeat_0(self):
        self.dry_done()
        self.fresh("formal")
        self.done |= {(0, False), (1, False), (601, False), (2, False), (302, False), (602, False)}
        self.go()
        self.assertEqual(sorted(self.sent()), sorted(set(range(300)) - {0, 1, 2} | {300, 600, 301}))
        self.done |= {(5, False)}
        self.go()
        self.assertEqual(sorted(self.sent()[-2:]), [305, 605])
        self.go()
        self.assertEqual(len(self.sent()), 300 - 3 + 3 + 2)

    def test_the_plan_holds_every_unit_whatever_was_submitted_or_finished(self):
        self.dry_done()
        self.fresh("formal")
        size = {4: ("long", 150, 2), 301: ("medium", 48, 3)}
        with mock.patch.object(U, "resources", lambda root, mode, unit, long=False: size.get(unit, ("short", 2, 1))),                 mock.patch.object(U.Checker, "complete", side_effect=AssertionError("a result was read")):
            plan = S.plan(self.root, "formal")
        self.assertEqual(len(plan), 900 + 1 + 2)
        self.assertEqual(plan[:3], [(4, 1, False), (4, 2, True), (0, 1, True)])
        self.assertEqual([x[0] for x in plan[300:305]], [299, 301, 301, 301, 300])
        self.assertEqual(sorted({x[0] for x in plan}), list(range(900)))
        self.assertEqual([(u, p) for u, p, _ in plan if u == 301], [(301, 1), (301, 2), (301, 3)])

    def test_a_failed_check_of_repeat_0_submits_nothing(self):
        self.dry_done()
        self.fresh("formal")

        def complete(checker, t, dry):
            if not dry and t == 150:
                raise ValueError("foreign")
            return dry
        with mock.patch.object(U.Checker, "complete", complete):
            self.assertRaisesRegex(ValueError, "foreign", self.go)
        self.assertEqual(self.q.sent, [])

    def test_longest_units_go_first_and_repeat_0_before_the_others(self):
        self.dry_done()
        self.fresh("formal")
        self.done |= {(1, False), (2, False)}
        size = {4: ("long", 150, 2), 9: ("medium", 48, 3), 301: ("long", 150, 9)}
        with mock.patch.object(U, "resources", lambda root, mode, unit, long=False: size.get(unit, ("short", 2, 1))):
            self.go()
        units = list(dict.fromkeys(self.sent()))
        self.assertEqual(units[:3], [4, 9, 0])
        self.assertEqual(units[3:298], [u for u in range(300) if u not in (1, 2, 4, 9, 0)])
        self.assertEqual(units[298:], [301, 302, 601, 602])
        self.assertEqual(self.sent().count(301), 9)

    def test_inconsistent_ledger_is_refused(self):
        rows = {"i": {"event": "intent", "unit": 3, "part": 1, "time": 0}, "j": {"event": "job", "unit": 3, "part": 1, "job": "5"}}
        U.base(self.root, "dry").mkdir(parents=True)
        rows["r"], rows["a"] = ({"event": e, "unit": 3, "part": 1} for e in ("refused", "absent"))
        for order in ("j", "ijj", "iji", "ii", "r", "a", "ir", "ijr", "ija", "iaj", "iaa"):
            (U.base(self.root, "dry") / "ledger.jsonl").write_text("".join(json.dumps(rows[k]) + "\n" for k in order))
            self.assertRaises(ValueError, E.ledger, self.root, "dry")
        for order, want in (("ia", {}), ("iaij", {(3, 1): {"job": "5", "time": 0}}), ("i", {(3, 1): {"job": None, "time": 0}})):
            (U.base(self.root, "dry") / "ledger.jsonl").write_text("".join(json.dumps(rows[k]) + "\n" for k in order))
            self.assertEqual(E.ledger(self.root, "dry"), want)

    def test_stage_is_opened_by_the_first_submission_only(self):
        path = U.base(self.root, "dry") / "credential.json"
        self.go(go=False)
        self.assertFalse(path.exists())
        self.go()
        self.assertEqual(C.read(path), {"mode": "dry", "now": 1})
        self.now = 2
        self.assertRaises(ValueError, self.go)
        self.assertEqual((C.read(path)["now"], len(self.q.sent)), (1, 20))

    def test_second_process_is_refused_while_the_first_submits(self):
        seen = []

        def rival():
            self.q.hook = None
            for mode in ("dry", "formal"):                                     # the lock covers both stages
                self.dry_done()
                try:
                    S.submit(self.root, mode, None, True, self.q)
                except RuntimeError as e:
                    seen.append(str(e))
            self.done.clear()
        self.q.hook = rival
        self.go()
        self.assertEqual((len(seen), len(self.q.sent)), (2, 20))
        self.assertFalse((self.root / "submit_down" / "submitting").exists())

    def test_many_simultaneous_processes_submit_every_part_once(self):
        real, lock, results = self.q.submit, threading.Lock(), []

        def slow(cmd):
            time.sleep(0.002)
            with lock:
                return real(cmd)
        self.q.submit = slow

        def one():
            try:
                S.submit(self.root, "dry", None, True, self.q)
                results.append("ok")
            except RuntimeError:
                results.append("refused")
        with redirect_stdout(io.StringIO()):
            threads = [threading.Thread(target=one) for _ in range(6)]
            [x.start() for x in threads]
            [x.join(60) for x in threads]
        self.assertEqual(len(results), 6)
        self.assertIn("ok", results)
        self.check_all(20)

    def test_separate_processes_exclude_each_other(self):
        code = ("import sys,pathlib;from submission.unified_abc_v1_down import engine as E\n"
                "try:\n with E.alone(pathlib.Path(sys.argv[1])): pass\nexcept RuntimeError: sys.exit(9)")
        run = lambda: subprocess.call([sys.executable, "-B", "-c", code, str(self.root)])  # noqa: E731
        with E.alone(self.root):
            self.assertEqual(run(), 9)
        self.assertEqual(run(), 0)

    def test_lock_is_released_after_an_error(self):
        self.q.refuse = {1}
        self.assertRaises(subprocess.CalledProcessError, self.go)
        self.assertFalse((self.root / "submit_down" / "submitting").exists())

    def test_unknown_jobs_and_a_silent_queue_are_refused(self):
        self.q.rows["55"] = 7, 1, "RUNNING"
        self.assertRaises(ValueError, self.go)
        self.q.live = mock.Mock(side_effect=subprocess.CalledProcessError(1, "squeue"))
        self.assertRaises(subprocess.CalledProcessError, self.go)
        self.assertEqual(self.q.sent, [])

    def test_extra_job(self):
        self.assertRaises(ValueError, self.go, None, 3)
        self.go()
        self.assertRaises(ValueError, self.go, None, 3)                        # still in the queue
        self.q.rows.clear()
        self.q.rows["1004"] = 3, 1, "COMPLETING"
        self.assertRaises(ValueError, self.go, None, 3)
        self.q.rows.clear()
        self.q.final = False
        self.assertRaises(ValueError, self.go, None, 3)                        # left the queue, end not confirmed
        self.q.final = True
        C.write(U.marker(self.root, "dry", "stop", 3), {"reason": "x"})
        self.assertRaises(ValueError, self.go, None, 3)
        U.marker(self.root, "dry", "stop", 3).unlink()
        self.done.add((DRY[3], True))
        self.assertRaises(ValueError, self.go, None, 3)
        self.done.clear()
        self.q.deny = {21}
        self.assertRaises(subprocess.CalledProcessError, self.go, None, 3)
        self.clock = E.SETTLE + 1
        self.absent(3, 2)
        self.clock = 0.0
        self.go(None, 3, long=True)
        self.assertEqual((label_of(self.q.sent[20]), len(self.q.sent)), (self.q.name(3, 2), 21))
        self.assertIn("--last", self.q.sent[20][-1])
        self.assertIn("--partition=long", self.q.sent[20])
        self.assertIn("--wall 150", self.q.sent[20][-1])

    def test_extra_with_an_unanswered_submission(self):
        self.go()
        self.q.rows.clear()
        self.q.refuse = {21}
        self.assertRaises(subprocess.CalledProcessError, self.go, None, 3)
        self.assertRaises(ValueError, self.go, None, 3)
        self.assertEqual(len(self.q.sent), 20)

    def test_repetition_after_a_nonfinite_value_avoids_the_node(self):
        self.go()
        self.q.rows.clear()
        C.write(U.numeric_path(self.root, "dry", DRY[3]), {"host": "c0148"})
        self.go(None, 3)
        self.assertIn("--exclude=c0148", self.q.sent[20])
        self.q.rows.clear()
        self.assertFalse([c for c in S.command(self.root, "dry", 4, 2, None, True) if c.startswith("--exclude")])
        C.write(U.numeric_path(self.root, "dry", DRY[3]), {"host": "c0150"})
        self.assertRaises(ValueError, self.go, None, 3)                        # persistent

    def test_clear_sets_the_marker_aside(self):
        self.assertRaises(ValueError, S.clear, self.root, "dry", 3, "why")
        for n in (1, 2):
            C.write(U.marker(self.root, "dry", "stop", 3), {"reason": "x"})
            S.clear(self.root, "dry", 3, "node lost")
            r = C.read(U.base(self.root, "dry") / f"cleared_003_{n}.json")
            self.assertEqual((r["reason"], r["cleared"], U.marker(self.root, "dry", "stop", 3).exists()), ("x", "node lost", False))
        for host in ("c1", "c2"):
            C.write(U.numeric_path(self.root, "dry", DRY[3]), {"host": host})
        C.write(U.marker(self.root, "dry", "stop", 3), {"reason": "x"})
        self.assertRaises(ValueError, S.clear, self.root, "dry", 3, "why")
        self.assertTrue(U.marker(self.root, "dry", "stop", 3).exists())

    def test_job_settings(self):
        self.go()
        for part in ("--constraint=intel", "--cpus-per-task=2", "--mem=16G", "--partition=medium", "--time=12:00:00", "--requeue", "--open-mode=append"):
            self.assertIn(part, self.q.sent[0])
        for part in ("OMP_NUM_THREADS=2", "MKL_NUM_THREADS=2", "MKL_CBWR=AVX2", "ATEN_CPU_CAPABILITY=avx2", "--wall 12", "--start $START",
                     "submission.unified_abc_v1_down.driver"):
            self.assertIn(part, self.q.sent[0][-1])

    def test_names_do_not_collide(self):
        self.assertEqual(len({E.Queue(m, None).name(0, 1) for m in U.MODES} | {"u1p_00_1"}), 3)
        text = "1|u1d_003_1|RUNNING\n2|u1y_003_1|RUNNING\n3|u1p_03_1|RUNNING\n4|my server|RUNNING\n5|u1d_004_1|COMPLETING\n6|u1d_x_1|RUNNING\n"
        self.assertEqual(E.Queue("formal", lambda cmd: text).live(), {"1": (3, 1, "RUNNING"), "5": (4, 1, "COMPLETING")})
        self.assertEqual(E.Queue("dry", lambda cmd: text).live(), {"2": (3, 1, "RUNNING")})

    def test_no_wording_of_sbatch_counts_as_a_refusal(self):
        """Every failure leaves the submission open, whatever the scheduler writes."""
        for text in ("sbatch: error: Batch job submission failed: Invalid partition name specified",
                     "sbatch: error: Batch job submission failed: Job violates accounting/QOS policy",
                     "sbatch: error: Batch job submission failed: Some failure of the site that nobody listed",
                     "sbatch: error: Batch job submission failed: Socket timed out on send/recv operation", "", None):
            with self.subTest(text=text):
                self.fresh()
                self.q.submit = mock.Mock(side_effect=subprocess.CalledProcessError(1, "sbatch", "", text))
                self.assertRaises(subprocess.CalledProcessError, self.go)
                self.assertEqual([r["event"] for r in self.lines()], ["intent"])
                self.assertEqual(E.ledger(self.root, "dry"), {(0, 1): {"job": None, "time": mock.ANY}})
                self.q.submit.reset_mock(side_effect=True)
                self.assertRaises(ValueError, self.go)
                self.assertFalse(self.q.submit.called)
        for answer in ("", "Submitted batch job", "slow;"):
            with self.subTest(answer=answer):
                self.fresh()
                self.q.call = lambda cmd, a=answer: a
                with mock.patch.object(FakeQueue, "submit", E.Queue.submit):
                    self.assertRaises(ValueError, self.go)
                self.assertEqual([r["event"] for r in self.lines()], ["intent"])

    def test_scheduler_error_is_shown(self):
        def call(cmd):
            raise subprocess.CalledProcessError(1, "sbatch", "", "sbatch: error: what happened\n")
        with redirect_stdout(io.StringIO()) as out, self.assertRaises(subprocess.CalledProcessError):
            E.Queue("dry", call).submit([])
        self.assertIn("what happened", out.getvalue())
        self.assertEqual(E.Queue("dry", lambda cmd: "77;cluster\n").submit([]), "77")

    def test_confirmed_end(self):
        for text, want in (("5|COMPLETED\n", True), ("5|FAILED\n", True), ("5|CANCELLED by 12\n", True), ("5|TIMEOUT\n", True),
                           ("5|RUNNING\n", False), ("5|PENDING\n", False), ("5|COMPLETING\n", False), ("5|REQUEUED\n", False), ("", False),
                           ("6|COMPLETED\n", False), ("5|NODE_FAIL\n", True)):
            self.assertEqual(E.Queue("dry", lambda cmd, text=text: text).ended("5"), want, text)

    def test_command_line(self):
        for argv in (["extra"], ["extra", "--unit", "1"], ["extra", "--mode", "dry"], ["dry", "--unit", "1"], ["formal", "--mode", "formal"], ["early"],
                     ["dry", "--long"], ["absent", "--mode", "dry", "--unit", "1", "--part", "1"], ["clear", "--mode", "dry", "--unit", "1"],
                     ["absent", "--mode", "dry", "--unit", "1", "--reason", "x"], ["dry", "--part", "1"], ["dry", "--reason", "x"],
                     ["extra", "--mode", "dry", "--unit", "1", "--part", "1"], ["clear", "--mode", "dry", "--unit", "1", "--part", "1", "--reason", "x"]):
            with self.subTest(argv=argv), mock.patch.object(sys, "stderr", io.StringIO()), self.assertRaises(SystemExit):
                S.main(argv)
        with mock.patch.object(S, "submit") as f:
            S.main(["dry"])
            S.main(["formal", "--go"])
            S.main(["extra", "--mode", "formal", "--unit", "7", "--go"])
            S.main(["extra", "--mode", "dry", "--unit", "7", "--go", "--long"])
        self.assertEqual([(*c[0], c[1]["long"]) for c in f.call_args_list], [(C.ROOT, "dry", None, False, False), (
            C.ROOT, "formal", None, True, False), (C.ROOT, "formal", 7, True, False), (C.ROOT, "dry", 7, True, True)])
        with mock.patch.object(E, "absent") as f, mock.patch.object(S, "clear") as g:
            S.main(["absent", "--mode", "dry", "--unit", "1", "--part", "2", "--reason", "x"])
            S.main(["clear", "--mode", "formal", "--unit", "3", "--reason", "y"])
        self.assertEqual((f.call_args[0][:4], f.call_args[0][5]), ((C.ROOT, "dry", 1, 2), "x"))
        self.assertEqual(g.call_args[0], (C.ROOT, "formal", 3, "y"))


class Gate(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root, self.done, self.bad, self.seconds = Path(self.dir.name), set(), set(), {}

        def complete(checker, t, dry):
            if t in self.bad:
                raise ValueError("foreign")
            return t in self.done
        for p in (mock.patch.object(C, "ROOT", self.root), mock.patch.object(U.Checker, "complete", complete),
                  mock.patch.object(U, "budget", lambda root, i: (2.0, 0.7)), mock.patch.object(G.C, "read", self.read),
                  mock.patch.object(U, "cost", lambda a: {"seconds": a, "overhead": 10.0, "trainings": 4, "at_limit": 1, "rate": 1.0})):
            p.start()
            self.addCleanup(p.stop)

    def read(self, path):
        if "submit_down" in str(path):
            return json.loads(Path(path).read_text())
        return self.seconds.get(Path(path).parent.name, 100.0)

    def run_gate(self, mode, live=None, sacct=""):
        q = FakeQueue(mode)
        q.rows, q.call = live or {}, lambda cmd: sacct
        return quiet(G.main, [mode], q)

    def test_dry_needs_all_20(self):
        self.done = set(DRY[:-1])
        code, out = self.run_gate("dry")
        self.assertEqual(code, 1)
        self.assertIn("NOT COMPLETE 19 of 20", out)
        self.assertIn("open without a job in the queue: [19]", out)
        self.assertNotIn("open without a job", self.run_gate("dry", {"9": (19, 1, "RUNNING")})[1])
        self.done = set(DRY)
        code, out = self.run_gate("dry")
        self.assertEqual(code, 0)
        self.assertIn("COMPLETE 20 of 20", out)
        self.assertIn("at the update limit 20 of 80", out)
        self.assertIn("2.0 h for the longest, 1800 h together (2 CPUs each), longest single fit 0.7 h", out)

    def test_formal_needs_all_900(self):
        self.done = set(range(900)) - {899}
        self.assertEqual(self.run_gate("formal")[0], 1)
        self.done = set(range(900))
        code, out = self.run_gate("formal")
        self.assertEqual(code, 0)
        self.assertIn("The frozen report must pass its own checks", out)
        self.bad = {5}
        code, out = self.run_gate("formal")
        self.assertEqual(code, 1)
        self.assertIn("INVALID", out)

    def test_foreign_folders(self):
        self.done = set(range(900))
        names = ["HMP2_M2_r0_f0_dry_scratch_0", "HMP2_M2_r0_f0_scratch_0"]
        for n in names:
            (self.root / "downstream" / n).mkdir(parents=True)
        self.assertEqual((self.run_gate("formal")[0], self.run_gate("dry")[0]), (0, 0))
        (self.root / "downstream" / "HMP2_M2_r0_f0_main_D_0").mkdir()
        self.assertEqual((self.run_gate("formal")[0], self.run_gate("dry")[0]), (1, 0))
        (self.root / "downstream" / "HMP2_M2_r0_f0_main_D_0").rmdir()
        (self.root / "downstream" / "HMP2_M2_r1_f0_dry_scratch_0").mkdir()
        self.assertEqual((self.run_gate("formal")[0], self.run_gate("dry")[0]), (0, 1))

    def test_stopped_units_are_named(self):
        U.marker(self.root, "formal", "stop", 2).parent.mkdir(parents=True)
        U.marker(self.root, "formal", "stop", 2).write_text(json.dumps({"reason": "why"}))
        out = self.run_gate("formal")[1]
        self.assertEqual(out.count("STOPPED | why"), 1)
        self.assertIn("units that are open without a job in the queue: [0, 1, 3, 4", out)
        self.assertIn("units waiting for their repeat 0: 598", out)
        self.done = {5}
        out = self.run_gate("formal")[1]
        self.assertIn("units waiting for their repeat 0: 596", out)
        self.assertIn("299, 305, 605]", out)
        self.assertIn("units that cannot start because their repeat 0 failed: [302, 602]", out)
        self.assertNotIn("lock", out)
        (self.root / "submit_down" / "submitting").mkdir()
        self.assertIn("the submission lock is held", self.run_gate("formal")[1])

    def test_nonfinite_tasks_are_named(self):
        self.done = set(range(900)) - {5, 6}
        for t, n in ((5, 1), (6, 2), (7, 1)):
            for k in range(n):
                C.write(U.numeric_path(self.root, "formal", t), {"host": f"c{k}", "stage": "gradient", "fit_name": "Scratch_8"})
        code, out = self.run_gate("formal")
        self.assertEqual(code, 1)
        self.assertEqual(out.count("| PERSISTENT NONFINITE | gradient of Scratch_8 on c0; gradient of Scratch_8 on c1"), 1)
        self.assertEqual(out.count("| NONFINITE, REPETITION OPEN | gradient of Scratch_8 on c0"), 1)
        self.assertEqual(out.count("| complete | gradient of Scratch_8 on c0"), 1)            # repeated with success: disclosed

    def test_unanswered_submissions_are_named(self):
        E.note(self.root, "formal", "intent", 4, 1)
        self.assertIn("submission without an answer: unit 4 part 1", self.run_gate("formal")[1])

    def test_memory_and_wall_time(self):
        same = [u for u, (t, *_) in enumerate(U.units("formal")) if U.jobs()[t][:2] == ("MSK", "M2") and U.jobs()[t][5] is None][:3]
        for k, u in enumerate(same):
            E.note(self.root, "formal", "intent", u, 1)
            E.note(self.root, "formal", "job", u, 1, job=str(50 + k))
        E.note(self.root, "formal", "intent", same[2], 2)
        E.note(self.root, "formal", "job", same[2], 2, job="60")
        text = "50|3600|\n50.batch|3600|3145728K\n51|3600|\n51.batch|3600|5G\n52|7200|\n60|3601|\n60.batch|1|2048M\n60.extern|1|\n"
        out = self.run_gate("formal", sacct=text)[1]
        self.assertIn("jobs 5.00 h, largest memory 5.00 of 16 GiB", out)
        self.assertEqual(out.count("slow unit"), 1)
        self.assertIn(f"slow unit {same[2]} MSK M2", out)
        self.assertNotIn("slow unit", self.run_gate("formal", sacct=text.replace("60|3601", "60|3599"))[1])

    def test_slow_tasks_within_their_kind(self):
        self.done = set(range(900))
        t = task(c="MSK", m="M2", r=1, f=2, s=1, source=("main", "A"))
        self.seconds[U.folder(self.root, t, False).name] = 301.0
        out = self.run_gate("formal")[1]
        self.assertEqual(out.count("slow task"), 1)
        self.assertIn(f"slow task {t} MSK M2 r1 f2 main_A s1 3.0 times", out)
        for i, j in enumerate(U.jobs()):                                       # other kinds of task may differ by any factor
            if j[:2] == ("HMP2", "M2"):
                self.seconds[U.folder(self.root, i, False).name] = 5000.0
        self.assertEqual(self.run_gate("formal")[1].count("slow task"), 1)
        self.seconds[U.folder(self.root, t, False).name] = 299.0
        self.assertNotIn("slow task", self.run_gate("formal")[1])

    def test_output_never_holds_errors_or_losses(self):
        for f in ("units", "driver", "engine", "gate", "submit", "child"):
            text = (Path(__file__).parent / f"{f}.py").read_text(encoding="utf-8")
            for word in ("best_val", "joint_score", "mse", "recompute(", "np.load", "predictions.npz\")[", "trace"):
                self.assertNotIn(word, text.replace("traceback", ""), f)


if __name__ == "__main__":
    unittest.main()
