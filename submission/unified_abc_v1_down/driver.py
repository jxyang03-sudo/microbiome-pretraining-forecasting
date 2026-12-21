"""One Slurm job of one downstream unit: its tasks one after the other, fit by fit resumable.

  exit 0   every task of the unit is complete and valid
  exit 75  time used up or scheduler silent; the next job continues with the stored fits
  exit 76  a fit ended with a nonfinite loss or gradient; recorded, one unchanged repetition on another node is allowed
  exit 1   needs attention; `stop_XXX.json` states why and later jobs of the unit refuse to start
  exit 3   another job works on this unit; nothing was started and nothing was marked
  exit 4   the stage is not open or this job is not part of it; nothing was started and nothing was marked
  exit 5   the repetition after a nonfinite value needs another node; nothing was started and nothing was marked
"""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from submission.unified_abc_v1 import common as C
from . import engine, units as U


class Job:
    TRIES, PAUSE = 10, 60

    def __init__(self, root, mode, unit, start, wall):
        self.root, self.mode, self.unit, self.dry = Path(root), mode, unit, mode == "dry"
        self.start, self.wall, self.id, self.host = start, wall, os.environ.get("SLURM_JOB_ID"), socket.gethostname()
        self.tasks, self.checker, self.queue = U.units(mode)[unit], U.Checker(root), engine.Queue(mode)

    def now(self):
        return time.time()

    def rest(self):
        time.sleep(self.PAUSE)

    def ask(self, question):
        for k in range(self.TRIES):
            if k:
                self.rest()
            try:
                answer = question()
                if answer is not None:
                    return answer
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        return None

    def entitled(self):
        """None if this job may work: the stage was opened by the submission, nothing it builds on changed, the ledger holds the job."""
        for k in range(self.TRIES):
            if k:
                self.rest()
            try:
                return U.entitled(self.root, self.mode, self.unit, self.id, engine.ledger(self.root, self.mode))
            except U.NotYet:
                last = "the job was not entered in the ledger in time"
            except (OSError, ValueError) as e:                  # a shared file system may be briefly unreadable
                last = f"the ledger or the inputs of the stage cannot be read: {e!r}"
        return last

    def deadline(self):
        """End of this allocation from the scheduler, never later than start + requested time; None if it does not answer."""
        end = self.ask(lambda: self.queue.end_time(self.id)) if self.id else None
        return None if end is None else min(end, self.start + self.wall * 3600)

    def others(self):
        """Other jobs of this unit that run or are being cleaned up; None if the scheduler does not answer."""
        return self.ask(lambda: [j for j, (u, _, state) in self.queue.live().items()
                                 if u == self.unit and state in ("RUNNING", "COMPLETING") and j != self.id])

    def owner(self):
        box = U.base(self.root, self.mode) / f"owner_{self.unit:03d}"
        box.mkdir(mode=0o700, parents=True, exist_ok=True)
        return C.module("provenance").exclusive(box)

    def complete(self, task):
        return self.checker.complete(task, self.dry)

    def numeric(self, task):
        return U.numeric(self.root, self.mode, task)

    def progress(self, task):
        return len(list(U.folder(self.root, task, self.dry).glob("fit_*.json")))

    def command(self, task):
        return [sys.executable, "-B", "-m", "submission.unified_abc_v1_down.child", str(U.numeric_path(self.root, self.mode, task)), str(task),
                "downstream", "--root", str(self.root), "--index", str(task), "--authorized"] + (["--dry"] if self.dry else [])

    def run(self, task, hours):
        """Exit code, or None if the process was ended because the job runs out of time. Every stored fit survives."""
        child = subprocess.Popen(self.command(task))
        try:
            return child.wait(timeout=hours * 3600)
        except subprocess.TimeoutExpired:
            child.terminate()
            try:
                child.wait(timeout=60)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            return None
        except BaseException:
            child.kill()
            child.wait()
            raise

    def blocked(self):
        return U.marker(self.root, self.mode, "stop", self.unit).exists()

    def record(self, kind, reason):
        self.say(f"{kind}: {reason}")
        C.write(U.marker(self.root, self.mode, kind, self.unit), {
            "tasks": [[t, *U.label(t)] for t in self.tasks], "reason": reason, "host": self.host, "job": self.id,
            "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    def say(self, text):
        print(time.strftime("%Y-%m-%d %H:%M:%S"), self.host, f"{self.mode} unit {self.unit}", text, flush=True)


def handover(job, last, reason):
    job.record("unfinished" if last else "notice", reason)
    return C.UNFINISHED


def drive(job, last=False):
    entered, reason = False, job.entitled()                     # may wait for the ledger: the unit is not held meanwhile
    if reason:
        job.say(f"not allowed to work: {reason}")
        return U.REFUSED
    try:
        with job.owner():
            entered, reason = True, job.entitled()              # unchanged now that the unit is held
            if reason:
                job.say(f"not allowed to work: {reason}")
                return U.REFUSED
            others = job.others()
            if others:
                job.say(f"another job works on this unit: {others}; not started")
                return C.CONFLICT
            if others is None:
                return handover(job, last, "The scheduler does not answer")
            if job.blocked():
                job.say("stopped earlier; not started")
                return C.ALERT
            for task in job.tasks:
                code = work(job, task, last)
                if code != C.DONE:
                    return code
            job.say("finished")
            return C.DONE
    except RuntimeError:
        if entered:
            raise
        job.say("another job holds this unit; not started")
        return C.CONFLICT


def settled(job, task):
    """True, False, or None after a stop was recorded."""
    try:
        return job.complete(task)
    except Exception as e:
        job.record("stop", f"Task {task}: the stored result is not valid: {e!r}")
        return None


def numeric_state(job, task):
    """What the recorded nonfinite failures of the task mean for this job: an exit code, or None to go on."""
    past = job.numeric(task)
    if len(past) > U.NUMERIC_RETRIES:
        job.record("stop", f"Task {task}: persistent nonfinite value ({len(past)} failures)")
        return C.ALERT
    if any(r["host"] == job.host for r in past):
        job.say(f"task {task} failed with a nonfinite value on this node; the repetition needs another one")
        return U.ELSEWHERE
    return None


def work(job, task, last):
    state = settled(job, task)
    if state is None:
        return C.ALERT
    if state:
        job.say(f"task {task} is complete")
        return C.DONE
    code = numeric_state(job, task)
    if code is not None:
        return code
    deadline = job.deadline()
    if deadline is None:
        return handover(job, last, "The scheduler does not state the end of the job")
    left = (deadline - job.now()) / 3600 - U.MARGIN
    if left < U.MINIMUM:
        return handover(job, last, "Time used up")
    failures, stored = len(job.numeric(task)), job.progress(task)
    job.say(f"task {task} starts, {left:.2f} h left, {stored} fits stored")
    code = job.run(task, left)
    if code is None:                                            # a fit is stored only when it is finished: no proof of a fault
        return handover(job, last, f"Time used up in task {task} after {left:.2f} h: {stored} fits stored before, {job.progress(task)} now")
    job.say(f"task {task} ended with exit code {code}")
    if code == U.NUMERIC and len(job.numeric(task)) == failures + 1:
        if failures >= U.NUMERIC_RETRIES:
            job.record("stop", f"Task {task}: persistent nonfinite value ({failures + 1} failures)")
            return C.ALERT
        job.record("notice", f"Task {task}: nonfinite value; one unchanged repetition on another node is allowed")
        return U.NUMERIC
    if code != 0:
        job.record("stop", f"Task {task}: unexpected exit code {code}")
        return C.ALERT
    state = settled(job, task)
    if state is None:
        return C.ALERT
    if not state:
        job.record("stop", f"Task {task}: exit code 0 without a complete result")
        return C.ALERT
    return C.DONE


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--mode", choices=U.MODES, required=True)
    ap.add_argument("--unit", type=int, required=True)
    ap.add_argument("--start", type=float, required=True, help="start of the job script, seconds since the epoch")
    ap.add_argument("--wall", type=float, required=True, help="requested time of the job, hours; upper bound only")
    ap.add_argument("--last", action="store_true")
    a = ap.parse_args(argv)
    return drive(Job(a.root, a.mode, a.unit, a.start, a.wall), a.last)


if __name__ == "__main__":
    sys.exit(main())
