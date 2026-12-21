"""One Slurm job of one pretraining task. Starts processes of the task until it ends or the job runs out of time.

  exit 0   the task has a complete valid audit
  exit 75  time used up, end of the job unknown, or the first job of the pilot; the next job continues from disk
  exit 1   needs attention; `submit/stop_XX.json` states why and later jobs of the task refuse to start
  exit 3   another job works on this task; nothing was started and nothing was marked
"""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

from . import common as C, slurm


class Job:
    TRIES, PAUSE = 10, 60                      # questions to the scheduler before giving up, and seconds between them

    def __init__(self, root, index, start, wall):
        self.root, self.index, self.dest = Path(root), index, C.folder(root, index)
        self.start, self.wall, self.id = start, wall, os.environ.get("SLURM_JOB_ID")

    def now(self):
        return time.time()

    def rest(self):
        time.sleep(self.PAUSE)

    def deadline(self):
        """End of this allocation from the scheduler, never later than start + requested time. None if it does not answer.
        Asked again before every process: a requeued job has a new end, and limits can be changed."""
        for k in range(self.TRIES):
            if k:
                self.rest()
            end = slurm.end_time(self.id) if self.id else None
            if end is not None:
                return min(end, self.start + self.wall * 3600)
        return None

    def others(self):
        """Other running jobs of this task. None if the scheduler does not answer."""
        for k in range(self.TRIES):
            if k:
                self.rest()
            try:
                return [j for j, (i, _, state) in slurm.live().items() if i == self.index and state == "RUNNING" and j != self.id]
            except (subprocess.SubprocessError, OSError, ValueError):
                pass
        return None

    def owner(self):
        """Context that holds the task for the life of this job; raises RuntimeError if another job holds it."""
        box = Path(self.root) / "submit" / f"owner_{self.index:02d}"
        box.mkdir(mode=0o700, parents=True, exist_ok=True)
        return C.module("provenance").exclusive(box)

    def finished(self):
        return C.finished(self.root, self.index)

    def failures(self):
        return len(list(self.dest.glob("failure_*.json")))

    def progress(self):
        return sorted((p.name, p.stat().st_mtime_ns, p.stat().st_size)
                      for pattern in ("checkpoint_*.pt", "failure_*.json") for p in self.dest.glob(pattern))

    def command(self, hours):
        return [sys.executable, "-B", "-m", f"benchmarks.{C.PACKAGE}.run", "pretrain", "--root", str(self.root),
                "--index", str(self.index), "--max-hours", f"{hours:.4f}", "--authorized"]

    def run(self, hours):
        return subprocess.call(self.command(hours))

    def blocked(self):
        return C.marker(self.root, "stop", self.index).exists()

    def record(self, kind, reason):
        self.say(f"{kind}: {reason}")
        C.write(C.marker(self.root, kind, self.index), {"task": C.tasks()[self.index], "reason": reason, "host": socket.gethostname(),
                                                        "job": self.id, "time": time.strftime("%Y-%m-%d %H:%M:%S")})

    def say(self, text):
        print(time.strftime("%Y-%m-%d %H:%M:%S"), socket.gethostname(), f"task {self.index}", text, flush=True)


def settled(job):
    """DONE, ALERT or None (work left)."""
    try:
        if job.finished():
            job.say("finished")
            return C.DONE
    except Exception as e:
        job.record("stop", f"The stored result is not valid: {e!r}")
        return C.ALERT
    if job.failures() >= 2:
        job.record("stop", "Two nonfinite failures")
        return C.ALERT
    return None


def drive(job, cap=C.CAP, pilot=None, last=False):
    """Only the job that holds the task may start processes or write markers."""
    entered = False
    try:
        with job.owner():
            entered = True
            others = job.others()
            if others:
                job.say(f"another job works on this task: {others}; not started")
                return C.CONFLICT
            if others is None:
                return handover(job, last, "The scheduler does not answer")
            return work(job, cap, pilot, last)
    except RuntimeError:
        if entered:
            raise
        job.say("another job holds this task; not started")
        return C.CONFLICT


def handover(job, last, reason):
    job.record("notice" if not last else "unfinished", reason + ("; another job is needed" if last else "; the next job continues"))
    return C.UNFINISHED


def work(job, cap, pilot, last):
    if job.blocked():
        job.say("stopped earlier; not started")
        return C.ALERT
    while True:
        end = settled(job)
        if end is not None:
            return end
        deadline = job.deadline()
        if deadline is None:
            return handover(job, last, "The scheduler does not state the end of the job")
        left = (deadline - job.now()) / 3600 - C.MARGIN
        if left < C.MINIMUM:
            if last:
                return handover(job, last, "The last job of the task ran out of time")
            return C.UNFINISHED
        hours, failed, before = min(pilot or cap, left), job.failures(), job.progress()
        job.say(f"starts, at most {hours:.4f} h of {left + C.MARGIN:.2f} h left")
        code = job.run(hours)
        job.say(f"process ended with exit code {code}")
        if code == 0:
            end = settled(job)
            if end is None:
                job.record("stop", "Exit code 0 without a finished result")
                return C.ALERT
            return end
        if code != C.UNFINISHED:
            job.record("stop", "Two nonfinite failures" if job.failures() >= 2 else f"Unexpected exit code {code}")
            return C.ALERT
        if job.failures() > failed:
            job.record("notice", "Nonfinite value; the program restarts the pair once from the same seeds")
        elif job.progress() == before:
            job.record("stop", "The process left no new checkpoint")
            return C.ALERT
        if pilot:
            return C.UNFINISHED


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--start", type=float, required=True, help="start of the job script, seconds since the epoch")
    ap.add_argument("--wall", type=float, required=True, help="requested time of the job, hours; upper bound only")
    ap.add_argument("--pilot", type=float)
    ap.add_argument("--last", action="store_true")
    a = ap.parse_args(argv)
    return drive(Job(a.root, a.index, a.start, a.wall), pilot=a.pilot, last=a.last)


if __name__ == "__main__":
    sys.exit(main())
