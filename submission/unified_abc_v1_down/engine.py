"""Ledger, exclusion and scheduler access of the downstream submission.

An intent is written before every sbatch and `job` after it. Whatever goes wrong in between, whether sbatch fails, times out or
answers something unexpected, the submission stays open: no wording of an error proves that the job was not accepted. It is
adopted once the scheduler shows the job and never sent again on its own; only an operator can record `absent`, after both
views of the scheduler have shown nothing.
"""
from contextlib import contextmanager
import getpass
import json
import os
import socket
import subprocess
import time

from submission.unified_abc_v1 import common as C, slurm
from . import units as U

PREFIX = {"dry": "u1y", "formal": "u1d"}
SETTLE = 600            # seconds before a submission without an answer may be declared absent by an operator
# Final states in the accounting records. A requeued job is in the queue again and is therefore never asked about.
ENDED = {"COMPLETED", "FAILED", "TIMEOUT", "CANCELLED", "OUT_OF_MEMORY", "DEADLINE", "BOOT_FAIL", "NODE_FAIL", "PREEMPTED"}


def call(cmd):
    return subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, timeout=120).stdout


class Queue:
    def __init__(self, mode, call=call):
        self.prefix, self.call = PREFIX[mode], call

    def name(self, unit, part):
        return f"{self.prefix}_{unit:03d}_{part}"

    def live(self):
        """{job id: (unit, part, state)} of every job the queue shows, COMPLETING included."""
        out = {}
        for row in self.call(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%j|%T"]).splitlines():
            job, rest = row.split("|", 1)
            label, state = rest.rsplit("|", 1)
            bits = label.split("_")
            if len(bits) == 3 and bits[0] == self.prefix and bits[1].isdigit() and bits[2].isdigit():
                out[job.strip()] = int(bits[1]), int(bits[2]), state.strip()
        return out

    def accounted(self, unit, part, since):
        return slurm.accounted(self.name(unit, part), since, self.call)

    def ended(self, job):
        """True only if the accounting records state a final end of the job."""
        rows = self.call(["sacct", "-X", "-n", "-P", "-j", str(job), "-o", "jobid,state"]).split("\n")
        states = [r.split("|")[1].split()[0] for r in rows if r.split("|")[0].strip() == str(job) and r.split("|")[1:]]
        return len(states) == 1 and states[0] in ENDED

    def end_time(self, job):
        return slurm.end_time(job, self.call)

    def submit(self, cmd):
        try:
            return slurm.submit(cmd, self.call)
        except subprocess.CalledProcessError as e:
            print("sbatch:", (e.stderr or "").strip(), flush=True)
            raise


@contextmanager
def alone(root):
    """One submitting process for the whole run, trial and formal together."""
    box = root / "submit_down" / "submitting"
    box.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    try:
        os.mkdir(box, 0o700)
    except FileExistsError:
        raise RuntimeError(f"Another submission is in progress, or one was killed: {box}") from None
    try:
        C.write(box / "holder.json", {"host": socket.gethostname(), "pid": os.getpid(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        yield
    finally:
        (box / "holder.json").unlink()
        os.rmdir(box)


def ledger(root, mode):
    """{(unit, part): {"job": id or None (no answer yet), "time": time of the intent}}; absent parts are not listed."""
    path, out = U.base(root, mode) / "ledger.jsonl", {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        r = json.loads(line)
        key, event = (r["unit"], r["part"]), r["event"]
        waiting = key in out and out[key]["job"] is None
        if event == "intent" and key not in out:
            out[key] = {"job": None, "time": r["time"]}
        elif event == "job" and waiting:
            out[key]["job"] = r["job"]
        elif event == "absent" and waiting:
            del out[key]
        else:
            raise ValueError(f"The ledger is inconsistent: {line}")
    return out


def note(root, mode, event, unit, part, **more):
    path = U.base(root, mode) / "ledger.jsonl"
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, unit=unit, part=part, time=time.time(), **more)) + chr(10))
        f.flush()
        os.fsync(f.fileno())


def seen(queue, live, unit, part, since):
    return {j for j, (a, b, _) in live.items() if (a, b) == (unit, part)} | queue.accounted(unit, part, since - 300)


def reconcile(root, mode, book, live, queue):
    """Adopt the job of every submission without an answer; refuse to go on while one cannot be found."""
    for (u, part), r in sorted(book.items()):
        if r["job"] is not None:
            continue
        found = seen(queue, live, u, part, r["time"])
        if len(found) > 1:
            raise ValueError(f"Unit {u} part {part}: several jobs answer to one submission: {sorted(found)}")
        if not found:
            raise ValueError(f"Unit {u} part {part}: submitted without an answer and not visible. Look at the scheduler; only if the job "
                             f"does not exist, record it with: absent --mode {mode} --unit {u} --part {part}")
        r["job"] = found.pop()
        note(root, mode, "job", u, part, job=r["job"], adopted=True)


def absent(root, mode, unit, part, queue, reason, now=time.time):
    """An operator states that a submission without an answer was not accepted. Both views of the scheduler must agree."""
    with alone(root):
        book = ledger(root, mode)
        r = book.get((unit, part))
        if r is None or r["job"] is not None:
            raise ValueError("There is no submission without an answer for this part")
        if now() - r["time"] < SETTLE:
            raise ValueError(f"Wait at least {SETTLE // 60} minutes after the submission")
        found = seen(queue, queue.live(), unit, part, r["time"])
        if found:
            raise ValueError(f"The scheduler knows the job: {sorted(found)}")
        note(root, mode, "absent", unit, part, reason=reason)


def predecessor(queue, book, live, unit, part):
    """Jobs the new part must wait for, "id:id", or None. A job that left the queue has ended only if the accounting says so."""
    earlier = [r["job"] for (u, p), r in sorted(book.items()) if u == unit and p < part]
    waiting = [j for j in earlier if j in live]
    for j in earlier:
        if j not in live and not queue.ended(j):
            raise ValueError(f"Unit {unit}: the end of job {j} is not confirmed; try again later")
    return ":".join(waiting) or None


def send(root, mode, wanted, queue, command, skip, extra=False):
    """Submit the parts of `wanted(book)` = [(unit, part, last)] that the ledger does not hold yet. The caller holds the lock.

    `command(unit, part, after, last)` builds the sbatch line; `skip(unit)` returns a reason not to submit, or None."""
    book, live = ledger(root, mode), queue.live()
    reconcile(root, mode, book, live, queue)
    strange = sorted(set(live) - {r["job"] for r in book.values()})
    if strange:
        raise ValueError(f"Jobs in the queue that are not in the ledger: {strange}")
    for u, part, last in wanted(book):
        reason = skip(u)
        if extra and (reason or any(a == u for a, _, _ in live.values())):
            raise ValueError(f"Unit {u} does not qualify for another job: {reason or 'still in the queue'}")
        if (u, part) in book:
            continue
        if reason:
            print(mode, u, f"part {part} skipped:", reason, flush=True)
            continue
        cmd = command(u, part, predecessor(queue, book, live, u, part), last)
        note(root, mode, "intent", u, part)
        job = queue.submit(cmd)
        book[u, part] = {"job": job, "time": time.time()}
        live[job] = u, part, "PENDING"
        note(root, mode, "job", u, part, job=job)
        print(mode, u, f"part {part}", job, flush=True)
