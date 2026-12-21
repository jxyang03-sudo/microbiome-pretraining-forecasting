"""Submit the pretraining tasks. Prints the commands; only `--go` submits.

  pilot   the shortest task; its first job ends at the first validation point, its second job continues from disk
  rest    the other 47 tasks; refused until the pilot has finished across two Slurm jobs
  extra   one more job of one task that has no job left in the queue

Every stage may be started again: only parts that are not in the ledger are submitted. One submitting process at a time.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import time

from . import common as C, slurm

ENV = "export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1"
PYTHON = ".venvs/b-global-v1/bin/python -B"
SETTLE = 600            # seconds before a submission without an answer may be taken as not accepted


def check_inputs(root):
    """Frozen code unchanged since deployment; release record consistent with manifests and width."""
    listed = {}
    for line in (root / "logs" / "code.sha256").read_text(encoding="utf-8").splitlines():
        digest, path = line.split(maxsplit=1)
        listed[path.lstrip("*").replace("benchmarks/X/", f"benchmarks/{C.PACKAGE}/")] = digest
    have = {p.as_posix() for p in Path(f"benchmarks/{C.PACKAGE}").glob("*.py")}
    if have != set(listed):
        raise ValueError(f"The frozen copy does not hold the listed files: {sorted(have ^ set(listed))}")
    for path, digest in listed.items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Frozen file changed: {path}")
    for cohort in ("HMP2", "MSK"):
        for model in C.module("models").MODELS:
            C.module("freeze").formal_entry(root, cohort, model)


@contextmanager
def alone(root):
    """Directory creation is atomic on the shared file system. A leftover of a killed process needs a look at the ledger
    and the queue before it is removed by hand."""
    box = root / "submit" / "submitting"
    (root / "submit" / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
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


def ledger(root):
    """{(index, part): {"job": id or None, "time": time of the intent}}"""
    path, out = root / "submit" / "ledger.jsonl", {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        r = json.loads(line)
        key = r["index"], r["part"]
        if r["event"] == "intent" and (key not in out or out[key]["job"] is None):
            out[key] = {"job": None, "time": r["time"]}
        elif r["event"] == "job" and key in out and out[key]["job"] is None:
            out[key]["job"] = r["job"]
        else:
            raise ValueError(f"The ledger is inconsistent: {line}")
    return out


def note(root, event, index, part, **more):
    with open(root / "submit" / "ledger.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(dict(event=event, index=index, part=part, task=C.tasks()[index], time=time.time(), **more)) + chr(10))
        f.flush()
        os.fsync(f.fileno())


def command(root, index, part, hours, after=None, pilot=None, last=False):
    inner = (f"START=$(date +%s); {ENV}; exec {PYTHON} -m submission.unified_abc_v1.driver --root {root.as_posix()} --index {index} "
             f"--start $START --wall {hours}" + (f" --pilot {pilot}" if pilot else "") + (" --last" if last else ""))
    return (["sbatch", "--parsable", "--partition=long", "--constraint=intel", "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=12G",
             f"--time={hours}:00:00", f"--job-name={slurm.name(index, part)}", "--open-mode=append", "--requeue",
             f"--output={root.as_posix()}/submit/logs/{index:02d}_{part}_%j.log"]
            + ([f"--dependency=afterany:{after}"] if after else []) + [f"--wrap={inner}"])


def wanted(root, stage, index, book):
    """[(index, part, pilot hours, last)] of the stage."""
    every = C.tasks()
    first = every.index(C.PILOT)
    if stage == "pilot":
        return [(first, 1, C.PILOT_HOURS, False), (first, 2, None, True)]
    if stage == "extra":
        parts = [p for i, p in book if i == index]
        if not parts:
            raise ValueError(f"Task {index} was never submitted")
        open_parts = [p for p in parts if book[index, p]["job"] is None]
        return [(index, open_parts[0] if open_parts else max(parts) + 1, None, True)]
    if not C.finished(root, first) or not C.crossed_jobs(C.folder(root, first)):
        raise ValueError("The pilot has not finished across two Slurm jobs")
    return [(i, part, None, part == 2) for i in range(len(every)) if i != first for part in (1, 2)]


def reconcile(root, book, queue, sl, now):
    """Submissions without an answer: adopt the job if the scheduler has it, forget the intent only after a while."""
    for (i, part), r in sorted(book.items()):
        if r["job"] is not None:
            continue
        found = {j for j, (a, b, _) in queue.items() if (a, b) == (i, part)} | sl.accounted(slurm.name(i, part), r["time"] - 300)
        if len(found) > 1:
            raise ValueError(f"Task {i} part {part}: several jobs answer to one submission: {sorted(found)}")
        if found:
            r["job"] = found.pop()
            note(root, "job", i, part, job=r["job"], adopted=True)
        elif now - r["time"] < SETTLE:
            raise ValueError(f"Task {i} part {part}: no answer from the scheduler yet; try again in {SETTLE // 60} minutes")


def submit(root, stage, index=None, go=False, sl=slurm, now=time.time):
    check_inputs(root)
    if not go:
        book = ledger(root)
        for i, part, pilot, last in wanted(root, stage, index, book):
            if (i, part) not in book:
                print(i, *C.tasks()[i], "|", *command(root, i, part, C.wall(root, i), "<part 1>" if part == 2 else None, pilot, last))
        return
    with alone(root):
        book, queue = ledger(root), sl.live()
        reconcile(root, book, queue, sl, now())
        known = {r["job"] for r in book.values()}
        strange = sorted(set(queue) - known)
        if strange:
            raise ValueError(f"Jobs in the queue that are not in the ledger: {strange}")
        for i, part, pilot, last in wanted(root, stage, index, book):
            own = [j for j, (a, _, _) in queue.items() if a == i]
            done, stopped = C.finished(root, i), C.marker(root, "stop", i).exists()
            if stage == "extra" and (own or done or stopped):
                raise ValueError(f"Task {i} does not qualify for another job")
            if book.get((i, part), {"job": None})["job"] is not None:
                continue
            if done or stopped:
                print(i, *C.tasks()[i], f"part {part} skipped:", "finished" if done else "stopped", flush=True)
                continue
            after = book.get((i, part - 1), {"job": None})["job"]
            hours = C.wall(root, i)
            note(root, "intent", i, part, stage=stage)
            # A dependency on a job the scheduler no longer lists would be refused.
            job = sl.submit(command(root, i, part, hours, after if after in queue else None, pilot, last))
            book[i, part] = {"job": job, "time": now()}
            queue[job] = i, part, "PENDING"
            note(root, "job", i, part, job=job, wall=hours)
            print(i, *C.tasks()[i], f"part {part}", job, flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pilot", "rest", "extra"))
    ap.add_argument("--index", type=int)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if (a.stage == "extra") != (a.index is not None):
        ap.error("--index belongs to extra, and only to extra")
    submit(C.ROOT, a.stage, a.index, a.go)
    return 0


if __name__ == "__main__":
    sys.exit(main())
