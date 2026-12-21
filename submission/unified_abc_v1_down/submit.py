"""Submit the downstream stage. Prints the commands; only `--go` submits. Every stage needs its own authorization.

  dry     20 trial tasks of the first fold (levels 8 and 64, no test patients); refused until all 48 pretraining tasks are valid
  formal  900 units, one task each; refused until the 20 trial tasks are complete as well. The units of repeat 0 go first, the
          longest first. Those of repeats 1 and 2 are submitted by a later `formal --go`, run from the login node, once their
          repeat 0 is complete; jobs never submit jobs
  extra   one more job of one unit that has no job left in the queue (--long: long partition); after a nonfinite value this is
          the single unchanged repetition, on another node
  absent  an operator states that a submission without an answer was not accepted
  clear   an operator sets a stop marker aside after looking into the cause; the marker is kept under another name
"""
import argparse
import sys
import time

from submission.unified_abc_v1 import common as C, gate as pretraining, submit as P
from . import engine, units as U


def check_gates(root, mode):
    P.check_inputs(root)
    if not pretraining.gate(root)[2]:
        raise ValueError("Not all 48 pretraining tasks are complete and valid")
    if mode == "formal":
        checker = U.Checker(root)
        for (task,) in U.units("dry"):
            if not checker.complete(task, True):
                raise ValueError(f"The trial task {U.label(task)} is not complete")


def open_stage(root, mode):
    """Write the permission of the stage once; the driver of every job compares it with the current state."""
    path, now = U.base(root, mode) / "credential.json", U.credential(root, mode)
    if not path.exists():
        C.write(path, now)
    elif C.read(path) != now:
        raise ValueError("The stage was opened on other inputs")


def command(root, mode, unit, part, after, last, long=False):
    partition, hours, _ = U.resources(root, mode, unit, long)
    queue = engine.Queue(mode)
    avoid = sorted({r["host"] for t in U.units(mode)[unit] for r in U.numeric(root, mode, t)})
    inner = (f"START=$(date +%s); {P.ENV}; exec {P.PYTHON} -m submission.unified_abc_v1_down.driver --root {root.as_posix()} --mode {mode} "
             f"--unit {unit} --start $START --wall {hours}" + (" --last" if last else ""))
    return (["sbatch", "--parsable", f"--partition={partition}", "--constraint=intel", "--nodes=1", "--ntasks=1", "--cpus-per-task=2", "--mem=16G",
             f"--time={hours}:00:00", f"--job-name={queue.name(unit, part)}", "--open-mode=append", "--requeue",
             f"--output={U.base(root, mode).as_posix()}/logs/{unit:03d}_{part}_%j.log"]
            + ([f"--exclude={','.join(avoid)}"] if avoid else [])
            + ([f"--dependency=afterany:{after}"] if after else []) + [f"--wrap={inner}"])


def plan(root, mode):
    """[(unit, part, last)] of every part of every unit of the stage, whatever was submitted or finished: the units of repeat 0
    first, then the longest first, otherwise by number. Reads no result; the preview takes it as the full set of submissions."""
    size = {u: U.resources(root, mode, u) for u in range(len(U.units(mode)))}
    later = (lambda u: U.first(u) != u) if mode == "formal" else (lambda u: False)
    order = sorted(size, key=lambda u: (later(u), -size[u][1] * size[u][2]))                    # stable: by number otherwise
    return [(u, k + 1, k + 1 == size[u][2]) for u in order for k in range(size[u][2])]


def wanted(root, mode, extra):
    def everything(book):
        """Checked in full before anything is submitted."""
        checker, ready, out = U.Checker(root), {}, []
        for u, part, last in plan(root, mode):
            head = U.first(u) if mode == "formal" else u
            if head != u and head not in ready:
                ready[head] = checker.complete(U.units(mode)[head][0], False)
            if head == u or ready[head]:                                                        # else repeat 0 is not complete yet
                out.append((u, part, last))
        return out

    def one(book):
        have = [p for u, p in book if u == extra]
        if not have:
            raise ValueError(f"Unit {extra} was never submitted")
        return [(extra, max(have) + 1, True)]
    return everything if extra is None else one


def skipper(root, mode):
    checker = U.Checker(root)

    def skip(unit):
        if U.marker(root, mode, "stop", unit).exists():
            return "stopped"
        if any(U.persistent(root, mode, t) for t in U.units(mode)[unit]):
            return "persistent nonfinite value"
        return "complete" if all(checker.complete(t, mode == "dry") for t in U.units(mode)[unit]) else None
    return skip


def submit(root, mode, extra=None, go=False, queue=None, long=False):
    check_gates(root, mode)
    build = lambda u, part, after, last: command(root, mode, u, part, after, last, long)  # noqa: E731
    if not go:
        book = engine.ledger(root, mode)
        for u, part, last in wanted(root, mode, extra)(book):
            if (u, part) not in book:
                print(mode, u, *U.label(U.units(mode)[u][0]), "|", *build(u, part, f"<part {part - 1}>" if part > 1 else None, last))
        return
    with engine.alone(root):
        (U.base(root, mode) / "logs").mkdir(mode=0o700, parents=True, exist_ok=True)
        open_stage(root, mode)
        engine.send(root, mode, wanted(root, mode, extra), queue or engine.Queue(mode), build, skipper(root, mode), extra is not None)


def clear(root, mode, unit, reason):
    """The stop marker is set aside, never deleted. A persistent nonfinite value cannot be cleared."""
    path = U.marker(root, mode, "stop", unit)
    if any(U.persistent(root, mode, t) for t in U.units(mode)[unit]):
        raise ValueError("A persistent nonfinite value is final")
    if not path.exists():
        raise ValueError("There is no stop marker")
    with engine.alone(root):
        n = 1 + len(list(path.parent.glob(f"cleared_{unit:03d}_*.json")))
        C.write(path.parent / f"cleared_{unit:03d}_{n}.json", dict(C.read(path), cleared=reason, cleared_at=time.strftime("%Y-%m-%d %H:%M:%S")))
        path.unlink()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("dry", "formal", "extra", "absent", "clear"))
    ap.add_argument("--mode", choices=U.MODES, help="with extra, absent and clear: the stage the unit belongs to")
    ap.add_argument("--unit", type=int)
    ap.add_argument("--part", type=int)
    ap.add_argument("--reason")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    single = a.stage in ("extra", "absent", "clear")
    if single != (a.unit is not None) or single != (a.mode is not None) or (a.stage == "absent") != (a.part is not None) or \
            (a.stage in ("absent", "clear")) != bool(a.reason) or (a.long and a.stage != "extra"):
        ap.error("--mode and --unit belong to extra, absent and clear; --part to absent; --reason to absent and clear; --long to extra")
    if a.stage == "absent":
        engine.absent(C.ROOT, a.mode, a.unit, a.part, engine.Queue(a.mode), a.reason)
    elif a.stage == "clear":
        clear(C.ROOT, a.mode, a.unit, a.reason)
    else:
        submit(C.ROOT, a.mode or a.stage, a.unit, a.go, long=a.long)
    return 0


if __name__ == "__main__":
    sys.exit(main())
