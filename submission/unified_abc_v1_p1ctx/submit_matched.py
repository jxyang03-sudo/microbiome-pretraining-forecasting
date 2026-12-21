"""Slurm submission of the new cells (P1h15: history-matched P1 at 15%; P1s15: single-visit P1 at 15%; P2f: full-context
P2). Prints the sbatch commands; submits only with --go.

  counts      one short read-only job: what the matched P1 input removes and the full-context P2 input adds (no update)
  replay      three short jobs per module (matched.py, p2ctx.py): the frozen context reproduces the frozen arm; new-context timing
  pretrain    chains of `--segments` jobs (afterany) for the given arms and three repeats
  downstream  the repeat-0 tasks of the given arms, then repeats 1 and 2 after (afterok) their repeat-0 task
"""
import argparse
from pathlib import Path
import shlex
import sys

from submission.unified_abc_v1 import slurm
from submission.unified_abc_v1_p1mask import submit as S
from . import downstream_matched as D

PREFIX = "u1h"
LOGS = "benchmarks/unified_abc_v1_p1ctx/logs"
MODULE = "submission.unified_abc_v1_p1ctx"


def command(name, hours, inner, partition, mem="12G"):
    cmd = S.sbatch(name, hours, inner, partition, mem=mem)
    return [x.replace(S.LOGS, LOGS) if x.startswith("--output=") else x for x in cmd]


def module_of(arm):
    if arm not in D.ARMS:
        raise ValueError(arm)
    return {"P1h15": ("matched", " --rate 0.15 --context matched"), "P1s15": ("matched", " --rate 0.15 --context single"),
            "P2f": ("p2ctx", "")}[arm]


def commands(stage, hours, partition, segments=1, arms=D.ARMS):
    """[(name, depends on name or None, kind, command)] in submission order."""
    py = f"{S.PYTHON} {MODULE}"
    out = []
    if stage == "counts":
        out.append(("counts", None, None, command(f"{PREFIX}_counts", hours, f"{py}.matched counts", partition, mem="16G")))
    elif stage == "replay":
        for mod in dict.fromkeys(module_of(arm)[0] for arm in arms):
            for s in range(3):
                out.append((f"replay_{mod}_{s}", None, None, command(f"{PREFIX}_replay_{mod}_{s}", hours,
                                                                     f"{py}.{mod} replay --repeat {s} --authorized", partition)))
    elif stage == "pretrain":
        for arm in arms:
            mod, extra = module_of(arm)
            for s in range(3):
                inner = f"{py}.{mod} pretrain{extra} --repeat {s} --max-hours {hours - S.MARGIN} --authorized"
                for k in range(segments):
                    name = f"{PREFIX}_{arm}_{s}_{k + 1}"
                    out.append((name, f"{PREFIX}_{arm}_{s}_{k}" if k else None, "afterany", command(name, hours, inner, partition)))
    elif stage == "downstream":
        tasks = D.tasks()
        for i, (r, f, s, arm) in enumerate(tasks):
            if arm not in arms:
                continue
            first = next(j for j, t in enumerate(tasks) if t == (r, f, 0, arm))
            name = f"{PREFIX}_d{i:03d}_{arm}_r{r}f{f}s{s}"
            out.append((name, None if s == 0 else f"{PREFIX}_d{first:03d}_{arm}_r{r}f{f}s0", "afterok",
                        command(name, hours, f"{py}.downstream_matched --index {i} --authorized", partition, mem="16G")))
    else:
        raise ValueError(stage)
    return out


def submit(stage, hours, partition, segments=1, arms=D.ARMS, go=False, call=slurm.call):
    if go:
        Path(LOGS).mkdir(mode=0o700, parents=True, exist_ok=True)
    ids = {}
    for name, after, kind, cmd in commands(stage, hours, partition, segments, arms):
        if after is not None:
            cmd = S.with_dependency(cmd, ids.get(after, f"<{after}>"), kind)
        print(shlex.join(cmd))
        if go:
            ids[name] = slurm.submit(cmd, call)
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("counts", "replay", "pretrain", "downstream"))
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--partition", choices=("express", "short", "medium", "long"), required=True)
    ap.add_argument("--segments", type=int, default=1)
    ap.add_argument("--arms", nargs="+", choices=D.ARMS, default=list(D.ARMS))
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.segments < 1 or a.hours <= S.MARGIN:
        ap.error("Invalid segments or hours")
    submit(a.stage, a.hours, a.partition, a.segments, tuple(a.arms), a.go)
    return 0


if __name__ == "__main__":
    sys.exit(main())
