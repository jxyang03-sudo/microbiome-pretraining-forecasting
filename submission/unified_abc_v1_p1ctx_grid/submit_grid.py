"""Slurm submission of the task x context cells in HMP2 M2, HMP2 TPG and MSK TPG. Prints the sbatch commands; submits
only with --go.

  counts      one short read-only job per setting (no weight update)
  replay      per setting, task and repeat: the frozen context reproduces the frozen arm; timing of the new contexts
  pretrain    chains of `--segments` jobs (afterany) per setting, arm and repeat
  downstream  the repeat-0 tasks, then repeats 1 and 2 after (afterok) their repeat-0 task
"""
import argparse
from pathlib import Path
import shlex
import sys

from submission.unified_abc_v1 import slurm
from submission.unified_abc_v1_p1mask import submit as S
from . import downstream_grid as D, grid as G

PREFIX = "u1g"
LOGS = "benchmarks/unified_abc_v1_p1ctx_grid/logs"
MODULE = "submission.unified_abc_v1_p1ctx_grid"
SHORT = {("HMP2", "M2"): "hm", ("HMP2", "TPG"): "ht", ("MSK", "TPG"): "mt"}


def command(name, hours, inner, partition, mem="12G"):
    cmd = S.sbatch(name, hours, inner, partition, mem=mem)
    return [x.replace(S.LOGS, LOGS) if x.startswith("--output=") else x for x in cmd]


def commands(stage, hours, partition, segments=1, settings=G.SETTINGS, arms=D.ARMS):
    """[(name, depends on name or None, kind, command)] in submission order."""
    py = f"{S.PYTHON} {MODULE}"
    out = []
    for setting in settings:
        if setting not in G.SETTINGS:
            raise ValueError(setting)
    for arm in arms:
        if arm not in D.ARMS:
            raise ValueError(arm)
    if stage == "counts":
        for name, model in settings:
            out.append((f"counts_{SHORT[name, model]}", None, None, command(
                f"{PREFIX}_counts_{SHORT[name, model]}", hours, f"{py}.grid counts --cohort {name} --model {model}", partition, mem="16G")))
    elif stage == "replay":
        for name, model in settings:
            for task in dict.fromkeys(G.ARMS[arm][0] for arm in arms):
                for s in range(3):
                    n = f"{PREFIX}_rp_{SHORT[name, model]}_{task}_{s}"
                    out.append((n, None, None, command(n, hours, f"{py}.grid replay --cohort {name} --model {model} --task {task} "
                                                                 f"--repeat {s} --authorized", partition)))
    elif stage == "pretrain":
        for name, model in settings:
            for arm in arms:
                for s in range(3):
                    inner = (f"{py}.grid pretrain --cohort {name} --model {model} --arm {arm} --repeat {s} "
                             f"--max-hours {hours - S.MARGIN} --authorized")
                    for k in range(segments):
                        n = f"{PREFIX}_{SHORT[name, model]}_{arm}_{s}_{k + 1}"
                        out.append((n, f"{PREFIX}_{SHORT[name, model]}_{arm}_{s}_{k}" if k else None, "afterany",
                                    command(n, hours, inner, partition)))
    elif stage == "downstream":
        tasks = D.tasks()
        for i, (name, model, r, f, s, arm) in enumerate(tasks):
            if (name, model) not in settings or arm not in arms:
                continue
            first = next(j for j, t in enumerate(tasks) if t == (name, model, r, f, 0, arm))
            n = f"{PREFIX}_d{i:03d}_{SHORT[name, model]}_{arm}_r{r}f{f}s{s}"
            dep = f"{PREFIX}_d{first:03d}_{SHORT[name, model]}_{arm}_r{r}f{f}s0"
            out.append((n, None if s == 0 else dep, "afterok",
                        command(n, hours, f"{py}.downstream_grid --index {i} --authorized", partition, mem="16G")))
    else:
        raise ValueError(stage)
    return out


def submit(stage, hours, partition, segments=1, settings=G.SETTINGS, arms=D.ARMS, go=False, call=slurm.call):
    if go:
        Path(LOGS).mkdir(mode=0o700, parents=True, exist_ok=True)
    ids = {}
    for name, after, kind, cmd in commands(stage, hours, partition, segments, settings, arms):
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
    ap.add_argument("--settings", nargs="+", choices=[f"{n}:{m}" for n, m in G.SETTINGS],
                    default=[f"{n}:{m}" for n, m in G.SETTINGS])
    ap.add_argument("--arms", nargs="+", choices=D.ARMS, default=list(D.ARMS))
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.segments < 1 or a.hours <= S.MARGIN:
        ap.error("Invalid segments or hours")
    settings = tuple(tuple(x.split(":")) for x in a.settings)
    submit(a.stage, a.hours, a.partition, a.segments, settings, tuple(a.arms), a.go)
    return 0


if __name__ == "__main__":
    sys.exit(main())
