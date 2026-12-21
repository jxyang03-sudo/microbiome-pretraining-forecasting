"""Slurm submission of the history-only mask-rate cells (P1h05, P1h50). Prints the sbatch commands; submits only with --go.

  pretrain    chains of `--segments` jobs (afterany) per setting, cell and repeat
  downstream  the repeat-0 tasks, then repeats 1 and 2 after (afterok) their own repeat-0 task, which writes the audit
"""
import argparse
from pathlib import Path
import shlex
import sys

from submission.unified_abc_v1 import slurm
from submission.unified_abc_v1_p1mask import submit as S
from submission.unified_abc_v1_p1ctx_own import submit_own as SO
from . import hist as H

PREFIX = "u1h"
MODULE = "submission.unified_abc_v1_p1mask_hist.hist"


def commands(stage, hours, partition, segments=1, settings=H.G.SETTINGS, arms=tuple(H.CELLS)):
    """[(name, depends on name or None, kind, command)] in submission order."""
    py = f"{S.PYTHON} {MODULE}"
    for setting in settings:
        if setting not in H.G.SETTINGS:
            raise ValueError(setting)
    for arm in arms:
        if arm not in H.CELLS:
            raise ValueError(arm)
    out = []
    if stage == "pretrain":
        for name, model in settings:
            for arm in arms:
                for s in range(3):
                    inner = (f"{py} pretrain --cohort {name} --model {model} --arm {arm} --repeat {s} "
                             f"--max-hours {hours - S.MARGIN} --authorized")
                    for k in range(segments):
                        n = f"{PREFIX}_{SO.SHORT[name, model]}_{arm}_{s}_{k + 1}"
                        out.append((n, f"{PREFIX}_{SO.SHORT[name, model]}_{arm}_{s}_{k}" if k else None, "afterany",
                                    SO.command(n, hours, inner, partition)))
    elif stage == "downstream":
        tasks = H.tasks()
        for i, (name, model, r, f, s, arm) in enumerate(tasks):
            if (name, model) not in settings or arm not in arms:
                continue
            first = tasks.index((name, model, r, f, 0, arm))
            n = f"{PREFIX}_d{i:03d}_{SO.SHORT[name, model]}_{arm}_r{r}f{f}s{s}"
            dep = f"{PREFIX}_d{first:03d}_{SO.SHORT[name, model]}_{arm}_r{r}f{f}s0"
            out.append((n, None if s == 0 else dep, "afterok",
                        SO.command(n, hours, f"{py} downstream --index {i} --authorized", partition, mem="16G")))
    else:
        raise ValueError(stage)
    return out


def submit(stage, hours, partition, segments=1, settings=H.G.SETTINGS, arms=tuple(H.CELLS), go=False, call=slurm.call):
    if go:
        Path(SO.LOGS).mkdir(mode=0o700, parents=True, exist_ok=True)
    ids = {}
    for name, after, kind, cmd in commands(stage, hours, partition, segments, settings, arms):
        if after is not None:
            if go and after not in ids:
                raise ValueError(f"The dependency {after} was not submitted in this call")
            cmd = S.with_dependency(cmd, ids.get(after, f"<{after}>"), kind)
        print(shlex.join(cmd))
        if go:
            ids[name] = slurm.submit(cmd, call)
    return ids


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pretrain", "downstream"))
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--partition", choices=("express", "short", "medium", "long"), required=True)
    ap.add_argument("--segments", type=int, default=1)
    ap.add_argument("--settings", nargs="+", choices=[f"{n}:{m}" for n, m in H.G.SETTINGS],
                    default=[f"{n}:{m}" for n, m in H.G.SETTINGS])
    ap.add_argument("--arms", nargs="+", choices=tuple(H.CELLS), default=list(H.CELLS))
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.segments < 1 or a.hours <= S.MARGIN:
        ap.error("Invalid segments or hours")
    settings = tuple(tuple(x.split(":")) for x in a.settings)
    submit(a.stage, a.hours, a.partition, a.segments, settings, tuple(a.arms), a.go)
    return 0


if __name__ == "__main__":
    sys.exit(main())
