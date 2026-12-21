"""Slurm submission of the P1 mask-rate supplement. Prints the sbatch commands; submits only with --go.

  replay      three short jobs (one per repeat): the 15% acceptance and timing (pretrain_rate replay)
  pretrain    six chains (2 rates x 3 repeats) of `--segments` jobs linked by afterany; a segment that finds the run finished
              ends at once; each segment leaves MARGIN hours before its wall time
  downstream  the 30 tasks of repeat 0, then the 60 tasks of repeats 1 and 2, each after (afterok) the repeat-0 task of the
              same fold and rate

Wall times are arguments: they come from the replay timing and the frozen fit durations, never from a loss or an error.
"""
import argparse
from pathlib import Path
import shlex
import sys

from submission.unified_abc_v1 import slurm
from . import downstream_rate as D, pretrain_rate as R

PREFIX = "u1m"
PROJECT = "/path/to/microbiome-pretraining-forecasting"
ENV = ("export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 MKL_CBWR=AVX2 ATEN_CPU_CAPABILITY=avx2 PYTHONDONTWRITEBYTECODE=1 "
       "U1_PACKAGE=unified_abc_v1_frozen")
PYTHON = ".venvs/b-global-v1/bin/python -B -m"
MARGIN = 0.5                                    # hours kept free at the end of a pretraining segment
LOGS = "benchmarks/unified_abc_v1_p1mask/logs"


def sbatch(name, hours, inner, partition, after=None, kind="afterany", mem="12G"):
    wrap = f"cd {PROJECT} && {ENV} && {inner}"
    return (["sbatch", "--parsable", f"--partition={partition}", "--constraint=intel", "--nodes=1", "--ntasks=1",
             "--cpus-per-task=2", f"--mem={mem}", f"--time={int(hours)}:00:00", f"--job-name={name}", "--open-mode=append",
             f"--output={PROJECT}/{LOGS}/{name}.log"]
            + ([f"--dependency={kind}:{after}"] if after else []) + [f"--wrap={wrap}"])


def replay_commands(hours, partition):
    return [[sbatch(f"{PREFIX}_replay_{s}", hours, f"{PYTHON} submission.unified_abc_v1_p1mask.pretrain_rate replay --repeat {s} --authorized",
                    partition)] for s in range(3)]


def pretrain_chains(hours, segments, partition):
    """[[command per segment]] per task; the dependency of segment k > 0 is filled in at submission."""
    out = []
    for rate in R.RATES:
        for s in range(3):
            inner = (f"{PYTHON} submission.unified_abc_v1_p1mask.pretrain_rate pretrain --rate {rate} --repeat {s} "
                     f"--max-hours {hours - MARGIN} --authorized")
            out.append([sbatch(f"{PREFIX}_{R.label(rate)}_{s}_{k + 1}", hours, inner, partition) for k in range(segments)])
    return out


def downstream_commands(hours, partition, mem="16G"):
    """[(index, repeat-0 index or None, command)] in submission order."""
    tasks = D.tasks()
    zero = {(r, f, rate): i for i, (r, f, s, rate) in enumerate(tasks) if s == 0}
    out = []
    for i, (r, f, s, rate) in enumerate(tasks):
        inner = f"{PYTHON} submission.unified_abc_v1_p1mask.downstream_rate --index {i} --authorized"
        out.append((i, None if s == 0 else zero[r, f, rate],
                    sbatch(f"{PREFIX}_d{i:02d}_{R.label(rate)}_r{r}f{f}s{s}", hours, inner, partition, mem=mem)))
    return out


def with_dependency(cmd, after, kind):
    """The same command with a dependency inserted before --wrap."""
    return cmd[:-1] + [f"--dependency={kind}:{after}", cmd[-1]]


def submit(stage, hours, partition, segments=None, go=False, call=slurm.call):
    jobs = []
    if go:
        Path(LOGS).mkdir(mode=0o700, parents=True, exist_ok=True)
    if stage == "replay":
        for chain in replay_commands(hours, partition):
            print(shlex.join(chain[0]))
            if go:
                jobs.append(slurm.submit(chain[0], call))
    elif stage == "pretrain":
        for chain in pretrain_chains(hours, segments, partition):
            after = None
            for cmd in chain:
                cmd = with_dependency(cmd, after, "afterany") if after else cmd
                print(shlex.join(cmd))
                if go:
                    after = slurm.submit(cmd, call)
                    jobs.append(after)
    elif stage == "downstream":
        ids = {}
        for i, first, cmd in downstream_commands(hours, partition):
            if first is not None:
                cmd = with_dependency(cmd, ids.get(first, f"<job of task {first}>"), "afterok")
            print(shlex.join(cmd))
            if go:
                ids[i] = slurm.submit(cmd, call)
                jobs.append(ids[i])
    return jobs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("replay", "pretrain", "downstream"))
    ap.add_argument("--hours", type=float, required=True)
    ap.add_argument("--partition", choices=("express", "short", "medium", "long"), required=True)
    ap.add_argument("--segments", type=int, default=1)
    ap.add_argument("--go", action="store_true")
    a = ap.parse_args(argv)
    if a.segments < 1 or a.hours <= MARGIN:
        ap.error("Invalid segments or hours")
    submit(a.stage, a.hours, a.partition, a.segments, a.go)
    return 0


if __name__ == "__main__":
    sys.exit(main())
