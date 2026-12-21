"""Shared pieces of the pretraining submission: task list, resources and the completion check of one task."""
import importlib
import json
import math
import os
from pathlib import Path

PACKAGE = os.environ.get("U1_PACKAGE", "unified_abc_v1_frozen")
ROOT = Path(f"benchmarks/{PACKAGE}/runs/formal")
DONE, ALERT, CONFLICT, UNFINISHED = 0, 1, 3, 75
CAP, MARGIN, MINIMUM, LONGEST = 140.0, 3.0, 0.5, 150      # hours
PILOT = ("MSK", "main", "M2", "C", 0)
PILOT_HOURS = 0.001                                       # ends the first job at its first validation point


def module(name):
    return importlib.import_module(f"benchmarks.{PACKAGE}.{name}")


def tasks():
    return module("run").pretrain_jobs()


def folder(root, index):
    cohort, variant, model, comparison, repeat = tasks()[index]
    return module("pretrain").folder_for(root, cohort, variant, model, comparison, repeat)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    path, tmp = Path(path), Path(f"{path}.{os.getpid()}.tmp")
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp.write_text(json.dumps(value, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def marker(root, kind, index):
    return Path(root) / "submit" / f"{kind}_{index:02d}.json"


def measured(root, index):
    """Slower-node preflight record of the task: (hours at 300 S, hours between two validation points)."""
    cohort, _, model, comparison, _ = tasks()[index]
    rows = [read(module("freeze").preflight_path(root, cohort, model, comparison, x)) for x in "ab"]
    gap = max((max(r["S"], 64) * r["seconds_per_update"] + r["validation_seconds"]) / 3600 for r in rows)
    return max(r["hours"]["300"] for r in rows), gap


def wall(root, index):
    """Requested wall time (hours) of one job of the task."""
    hours, gap = measured(root, index)
    if 2 * gap > MARGIN:
        raise ValueError("The margin does not cover two validation intervals")
    return min(LONGEST, math.ceil(hours * 1.5 + 2 * MARGIN))


def finished(root, index):
    """True if the task has a complete valid audit, False if it has none. Raises on an invalid one."""
    cohort, variant, model, comparison, repeat = tasks()[index]
    dest = folder(root, index)
    if not (dest / "audit.json").exists():
        return False
    a = read(dest / "audit.json")
    want = {"variant": variant, "model": model, "comparison": comparison, "repeat": repeat,
            "sampling_seed": module("core").SEEDS[repeat],
            "entry": json.loads(json.dumps(module("freeze").formal_entry(root, cohort, model))),
            "transform": read(Path(root) / f"manifest_{cohort}.json")["report"]["transform"]}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if bad or a["status"] not in ("stopped", "budget-truncated"):
        raise ValueError(f"The audit of {dest.name} is foreign or not final: {bad or a['status']}")
    if not {"common", "own0", "own1"} <= set(a["encoders"]) <= {"common", "own0", "own1", "short"}:
        raise ValueError(f"The encoders of {dest.name} are incomplete")
    need = {(k.rstrip("01"), arm) for k in a["encoders"] for arm in ([int(k[-1])] if k.startswith("own") else (0, 1))}
    if {p.name for p in dest.glob("encoder_*.pt")} != {f"encoder_{n}_{arm}.pt" for n, arm in need}:
        raise ValueError(f"The encoder files of {dest.name} are not the published ones")
    for n, arm in sorted(need):
        module("pretrain").load_encoder(dest, n, arm)
    return True


def slices(dest):
    """Rows of slices.txt: (host, Slurm job, starting step) of every process of the task."""
    path = Path(dest) / "slices.txt"
    rows = [r.split() for r in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [(r[0], r[1], int(r[-1])) for r in rows]


def crossed_jobs(dest):
    """True if a later Slurm job continued from a step that an earlier job had reached."""
    rows = slices(dest)
    return any(job != rows[0][1] and step > 0 for _, job, step in rows)
