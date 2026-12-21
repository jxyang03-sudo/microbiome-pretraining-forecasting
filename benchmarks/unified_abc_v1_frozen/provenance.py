"""Code, input and environment digests; atomic JSON; task locks; side-by-side settings."""
import contextlib
import dataclasses
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import sys

import numpy as np
import torch

TOLERANCE = 1e-4          # relative difference of validation losses accepted between nodes
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODULES = ("core", "stopping", "models", "cohorts", "tasks", "pretrain", "downstream", "accept", "freeze", "stats", "report",
           "cmd_days", "run")
OTHERS = ("hmp2_extpretrain_v2.data_v2", "hmp2_extpretrain_v2.run_v2", "hmp2_pretrain_v1.training", "hmp2_pretrain_v1.hyperimts_port",
          "msk_mechanism_v1.design", "msk_mechanism_v1.recount_budget", "msk_validation_v1.data", "paper1_results_v1.nb",
          "paper1_results_v1.build", "small_sample_stats_v1.run")
VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "MKL_CBWR", "ATEN_CPU_CAPABILITY")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_digest():
    """Every module of this repository reachable from the entry points (tests excluded)."""
    for m in MODULES:
        importlib.import_module(f"{__package__}.{m}")
    for m in OTHERS:
        importlib.import_module(f"benchmarks.{m}")
    out = {}
    for name, module in list(sys.modules.items()):
        file = getattr(module, "__file__", None)
        if not file or ".test_" in name or name.split(".")[-1] in ("synthetic", "rehearse"):
            continue
        p = Path(file).resolve()
        if p.is_relative_to(HERE.parent) and p.suffix == ".py" and name.startswith("benchmarks."):
            out[str(p.relative_to(HERE.parent)).replace(os.sep, "/")] = sha(p)
    return dict(sorted(out.items()))


def environment():
    return {"python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
            "threads": torch.get_num_threads(), **{v: os.environ.get(v) for v in VARIABLES}}


def peak_gib():
    try:
        import resource                                     # POSIX only
    except ImportError:
        return None
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)


def write_json_atomic(path, obj):
    """Never leaves a half-written record behind; refuses to replace an existing one."""
    if Path(path).exists():
        raise FileExistsError(path)
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


write_json = write_json_atomic


@contextlib.contextmanager
def exclusive(folder):
    """One process per task folder; the lock disappears with the process."""
    handle = open(Path(folder) / "lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as e:
                raise RuntimeError("Another process works on this task") from e
        else:
            import fcntl
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as e:
                raise RuntimeError("Another process works on this task") from e
        yield
    finally:
        handle.close()


def claim(path, value):
    """Write the entry record once; a later start (resume) must carry the identical record."""
    value = json.loads(json.dumps(value))
    if Path(path).exists():
        if json.loads(Path(path).read_text(encoding="utf-8")) != value:
            raise ValueError("Code, inputs or environment changed since this task started")
    else:
        write_json_atomic(path, value)


def settings(params):
    """All settings of one cohort; everything outside `cohort parameters` must be identical across cohorts."""
    from benchmarks.hmp2_pretrain_v1 import training as T
    from . import core as K, downstream as DS, pretrain, stopping, tasks
    out = {"cohort parameters": dataclasses.asdict(params),
           "shared": {"sampling seeds": K.SEEDS, "targets per update": K.TARGETS, "mask fraction": K.MASK,
                      "C blocks": K.BLOCKS, "C minimum gap (days)": K.MIN_GAP, "comparisons": K.COMPARISONS,
                      "stopping": [stopping.RESET, stopping.ARM_FLAG, stopping.MIN_STEPS, stopping.FIRST, stopping.LAST], "validation panels": tasks.PANELS,
                      "optimizer": [T.LR, T.WD, T.CLIP],
                      "downstream": {"batch": T.BATCH, "patience": DS.PATIENCE, "limit": DS.LIMIT, "interval": DS.INTERVAL,
                                     "encoder LR": DS.ENCODER_LR, "encoder LR margin": DS.LR_MARGIN,
                                     "sensitivity levels": DS.SENSITIVITY_LEVELS},
                      "micro-batches": [pretrain.MICRO, pretrain.VAL_MICRO]}}
    return json.loads(json.dumps(out))


def side_by_side(a, b):
    x, y = settings(a), settings(b)
    if x["shared"] != y["shared"]:
        raise ValueError("Shared settings differ between the cohorts")
    rows = [("shared", k, v, v) for k, v in x["shared"].items()]
    rows += [("cohort parameter", k, x["cohort parameters"][k], y["cohort parameters"][k]) for k in x["cohort parameters"]]
    return rows
