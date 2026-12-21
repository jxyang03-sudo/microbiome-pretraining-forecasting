"""Runs the frozen command line unchanged and tells a nonfinite loss or gradient of a fit apart from every other failure.

Exit code 76 and a record only if the error was raised inside the fitting loop of the frozen program by one of its three checks.
Everything else keeps its own exit code. The record names the fit and the stage; it holds no loss, error or prediction.
"""
import os
from pathlib import Path
import socket
import sys
import time
import traceback

from submission.unified_abc_v1 import common as C
from . import units as U

GRADIENT = ("The total norm of order", "is non-finite, so it cannot be clipped")


def frames(error):
    """[(function, module, locals)] from the outermost to the innermost frame."""
    return [(f.f_code.co_name, f.f_globals.get("__name__", ""), f.f_locals) for f, _ in traceback.walk_tb(error.__traceback__)]


def stage(error):
    """'training loss', 'validation loss' or 'gradient', or None if the error is something else."""
    home = f"benchmarks.{C.PACKAGE}.downstream"
    inside = [(name, module) for name, module, _ in frames(error)]
    if ("fit_loop", home) not in inside:
        return None
    text = str(error)
    if type(error) is FloatingPointError and inside[-1] == ("fit_loop", home):
        return {"nonfinite training loss": "training loss", "nonfinite validation loss": "validation loss"}.get(text)
    if type(error) is RuntimeError and text.startswith(GRADIENT[0]) and GRADIENT[1] in text and inside[-1][1] == "torch.nn.utils.clip_grad":
        return "gradient"
    return None


def describe(error, task):
    out = {"task": [task, *U.label(task)], "stage": stage(error), "message": str(error)[:60], "host": socket.gethostname(),
           "job": os.environ.get("SLURM_JOB_ID"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    home = f"benchmarks.{C.PACKAGE}.downstream"
    for name, module, values in frames(error):
        if module == home:
            for want, keys in (("_execute", ("fit_name", "repeat", "kind")), ("fit", ("level", "ratio")), ("fit_loop", ("epoch", "update"))):
                if name == want:
                    out.update({k: values[k] for k in keys if k in values})
    return out


def main(argv=None):
    """argv: path of the record, number of the task, then the command line of the frozen program."""
    record, task, *rest = sys.argv[1:] if argv is None else argv
    try:
        return C.module("run").main(rest)
    except Exception as e:
        if stage(e) is None:
            raise
        traceback.print_exc()
        C.write(Path(record), describe(e, int(task)))
        return U.NUMERIC


if __name__ == "__main__":
    sys.exit(main())
