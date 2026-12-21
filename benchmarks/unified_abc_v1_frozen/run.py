"""Command line of the unified A/B/C experiment. Each stage needs its own authorization; nothing is chained here.

  settings    side-by-side settings of both cohorts
  prepare     accept the real inputs of one cohort and write its manifest (no training)
  preflight   a few updates on real inputs: timing, two nodes, resume (no test evaluation); needs --authorized
  width       register the TPG width from the preflight measurement
  release     all gates on one sheet; training stages refuse to start without it
  pretrain    one paired pretraining task; exit code 75 = not finished, start again to resume
  downstream  one fold task; --dry never touches outer-test patients
  report      all tables from a complete run (refuses incomplete runs)
"""
import argparse
from pathlib import Path
import socket
import sys

import torch

from . import cohorts as C, core as K, downstream as DS, freeze as F, models as M, pretrain as PT, provenance as P

COHORTS = ("HMP2", "MSK")


def pretrain_jobs():
    jobs = [(c, "main", m, comp, s) for c in COHORTS for m in M.MODELS for comp in K.COMPARISONS for s in range(3)]
    return jobs + [("HMP2", "nonewborn", m, comp, s) for m in M.MODELS for comp in "AB" for s in range(3)]


def downstream_jobs(repeats=(0, 1, 2)):
    """Repeat 0 first: later repeats reuse its learning-rate choice."""
    jobs = []
    for s in repeats:
        for c in COHORTS:
            for m in M.MODELS:
                for r in range(3):
                    for f in range(5):
                        jobs.append((c, m, r, f, s, None))
                        jobs += [(c, m, r, f, s, ("main", comp)) for comp in K.COMPARISONS]
                        if c == "HMP2":
                            jobs += [(c, m, r, f, s, ("nonewborn", comp)) for comp in "AB"]
    return jobs


def pretrain(root, index, max_hours):
    name, variant, model, comparison, repeat = pretrain_jobs()[index]
    cohort, space, entry = F.task(root, name, model, True)
    make = lambda: PT.Run(cohort, space, F.encode_pool(cohort, space), comparison, model, repeat, variant)  # noqa: E731
    return PT.execute(make, PT.folder_for(root, name, variant, model, comparison, repeat), entry, max_hours * 3600)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("settings", "prepare", "preflight", "width", "release", "pretrain", "downstream", "count", "report"))
    ap.add_argument("--root", type=Path)
    ap.add_argument("--cohort", choices=COHORTS)
    ap.add_argument("--model", choices=M.MODELS)
    ap.add_argument("--comparison", choices=tuple(K.COMPARISONS))
    ap.add_argument("--label", choices=F.LABELS)
    ap.add_argument("--index", type=int)
    ap.add_argument("--passes", type=int, default=300)
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    print(socket.gethostname(), flush=True)
    if a.stage in ("preflight", "pretrain", "downstream") and not a.authorized:
        ap.error("Stages that update weights need --authorized")
    if a.stage == "count":
        print(len(pretrain_jobs()), len(downstream_jobs()))
    elif a.stage == "settings":
        for row in P.side_by_side(C.HMP2, C.MSK):
            print(" | ".join(map(str, row)))
    elif a.stage == "prepare":
        F.prepare(a.root, a.cohort, a.passes)
        print("accepted")
    elif a.stage == "preflight":
        return F.preflight(a.root, a.cohort, a.model, a.comparison, a.label)
    elif a.stage == "width":
        print("wide:", F.decide_width(a.root))
    elif a.stage == "release":
        for row in F.release(a.root):
            print(row)
    elif a.stage == "report":
        from . import report
        report.build(a.root, a.output)
    elif a.stage == "pretrain":
        code = pretrain(a.root, a.index, a.max_hours)
        print({0: "finished", 75: "not finished; start again to resume", 76: "failed once; start again for the single retry"}.get(code, "failed"))
        return 75 if code == 76 else code
    else:
        name, model, r, f, repeat, source = downstream_jobs()[a.index]
        cohort, space, entry = F.task(a.root, name, model, True)
        DS.execute(a.root, cohort, space, model, r, f, repeat, source, entry,
                   levels=DS.SENSITIVITY_LEVELS if a.dry else None, evaluate=not a.dry)
        print("finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
