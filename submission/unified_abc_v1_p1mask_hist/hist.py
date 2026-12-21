"""Mask-rate sensitivity of the history-only P1 of comparison B (P1h05, P1h50), all four settings. POST HOC EXPLORATORY.

  P1h05, P1h50   input of P1h15 (visits from the first to the cut, plus the target), with the masked columns of the target
                 nested around the frozen 15% columns at 5% and 50% (the keys of the mask-rate supplement, as P1f05 and P1f50)

Every rule is that of the own-best grid (`submission.unified_abc_v1_p1ctx_own`): each cell is trained alone from the initial
weights of the frozen P1 arm on the frozen plan, selects its own step with the frozen stopping rule, and is fitted downstream
at the sensitivity levels (8, 64) against the frozen B task. The grid code is used unchanged: the two cells are added to its
tables only inside this process (`cells`), so its files, hashes and replay credentials stay as they are. Before a cell of a
setting is trained, the P1 replay credentials of that setting (written by the grid replay) must pass the grid's own check.
Outputs go to the grid's run folders under new names; nothing existing is written.
"""
import contextlib
import json
from pathlib import Path
import sys

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_p1ctx_own import downstream_own as D, own as G

CELLS = {"P1h05": 0.05, "P1h50": 0.50}
CONTEXT = ("P1", "matched")                        # the input of P1h15
OUT_ROOT = G.OUT_ROOT


@contextlib.contextmanager
def cells():
    """Add P1h05 and P1h50 to the grid tables for the duration of the block; restore them exactly afterwards."""
    saved = dict(G.ARMS), dict(G.RATE), G.MASK, D.ARMS
    if set(CELLS) & set(G.ARMS):
        raise ValueError("The grid already defines a history-only mask-rate cell")
    G.ARMS.update({k: CONTEXT for k in CELLS})
    G.RATE.update(CELLS)
    G.MASK = saved[2] + tuple(CELLS)
    D.ARMS = tuple(G.ARMS)
    try:
        yield
    finally:
        G.ARMS.clear()
        G.ARMS.update(saved[0])
        G.RATE.clear()
        G.RATE.update(saved[1])
        G.MASK, D.ARMS = saved[2], saved[3]


def code():
    """Hashes of this package (recorded next to the grid's code in every entry)."""
    P = C.module("provenance")
    here = Path(__file__).resolve().parent
    return {f"hist/{p.name}": P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")}


def check_credentials(root, out_root, name, model):
    """The grid's P1 replay credentials of every repeat of this setting, checked by the grid's own rule."""
    P, PT = C.module("provenance"), C.module("pretrain")
    paths = [G.replay_path(out_root, name, model, "P1", r) for r in range(3)]
    if not all(p.exists() for p in paths):
        raise ValueError("The P1 replay of every repeat of this setting must pass first")
    grid_code = G.entry_for(root, name, model, 0)["code"]
    for r, path in enumerate(paths):
        frozen_sha = P.sha(PT.folder_for(root, name, "main", model, G.COMPARISON, r) / "audit.json")
        G.check_credential(C.read(path), name, model, "P1", r, frozen_sha, grid_code, P.TOLERANCE)


def pretrain(root, out_root, name, model, arm, repeat, max_hours):
    if (name, model) not in G.SETTINGS or arm not in CELLS:
        raise ValueError("Unknown setting or cell")
    with cells():
        dest = G.folder(out_root, name, model, arm, repeat)
        if (dest / "audit.json").exists():
            print("finished earlier")
            return 0
        check_credentials(root, out_root, name, model)
        cohort, space, enc = G.inputs(root, name, model)
        audit = G.frozen_audit(root, name, model, repeat)
        make = lambda: G.OwnRun(cohort, space, enc, model, repeat, audit, arm)  # noqa: E731
        entry = dict(G.entry_for(root, name, model, repeat), hist=code())
        return G.execute(make, dest, entry, max_hours * 3600)


def tasks():
    """(cohort, model, r, f, repeat, arm): every repeat 0 first (later repeats reuse its learning-rate choice)."""
    return [(name, model, r, f, s, arm) for s in range(3) for name, model in G.SETTINGS for arm in CELLS
            for r in range(3) for f in range(5)]


def downstream(root, out_root, index, evaluate=True):
    name, model, r, f, repeat, arm = tasks()[index]
    with cells():
        cohort, space, _ = C.module("freeze").task(root, name, model, True)
        entry = {"pretrain": G.entry_for(root, name, model, repeat), "hist": code(), "task": [name, model, r, f, repeat, arm]}
        return D.execute(root, out_root, cohort, space, model, r, f, repeat, arm, entry, evaluate=evaluate)


def main(argv=None):
    import argparse
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("pretrain", "downstream"))
    ap.add_argument("--cohort", choices=("HMP2", "MSK"))
    ap.add_argument("--model", choices=("M2", "TPG"))
    ap.add_argument("--arm", choices=tuple(CELLS))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2))
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--index", type=int)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    if a.stage == "pretrain":
        if None in (a.cohort, a.model, a.arm, a.repeat):
            ap.error("--cohort, --model, --arm and --repeat are required")
        return pretrain(C.ROOT, OUT_ROOT, a.cohort, a.model, a.arm, a.repeat, a.max_hours)
    if a.index is None:
        ap.error("--index is required")
    out = downstream(C.ROOT, OUT_ROOT, a.index, evaluate=not a.dry)
    print(json.dumps({"task": tasks()[a.index], "fits": sorted(out["fits"]), "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
