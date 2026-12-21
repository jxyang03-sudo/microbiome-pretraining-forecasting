"""Full-context P2 of comparison B (MSK, M2): the second new cell of the 2 x 2 (task x context) on the B targets.
POST HOC EXPLORATORY.

            context: up to the cut          whole segment except the target
  P1 15%    history-matched P1 (matched.py)  frozen P1
  P2        frozen P2                        full-context P2 (this module)

Every pretraining example reuses the frozen B row: person, segment, target visit and target time. The full-context P2 input
is every visit of the segment except the target (the visits up to the cut, between the cut and the target, and after the
target: exactly the visits the frozen P1 sees besides the target); the query is the target visit, whose values never enter the
input (the frozen collate takes input values from `inp` only, and the frozen M2 refuses overlapping input and target cells).
All features of the target are predicted, as in the frozen P2. Initial weights of the P2 arm, training seeds, plan, validation
panel rows and the number of updates (the frozen common step) are those of the frozen B run of the same repeat.

`context="past"` keeps the frozen P2 input (visits 0..cut); it must reproduce the frozen P2 arm and is the acceptance check.
"""
import copy
import json
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_p1mask import feasibility as V, pretrain_rate as R
from . import matched as X

CONTEXTS = ("full", "past")
OUT_ROOT = X.OUT_ROOT
LABEL = "P2f"


def visits_for(context, n, target, cut):
    """Input visit indices of a P2 example; the target is never among them."""
    if not 0 < cut < target < n:
        raise ValueError("A P2 example needs a cut before its target")
    if context == "past":
        return tuple(range(cut + 1))
    if context == "full":
        return tuple(v for v in range(n) if v != target)
    raise ValueError(context)


def example(enc, sid, visits, target):
    if target in visits:
        raise ValueError("The target visit may not be an input")
    return enc[sid], {"pid": sid, "inp": np.array(visits), "query": np.array([target])}


def folder(out_root, repeat, context="full"):
    return Path(out_root) / "pretrain" / f"{X.COHORT}_{X.MODEL}_{X.COMPARISON}_{LABEL if context == 'full' else 'P2p'}_{repeat}"


def archived_p2(audit, step):
    row = [t for t in audit["trace"] if t[0] == step]
    return None if not row else row[0][1] * audit["baseline_losses"][0]


class P2Run:
    def __init__(self, cohort, space, enc, repeat, audit, context="full", stop_at=None, check=True):
        K, tasks, PT, M, CO, P = R.modules()
        if context not in CONTEXTS:
            raise ValueError(f"Unknown context {context}")
        R.check_frozen(audit, space, repeat)
        self.repeat, self.context, self.audit_in, self.enc, self.width = repeat, context, audit, enc, space.width
        train, val = PT.people_for(cohort, "main")
        self.plan = tasks.Plan(X.COMPARISON, cohort, enc, train, K.SEEDS[repeat])
        if self.plan.S != audit["S"]:
            raise ValueError("The plan differs from the archive")
        if check:
            R.check_plan(self.plan, audit)
        panel = tasks.Panel(X.COMPARISON, cohort, enc, val)
        if K.digest(panel.audit) != audit["panel"]["sha256"]:
            raise ValueError("The validation panel differs from the archive")
        items = [example(enc, s, visits_for(context, len(enc[s].weeks), i, cut), i) for _, s, i, cut, _ in panel.audit]
        self.panel = copy.copy(panel)
        self.panel.items = (items, panel.items[1])
        self.panel_inputs = K.digest([ex["inp"].tolist() for _, ex in items])
        self.seeds = M.pretrain_seeds(X.MODEL, repeat)
        if self.seeds != audit["seeds"]:
            raise ValueError("The training seeds differ from the archive")
        self.net = M.make(X.MODEL, space.width, self.seeds, CO.patch_width(cohort.params))
        self.net.pretext["p2"].load_state_dict(self.net.pretext["p1"].state_dict(), strict=True)
        self.initial = PT.state_digest(self.net.state_dict())
        if self.initial != audit["initial_sha256"][0]:
            raise ValueError("The initial weights differ from the frozen P2 arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=PT.T.LR, weight_decay=PT.T.WD)
        self.target = audit["common_step"] if stop_at is None else int(stop_at)
        if not 0 < self.target <= audit["common_step"]:
            raise ValueError("The run must stop at or before the frozen common step")
        self.interval = max(self.plan.S, 64)
        self.replay = context == "past"
        self.base = PT.panel_loss(self.net, self.panel, 0, True)
        if not np.isfinite(self.base):
            raise FloatingPointError("Nonfinite untrained validation loss")
        if self.replay and not np.isclose(self.base, audit["baseline_losses"][0], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The past-context replay does not reproduce the untrained validation loss")
        self.step, self.cells, self.history, self.encoder = 0, 0, [], None
        self.stream, self.inputs = K.digest([]), K.digest([])

    @property
    def running(self):
        return self.step < self.target

    def batch(self, step):
        tasks = C.module("tasks")
        rows = V.plan_rows(self.plan, step)
        visits = [visits_for(self.context, len(self.enc[s].weeks), j, cut) for _, s, j, cut, _ in rows]
        batch = tasks.collate([example(self.enc, s, v, j) for (_, s, j, _, _), v in zip(rows, visits, strict=True)])
        return batch, rows, visits

    def advance(self):
        K, _, PT, _, _, P = R.modules()
        self.step += 1
        batch, rows, visits = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, True, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.stream = K.digest([self.stream, R.rows_audit(rows)])
        self.inputs = K.digest([self.inputs, [list(v) for v in visits]])
        if self.step % self.interval and self.step != self.target:
            return False
        loss = PT.panel_loss(self.net, self.panel, 0, True)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.replay:
            want = archived_p2(self.audit_in, self.step)
            if want is not None and not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The past-context replay differs from the frozen P2 arm at step {self.step}")
        if self.step == self.target:
            self.encoder = self.net.encoder_state()
        return True

    def identity(self):
        return {"task": "P2", "context": self.context, "repeat": self.repeat, "target": self.target, "initial": self.initial,
                "S": self.plan.S, "panel_inputs": self.panel_inputs,
                "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][0]]}

    def state(self):
        return {"identity": self.identity(), "step": self.step, "cells": self.cells, "history": self.history,
                "stream": self.stream, "inputs": self.inputs, "net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "encoder": self.encoder, "torch_rng": torch.get_rng_state()}

    def restore(self, s):
        if s["identity"] != self.identity():
            raise ValueError("The checkpoint belongs to another task")
        self.step, self.cells, self.history = s["step"], s["cells"], [list(x) for x in s["history"]]
        self.stream, self.inputs, self.encoder = s["stream"], s["inputs"], s["encoder"]
        self.net.load_state_dict(s["net"], strict=True)
        self.opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])

    def audit(self):
        PT, M = C.module("pretrain"), C.module("models")
        if self.encoder is None:
            raise ValueError("The run has not reached its last step")
        return {"cohort": X.COHORT, "model": X.MODEL, "comparison": X.COMPARISON, "arm": "P2", "context": self.context,
                "repeat": self.repeat, "updates": self.step, "frozen_common_step": self.audit_in["common_step"],
                "supervised_cells": self.cells, "supervision_sha256": self.stream, "input_sha256": self.inputs,
                "panel_input_sha256": self.panel_inputs, "initial_sha256": self.initial, "baseline_loss": self.base,
                "trace": self.history, "transform": self.audit_in["transform"], "panel_sha256": self.audit_in["panel"]["sha256"],
                "encoder": [self.step, PT.state_digest(self.encoder)], "parameters": M.parameter_counts(self.net)}


def load_encoder(out_root, repeat, space, context="full"):
    PT = C.module("pretrain")
    dest = folder(out_root, repeat, context)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_common.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or audit["updates"] != audit["frozen_common_step"]:
        raise ValueError("The encoder differs from its audit")
    if (audit["arm"], audit["repeat"], audit["context"], audit["transform"]) != ("P2", repeat, context, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ command line
def replay(root, out_root, repeat, points=2):
    """Acceptance: the past context reproduces the frozen P2 arm through two validation points; full-context timing."""
    P = C.module("provenance")
    cohort, space, enc = R.inputs(root)
    audit = R.frozen_audit(root, repeat)
    stop = points * max(audit["S"], 64)
    out = {"repeat": repeat, "tolerance": P.TOLERANCE, "host": socket.gethostname(), "entry": X.entry_for(root, repeat)}
    for context in ("past", "full"):
        run = P2Run(cohort, space, enc, repeat, audit, context=context, stop_at=stop, check=context == "past")
        began = time.perf_counter()
        while run.running:
            run.advance()
        out[context] = {"baseline": run.base, "points": [[s, v, archived_p2(audit, s)] for s, v in run.history],
                        "seconds_per_update": (time.perf_counter() - began) / run.step, "cells": run.cells}
    out["past"]["archived_baseline"] = audit["baseline_losses"][0]
    dest = Path(out_root) / "replay_p2" / f"replay_{repeat}.json"
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, repeat, max_hours):
    if (folder(out_root, repeat) / "audit.json").exists():
        print("finished earlier")
        return 0
    for r in range(3):
        if not (Path(out_root) / "replay_p2" / f"replay_{r}.json").exists():
            raise ValueError("The past-context replay of every repeat must pass first")
    cohort, space, enc = R.inputs(root)
    audit = R.frozen_audit(root, repeat)
    make = lambda: P2Run(cohort, space, enc, repeat, audit)  # noqa: E731
    return R.execute(make, folder(out_root, repeat), X.entry_for(root, repeat), max_hours * 3600)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("replay", "pretrain"))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    print(socket.gethostname(), flush=True)
    if a.stage == "replay":
        out = replay(C.ROOT, OUT_ROOT, a.repeat)
        print(json.dumps({k: out[k]["points"] for k in ("past", "full")}))
        return 0
    return pretrain(C.ROOT, OUT_ROOT, a.repeat, a.max_hours)


if __name__ == "__main__":
    sys.exit(main())
