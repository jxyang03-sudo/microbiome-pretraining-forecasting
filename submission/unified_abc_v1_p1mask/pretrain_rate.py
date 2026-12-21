"""Single-arm P1 pretraining of comparison B (MSK, M2) at another mask rate; P1 mask-rate
sensitivity plan, revision 2. POST HOC EXPLORATORY.

Everything except the masked columns is taken from the finished frozen B run of the same repeat: training people, plan
(people, target visits, cuts and order of every step), P1 context, initial weights, training seeds, validation panel and the
number of updates (its common checkpoint). The masked columns of every target are nested around its frozen 15% mask
(feasibility.nested): 5% is a subset, 50% a superset. Training runs to the frozen common step without early stopping; the
encoder at that step is published. Validation losses on the panel with the same nested masks are descriptive only.

REPLAY (15%) reproduces the frozen P1 arm: the untrained validation loss and every validation point reached must match the
archive within the frozen tolerance. It is the acceptance check before any new rate is trained.

Nothing is written into the frozen run folder; the frozen archive is only read.
"""
import copy
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch

from submission.unified_abc_v1 import common as C
from . import feasibility as V

COHORT, MODEL, COMPARISON = "MSK", "M2", "B"
RATES = (0.05, 0.50)
REPLAY = 0.15
OUT_ROOT = Path("benchmarks/unified_abc_v1_p1mask/runs")


def modules():
    return (C.module(x) for x in ("core", "tasks", "pretrain", "models", "cohorts", "provenance"))


def label(rate):
    return f"P1m{int(round(rate * 100)):02d}"


def folder(out_root, rate, repeat):
    return Path(out_root) / "pretrain" / f"{COHORT}_{MODEL}_{COMPARISON}_{label(rate)}_{repeat}"


def check_frozen(audit, space, repeat):
    K = C.module("core")
    want = {"comparison": COMPARISON, "model": MODEL, "variant": "main", "repeat": repeat, "arms": ["P2", "P1"],
            "sampling_seed": K.SEEDS[repeat], "transform": space.digest()}
    bad = [k for k, v in want.items() if audit.get(k) != v]
    if bad or audit["status"] not in ("stopped", "budget-truncated"):
        raise ValueError(f"The frozen audit is foreign or not final: {bad or audit['status']}")


def check_plan(plan, audit):
    """The frozen plan, replayed over the whole archived run, must give the archived supervision digest of both arms."""
    K = C.module("core")
    stream = K.digest([])
    for step in range(1, audit["total_updates"] + 1):
        stream = K.digest([stream, rows_audit(V.plan_rows(plan, step))])
    if audit["supervision_sha256"] != [stream, stream]:
        raise ValueError("The replayed plan differs from the archived supervision")


def rows_audit(rows):
    return [[k, s, int(j), int(c), cols.tolist()] for k, s, j, c, cols in rows]


def archived_p1(audit, step):
    """Archived validation loss of the frozen P1 arm at one validation point (None if the archive has no such point)."""
    row = [t for t in audit["trace"] if t[0] == step]
    return None if not row else row[0][2] * audit["baseline_losses"][1]


class RateRun:
    def __init__(self, cohort, space, enc, repeat, rate, audit, stop_at=None, check=True):
        K, tasks, PT, M, CO, P = modules()
        if rate not in (*RATES, REPLAY):
            raise ValueError(f"Unknown rate {rate}")
        check_frozen(audit, space, repeat)
        self.rate, self.repeat, self.audit_in, self.enc, self.width = rate, repeat, audit, enc, space.width
        train, val = PT.people_for(cohort, "main")
        self.plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[repeat])
        if self.plan.S != audit["S"]:
            raise ValueError("The plan differs from the archive")
        if check:
            check_plan(self.plan, audit)
        panel = tasks.Panel(COMPARISON, cohort, enc, val)
        if K.digest(panel.audit) != audit["panel"]["sha256"]:
            raise ValueError("The validation panel differs from the archive")
        items = []
        for n, ((e, ex), (_, _, i, _, cols)) in enumerate(zip(panel.items[1], panel.audit, strict=True)):
            mask = np.zeros_like(ex["target_mask"])
            mask[i, V.nested(cols, self.width, [0, n])[rate]] = True
            items.append((e, dict(ex, target_mask=mask)))
        self.panel = copy.copy(panel)
        self.panel.items = (panel.items[0], items)
        self.panel_masks = K.digest([np.flatnonzero(ex["target_mask"].any(0)).tolist() for _, ex in items])
        self.seeds = M.pretrain_seeds(MODEL, repeat)
        if self.seeds != audit["seeds"]:
            raise ValueError("The training seeds differ from the archive")
        self.net = M.make(MODEL, space.width, self.seeds, CO.patch_width(cohort.params))
        self.net.pretext["p2"].load_state_dict(self.net.pretext["p1"].state_dict(), strict=True)
        self.initial = PT.state_digest(self.net.state_dict())
        if self.initial != audit["initial_sha256"][1]:
            raise ValueError("The initial weights differ from the frozen P1 arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=C.module("pretrain").T.LR, weight_decay=C.module("pretrain").T.WD)
        self.target = audit["common_step"] if stop_at is None else int(stop_at)
        if not 0 < self.target <= audit["common_step"]:
            raise ValueError("The run must stop at or before the frozen common step")
        self.interval = max(self.plan.S, 64)
        self.base = PT.panel_loss(self.net, self.panel, 1, False)
        if not np.isfinite(self.base):
            raise FloatingPointError("Nonfinite untrained validation loss")
        if rate == REPLAY and not np.isclose(self.base, audit["baseline_losses"][1], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The replay does not reproduce the untrained validation loss")
        self.step, self.cells, self.history, self.encoder = 0, 0, [], None
        self.stream, self.masks = K.digest([]), K.digest([])

    @property
    def running(self):
        return self.step < self.target

    def batch(self, step):
        """(P1 batch at this rate, original rows, rate columns) of one step."""
        tasks = C.module("tasks")
        rows = V.plan_rows(self.plan, step)
        cols = [V.nested(c, self.width, [1, self.repeat, step, pos])[self.rate] for pos, (*_, c) in enumerate(rows)]
        batch = tasks.collate([tasks.p1_example(self.enc, s, self.plan.context[s], j, c, False)
                               for (_, s, j, _, _), c in zip(rows, cols, strict=True)])
        return batch, rows, cols

    def advance(self):
        """One update; True at a validation point."""
        K, _, PT, _, _, P = modules()
        self.step += 1
        batch, rows, cols = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, False, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.stream = K.digest([self.stream, rows_audit(rows)])
        self.masks = K.digest([self.masks, [c.tolist() for c in cols]])
        if self.step % self.interval and self.step != self.target:
            return False
        loss = PT.panel_loss(self.net, self.panel, 1, False)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.rate == REPLAY:
            want = archived_p1(self.audit_in, self.step)
            if want is not None and not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The replay differs from the frozen P1 arm at step {self.step}")
        if self.step == self.target:
            self.encoder = self.net.encoder_state()
        return True

    def identity(self):
        return {"rate": self.rate, "repeat": self.repeat, "target": self.target, "initial": self.initial, "S": self.plan.S,
                "panel_masks": self.panel_masks, "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][1]]}

    def state(self):
        return {"identity": self.identity(), "step": self.step, "cells": self.cells, "history": self.history,
                "stream": self.stream, "masks": self.masks, "net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "encoder": self.encoder, "torch_rng": torch.get_rng_state()}

    def restore(self, s):
        if s["identity"] != self.identity():
            raise ValueError("The checkpoint belongs to another task")
        self.step, self.cells, self.history = s["step"], s["cells"], [list(x) for x in s["history"]]
        self.stream, self.masks, self.encoder = s["stream"], s["masks"], s["encoder"]
        self.net.load_state_dict(s["net"], strict=True)
        self.opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])

    def audit(self):
        PT, M = C.module("pretrain"), C.module("models")
        if self.encoder is None:
            raise ValueError("The run has not reached its last step")
        return {"cohort": COHORT, "model": MODEL, "comparison": COMPARISON, "arm": "P1", "rate": self.rate, "repeat": self.repeat,
                "counts": V.count(self.width, self.rate), "updates": self.step, "frozen_common_step": self.audit_in["common_step"],
                "supervised_cells": self.cells, "supervision_sha256": self.stream, "mask_sha256": self.masks,
                "panel_mask_sha256": self.panel_masks, "initial_sha256": self.initial, "baseline_loss": self.base,
                "trace": self.history, "transform": self.audit_in["transform"], "panel_sha256": self.audit_in["panel"]["sha256"],
                "encoder": [self.step, PT.state_digest(self.encoder)], "parameters": M.parameter_counts(self.net),
                "nest_seed": V.SEED_NEST, "nest_key": V.KEYS[self.rate]}


def write_atomic(path, payload):
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def execute(make, dest, entry, max_seconds):
    """One process slice. Returns 0 finished, 75 continue in a new process, 76 failed once, 1 failed twice."""
    P = C.module("provenance")
    dest = Path(dest)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with P.exclusive(dest):
        if (dest / "audit.json").exists():
            raise FileExistsError(dest / "audit.json")
        failures = sorted(dest.glob("failure_*.json"))
        if len(failures) >= 2:
            return 1
        P.claim(dest / "entry.json", entry)
        attempt = len(failures)
        ck, started, run = dest / f"checkpoint_{attempt}.pt", time.perf_counter(), None
        try:
            run = make()
            if ck.exists():
                run.restore(torch.load(ck, weights_only=False))
            with open(dest / "slices.txt", "a", encoding="utf-8") as log:
                log.write(f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID', '-')} {os.getpid()} attempt {attempt} starts at step {run.step}\n")
            while run.running:
                if run.advance():
                    write_atomic(ck, run.state())
                    if run.running and time.perf_counter() - started > max_seconds:
                        return 75
        except FloatingPointError as e:
            P.write_json_atomic(dest / f"failure_{attempt + 1}.json", {"step": None if run is None else run.step, "reason": str(e),
                                                                       "host": socket.gethostname()})
            return 76 if attempt == 0 else 1
        write_atomic(dest / "encoder_common.pt", {"step": run.step, "state": run.encoder})
        P.write_json_atomic(dest / "audit.json", dict(run.audit(), entry=entry))
        return 0


def load_encoder(out_root, rate, repeat, space):
    """(state, audit) of a finished run; digest, step, rate, repeat and transform are checked."""
    PT = C.module("pretrain")
    dest = folder(out_root, rate, repeat)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_common.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or audit["updates"] != audit["frozen_common_step"]:
        raise ValueError("The encoder differs from its audit")
    if (audit["rate"], audit["repeat"], audit["transform"]) != (rate, repeat, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ command line
def frozen_audit(root, repeat):
    return C.read(C.module("pretrain").folder_for(root, COHORT, "main", MODEL, COMPARISON, repeat) / "audit.json")


def inputs(root):
    """Cohort, transformation and encodings checked against the frozen manifest, as every frozen task does."""
    CO, F = C.module("cohorts"), C.module("freeze")
    cohort = CO.load(COHORT)
    _, space = F.verify(root, COHORT, cohort)
    if F.is_wide(root, COHORT, MODEL):
        raise ValueError("Unexpected wide setting")
    return cohort, space, F.encode_pool(cohort, space)


def entry_for(root, repeat):
    P = C.module("provenance")
    here = Path(__file__).resolve().parent
    return {"frozen_audit": P.sha(C.module("pretrain").folder_for(root, COHORT, "main", MODEL, COMPARISON, repeat) / "audit.json"),
            "frozen_entry": C.module("freeze").formal_entry(root, COHORT, MODEL),
            "code": {p.name: P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")},
            "environment": P.environment()}


def replay(root, out_root, repeat, points=2):
    """Acceptance and timing: 15% from scratch to the second validation point of the frozen P1 arm (no encoder kept)."""
    P = C.module("provenance")
    cohort, space, enc = inputs(root)
    audit = frozen_audit(root, repeat)
    began = time.perf_counter()
    run = RateRun(cohort, space, enc, repeat, REPLAY, audit, stop_at=points * max(audit["S"], 64))
    built = time.perf_counter()
    while run.running:
        run.advance()
    seconds = time.perf_counter() - built
    out = {"repeat": repeat, "rate": REPLAY, "updates": run.step, "baseline": [run.base, audit["baseline_losses"][1]],
           "points": [[s, v, archived_p1(audit, s)] for s, v in run.history], "tolerance": P.TOLERANCE,
           "seconds_setup": built - began, "seconds_per_update": seconds / run.step, "host": socket.gethostname(),
           "entry": entry_for(root, repeat)}
    dest = Path(out_root) / "replay" / f"replay_{repeat}.json"
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, rate, repeat, max_hours):
    if rate not in RATES:
        raise ValueError("Only the new rates are trained")
    for r in range(3):
        if not (Path(out_root) / "replay" / f"replay_{r}.json").exists():
            raise ValueError("The 15% replay of every repeat must pass first")
    if (folder(out_root, rate, repeat) / "audit.json").exists():
        print("finished earlier")                  # a later segment of a chain whose run has ended
        return 0
    cohort, space, enc = inputs(root)
    audit = frozen_audit(root, repeat)
    make = lambda: RateRun(cohort, space, enc, repeat, rate, audit)  # noqa: E731
    return execute(make, folder(out_root, rate, repeat), entry_for(root, repeat), max_hours * 3600)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("replay", "pretrain"))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--rate", type=float, choices=RATES)
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    print(socket.gethostname(), flush=True)
    if a.stage == "replay":
        out = replay(C.ROOT, OUT_ROOT, a.repeat)
        print(json.dumps({k: out[k] for k in ("baseline", "points", "seconds_per_update")}))
        return 0
    if a.rate is None:
        ap.error("--rate is required")
    return pretrain(C.ROOT, OUT_ROOT, a.rate, a.repeat, a.max_hours)


if __name__ == "__main__":
    import sys
    sys.exit(main())
