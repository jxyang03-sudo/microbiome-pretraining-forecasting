"""History-matched P1 of comparison B (MSK, M2); decision on the matched history of P1.
POST HOC EXPLORATORY.

Every pretraining example reuses the frozen B row of the P2 arm: person, segment, target visit, cut and target time. The
matched P1 input is exactly the history P2 sees (visits 0..cut) plus the unmasked features of the target visit; the loss covers
the masked features of the target visit only. Visits between the cut and the target, and visits after the target, never enter.
Masked columns are those of the frozen 15% P1 arm, or nested around them for 5% and 50% (feasibility.nested, same keys as the
mask-rate supplement). Everything else is taken from the frozen B run of the same repeat: plan, initial weights of the P1 arm,
training seeds, validation panel rows and the number of updates (the frozen common step).

`context="single"` is the separate view of comparison A applied to the B rows: the target visit alone, with its own time
coordinate (frozen tasks.p1_example with single=True); no other visit enters.

`context="full"` keeps the frozen P1 context (all visits of the segment); at 15% it must reproduce the frozen P1 arm and is the
acceptance check that this class shares the frozen machinery. `counts` reports, read-only, what the matched input removes.
"""
import copy
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np
import torch

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_p1mask import feasibility as V, pretrain_rate as R

COHORT, MODEL, COMPARISON = R.COHORT, R.MODEL, R.COMPARISON
RATES = (0.15, 0.05, 0.50)                      # 15% first: the matched reference
CONTEXTS = ("matched", "single", "full")
LETTER = {"matched": "h", "single": "s", "full": "f"}
OUT_ROOT = Path("benchmarks/unified_abc_v1_p1ctx/runs")
COUNTS = Path("benchmarks/unified_abc_v1_p1ctx/counts.json")


def visits_for(context, n, target, cut):
    """Visit indices of the P1 input (the target included; its masked cells are hidden by the frozen collate)."""
    if context == "full":
        return tuple(range(n))
    if context == "single":
        if not 0 <= target < n:
            raise ValueError("The target visit is outside the segment")
        return (target,)
    if context == "matched":
        if not 0 < cut < target < n:
            raise ValueError("A matched example needs a cut before its target")
        return tuple(range(cut + 1)) + (target,)
    raise ValueError(context)


def label(rate, context="matched"):
    return f"P1{LETTER[context]}{int(round(rate * 100)):02d}"


def folder(out_root, rate, repeat, context="matched"):
    return Path(out_root) / "pretrain" / f"{COHORT}_{MODEL}_{COMPARISON}_{label(rate, context)}_{repeat}"


class MatchedRun:
    def __init__(self, cohort, space, enc, repeat, rate, audit, context="matched", stop_at=None, check=True):
        K, tasks, PT, M, CO, P = R.modules()
        if rate not in RATES or context not in CONTEXTS:
            raise ValueError(f"Unknown rate or context {rate} {context}")
        R.check_frozen(audit, space, repeat)
        self.rate, self.repeat, self.context, self.audit_in, self.enc, self.width = rate, repeat, context, audit, enc, space.width
        train, val = PT.people_for(cohort, "main")
        self.plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[repeat])
        if self.plan.S != audit["S"]:
            raise ValueError("The plan differs from the archive")
        if check:
            R.check_plan(self.plan, audit)
        panel = tasks.Panel(COMPARISON, cohort, enc, val)
        if K.digest(panel.audit) != audit["panel"]["sha256"]:
            raise ValueError("The validation panel differs from the archive")
        items = []
        for n, ((e, _), (_, s, i, cut, cols)) in enumerate(zip(panel.items[1], panel.audit, strict=True)):
            c = V.nested(cols, self.width, [0, n])[rate]
            items.append(tasks.p1_example(enc, s, visits_for(context, len(enc[s].weeks), i, cut), i, c, context == "single"))
        self.panel = copy.copy(panel)
        self.panel.items = (panel.items[0], items)
        self.panel_inputs = K.digest([[ex["inp"].tolist(), np.flatnonzero(ex["target_mask"].any(0)).tolist()] for _, ex in items])
        self.seeds = M.pretrain_seeds(MODEL, repeat)
        if self.seeds != audit["seeds"]:
            raise ValueError("The training seeds differ from the archive")
        self.net = M.make(MODEL, space.width, self.seeds, CO.patch_width(cohort.params))
        self.net.pretext["p2"].load_state_dict(self.net.pretext["p1"].state_dict(), strict=True)
        self.initial = PT.state_digest(self.net.state_dict())
        if self.initial != audit["initial_sha256"][1]:
            raise ValueError("The initial weights differ from the frozen P1 arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=PT.T.LR, weight_decay=PT.T.WD)
        self.target = audit["common_step"] if stop_at is None else int(stop_at)
        if not 0 < self.target <= audit["common_step"]:
            raise ValueError("The run must stop at or before the frozen common step")
        self.interval = max(self.plan.S, 64)
        self.replay = context == "full" and rate == R.REPLAY
        self.base = PT.panel_loss(self.net, self.panel, 1, False)
        if not np.isfinite(self.base):
            raise FloatingPointError("Nonfinite untrained validation loss")
        if self.replay and not np.isclose(self.base, audit["baseline_losses"][1], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The full-context replay does not reproduce the untrained validation loss")
        self.step, self.cells, self.history, self.encoder = 0, 0, [], None
        self.stream, self.inputs = K.digest([]), K.digest([])

    @property
    def running(self):
        return self.step < self.target

    def batch(self, step):
        """(P1 batch, original rows, masked columns, input visits) of one step."""
        tasks = C.module("tasks")
        rows = V.plan_rows(self.plan, step)
        cols = [V.nested(c, self.width, [1, self.repeat, step, pos])[self.rate] for pos, (*_, c) in enumerate(rows)]
        visits = [visits_for(self.context, len(self.enc[s].weeks), j, cut) for _, s, j, cut, _ in rows]
        batch = tasks.collate([tasks.p1_example(self.enc, s, v, j, c, self.context == "single")
                               for (_, s, j, _, _), c, v in zip(rows, cols, visits, strict=True)])
        return batch, rows, cols, visits

    def advance(self):
        K, _, PT, _, _, P = R.modules()
        self.step += 1
        batch, rows, cols, visits = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, False, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.stream = K.digest([self.stream, R.rows_audit(rows)])
        self.inputs = K.digest([self.inputs, [[list(v), c.tolist()] for v, c in zip(visits, cols)]])
        if self.step % self.interval and self.step != self.target:
            return False
        loss = PT.panel_loss(self.net, self.panel, 1, False)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.replay:
            want = R.archived_p1(self.audit_in, self.step)
            if want is not None and not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The full-context replay differs from the frozen P1 arm at step {self.step}")
        if self.step == self.target:
            self.encoder = self.net.encoder_state()
        return True

    def identity(self):
        return {"rate": self.rate, "context": self.context, "repeat": self.repeat, "target": self.target, "initial": self.initial,
                "S": self.plan.S, "panel_inputs": self.panel_inputs,
                "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][1]]}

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
        return {"cohort": COHORT, "model": MODEL, "comparison": COMPARISON, "arm": "P1", "context": self.context,
                "rate": self.rate, "repeat": self.repeat, "counts": V.count(self.width, self.rate), "updates": self.step,
                "frozen_common_step": self.audit_in["common_step"], "supervised_cells": self.cells,
                "supervision_sha256": self.stream, "input_sha256": self.inputs, "panel_input_sha256": self.panel_inputs,
                "initial_sha256": self.initial, "baseline_loss": self.base, "trace": self.history,
                "transform": self.audit_in["transform"], "panel_sha256": self.audit_in["panel"]["sha256"],
                "encoder": [self.step, PT.state_digest(self.encoder)], "parameters": M.parameter_counts(self.net),
                "nest_seed": V.SEED_NEST, "nest_key": V.KEYS[self.rate]}


def load_encoder(out_root, rate, repeat, space, context="matched"):
    PT = C.module("pretrain")
    dest = folder(out_root, rate, repeat, context)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_common.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or audit["updates"] != audit["frozen_common_step"]:
        raise ValueError("The encoder differs from its audit")
    if (audit["rate"], audit["repeat"], audit["context"], audit["transform"]) != (rate, repeat, context, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ read-only counts
def removed(n, target, cut):
    """(visits between cut and target, visits after target, original P1 context size, matched input size).

    The matched input is the history (cut + 1 visits) plus the target; the full-context P2 sees n - 1 visits."""
    return target - cut - 1, n - target - 1, n, cut + 2


def count_summary(rows, weights=None):
    """rows: [removed()] -> shares and distributions."""
    K = C.module("core")
    a = np.array(rows, float)
    w = np.ones(len(a)) if weights is None else np.asarray(weights, float)
    mean = lambda v: float(np.sum(v * w) / np.sum(w))  # noqa: E731
    q = lambda v: {f"q{p}": K.weighted_quantile(v, w, p / 100) for p in (10, 50, 90)}  # noqa: E731
    between, after, full, matched = a.T
    gone = between + after
    return {"targets": len(a), "share_between": mean(between > 0), "share_after": mean(after > 0), "share_any": mean(gone > 0),
            "between": {"mean": mean(between), **q(between)}, "after": {"mean": mean(after), **q(after)},
            "full_context": {"mean": mean(full), **q(full)}, "matched_input": {"mean": mean(matched), **q(matched)},
            "history": {"mean": mean(matched - 1), **q(matched - 1)}, "share_history_two": mean(matched - 1 == 2),
            "removed_share_of_context": {"mean": mean(gone / full)}}


def counts(cohort, space, enc, audits):
    """Training targets of each seed up to its common step (plan checked against the archive) and the validation panel."""
    K, tasks, PT = (C.module(x) for x in ("core", "tasks", "pretrain"))
    train, val = PT.people_for(cohort, "main")
    panel = tasks.Panel(COMPARISON, cohort, enc, val)
    out = {"note": "POST HOC EXPLORATORY, INTERNAL. Read-only counts of the visits the history-matched P1 removes.",
           "panel": None, "training": {}}
    for r, a in sorted(audits.items()):
        R.check_frozen(a, space, r)
        if K.digest(panel.audit) != a["panel"]["sha256"]:
            raise ValueError("The rebuilt validation panel differs from the archive")
        plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[r])
        R.check_plan(plan, a)
        rows = [removed(len(enc[s].weeks), j, c) for step in range(1, a["common_step"] + 1)
                for _, s, j, c, _ in V.plan_rows(plan, step)]
        out["training"][str(r)] = count_summary(rows)
    out["panel"] = count_summary([removed(len(enc[s].weeks), i, c) for _, s, i, c, _ in panel.audit], panel.weights)
    return json.loads(json.dumps(out, allow_nan=False))


# ------------------------------------------------------------------ command line
def entry_for(root, repeat):
    P = C.module("provenance")
    here = Path(__file__).resolve().parent
    base = R.entry_for(root, repeat)
    base["code"] = {**{f"p1mask/{k}": v for k, v in base["code"].items()},
                    **{f"p1ctx/{p.name}": P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")}}
    return base


def replay(root, out_root, repeat, points=2):
    """Acceptance: full context at 15% reproduces the frozen P1 arm through two validation points; matched and single timing."""
    P = C.module("provenance")
    cohort, space, enc = R.inputs(root)
    audit = R.frozen_audit(root, repeat)
    stop = points * max(audit["S"], 64)
    out = {"repeat": repeat, "tolerance": P.TOLERANCE, "host": socket.gethostname(), "entry": entry_for(root, repeat)}
    for context in ("full", "matched", "single"):
        run = MatchedRun(cohort, space, enc, repeat, 0.15, audit, context=context, stop_at=stop, check=context == "full")
        began = time.perf_counter()
        while run.running:
            run.advance()
        out[context] = {"baseline": run.base, "points": [[s, v, R.archived_p1(audit, s)] for s, v in run.history],
                        "seconds_per_update": (time.perf_counter() - began) / run.step, "cells": run.cells}
    out["full"]["archived_baseline"] = audit["baseline_losses"][1]
    dest = Path(out_root) / "replay" / f"replay_{repeat}.json"
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, rate, repeat, max_hours, context="matched"):
    if context not in ("matched", "single") or rate not in RATES:
        raise ValueError("Unknown rate or context")
    if (folder(out_root, rate, repeat, context) / "audit.json").exists():
        print("finished earlier")
        return 0
    for r in range(3):
        if not (Path(out_root) / "replay" / f"replay_{r}.json").exists():
            raise ValueError("The full-context replay of every repeat must pass first")
    cohort, space, enc = R.inputs(root)
    audit = R.frozen_audit(root, repeat)
    make = lambda: MatchedRun(cohort, space, enc, repeat, rate, audit, context=context)  # noqa: E731
    return R.execute(make, folder(out_root, rate, repeat, context), entry_for(root, repeat), max_hours * 3600)


def run_counts(root, out):
    D = __import__("submission.unified_abc_v1_detection.decompose", fromlist=["publish"])
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    cohort, space, enc = R.inputs(root)
    data = json.dumps(counts(cohort, space, enc, {r: R.frozen_audit(root, r) for r in range(3)}), indent=1).encode("utf-8")
    D.publish(out, data)
    print(out, D.sha(data))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("counts", "replay", "pretrain"))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2))
    ap.add_argument("--rate", type=float, choices=RATES)
    ap.add_argument("--context", choices=("matched", "single"), default="matched")
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if a.stage == "counts":
        run_counts(C.ROOT, COUNTS)
        return 0
    if not a.authorized or a.repeat is None:
        ap.error("Stages that update weights need --authorized and --repeat")
    print(socket.gethostname(), flush=True)
    if a.stage == "replay":
        out = replay(C.ROOT, OUT_ROOT, a.repeat)
        print(json.dumps({k: out[k]["points"] for k in ("full", "matched", "single")}))
        return 0
    if a.rate is None:
        ap.error("--rate is required")
    return pretrain(C.ROOT, OUT_ROOT, a.rate, a.repeat, a.max_hours, a.context)


if __name__ == "__main__":
    sys.exit(main())
