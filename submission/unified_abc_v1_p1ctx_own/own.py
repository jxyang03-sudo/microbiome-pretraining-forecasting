"""Task x context grid of comparison B with every cell at its own best step (all four settings). POST HOC EXPLORATORY.

            context: target visit only   up to the cut (+ target)   whole segment
  P1 15%    P1s15                        P1h15                      P1f15 (frozen P1 input)
  P2        -                            P2p (frozen P2 input)      P2f (every visit except the target)

Mask-rate sensitivity (same rule): P1f05 and P1f50, the frozen P1 input at 5% and 50%, with the masked columns nested around
the frozen 15% columns (feasibility.nested, keys of the mask-rate supplement: training [1, repeat, step, position], panel
[0, row]); downstream at the sensitivity levels only.

Every cell is trained alone and selects its own step with the frozen stopping rule applied to its own validation loss: the
frozen PairedStop fed the same normalised loss as both of its arms (eligible from the frozen minimum amount once every
training person has been seen, patience, reset threshold and budget unchanged; the joint score is then the cell's own
normalised loss). The encoder at the best step is published. The two frozen inputs (P1f15, P2p) are trained again in the
same way so that all five cells follow one rule; their trajectories are those of the frozen arms (checked by the replay).

Everything else is taken from the frozen B run of the same setting and repeat: training people, plan (people, target visits,
cuts and order of every step, also past the archived end), the frozen 15% mask columns, initial weights of the arm, training
seeds and validation panel rows. Cohort, transformation and encodings come from the frozen task loader (freeze.task, which
applies the HMP2 TPG wide setting). Nothing of the frozen run is written. The paper's comparison B (common step) is unchanged
and reported separately.

REPLAY: the frozen inputs must reproduce the frozen arms within the frozen relative tolerance (1e-4) on the untrained
validation loss and on every validation point inside the archived range (a missing archived point inside that range is an
error). Points past the archived end have no frozen trajectory to compare with; the audit records from which step on. Before
any cell of a setting and task is trained, the replay credential of every repeat is checked: it must belong to the current
frozen run and code, to this setting, task and repeat, and must hold at least two archived points that agree.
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

COMPARISON = "B"
SETTINGS = (("MSK", "M2"), ("MSK", "TPG"), ("HMP2", "M2"), ("HMP2", "TPG"))
ARMS = {"P1f15": ("P1", "full"), "P1h15": ("P1", "matched"), "P1s15": ("P1", "single"),
        "P2p": ("P2", "past"), "P2f": ("P2", "full"), "P1f05": ("P1", "full"), "P1f50": ("P1", "full")}
RATE = {"P1f05": 0.05, "P1f50": 0.50}              # every other cell: the frozen 15% columns
GRID = ("P1f15", "P1h15", "P1s15", "P2p", "P2f")
MASK = ("P1f05", "P1f50")
REPLAYS = {"P1": "full", "P2": "past"}             # the frozen inputs
INDEX = {"P2": 0, "P1": 1}                         # arm index in the frozen B run
OUT_ROOT = Path("benchmarks/unified_abc_v1_p1ctx_own/runs")


def label(task, context):
    """The 15% cell of a task and context."""
    for arm in GRID:
        if ARMS[arm] == (task, context):
            return arm
    raise ValueError((task, context))


def columns(cols, width, rate, key):
    """Masked columns of one P1 example: the frozen 15% columns, or nested around them for another rate."""
    return np.asarray(cols) if rate == 0.15 else V.nested(np.asarray(cols), width, key)[rate]


def visits_for(task, context, n, target, cut):
    """Input visit indices of one example. P1 inputs contain the target (its masked cells are hidden by the frozen collate);
    P2 inputs never do."""
    if not 0 < cut < target < n:
        raise ValueError("A B example needs a cut before its target")
    if task == "P1":
        if context == "full":
            return tuple(range(n))
        if context == "single":
            return (target,)
        if context == "matched":
            return tuple(range(cut + 1)) + (target,)
    if task == "P2":
        if context == "past":
            return tuple(range(cut + 1))
        if context == "full":
            return tuple(v for v in range(n) if v != target)
    raise ValueError((task, context))


def example(enc, task, context, sid, visits, target, cols):
    if task == "P1":
        return C.module("tasks").p1_example(enc, sid, visits, target, np.asarray(cols), context == "single")
    if target in visits:
        raise ValueError("The target visit may not be an input")
    return enc[sid], {"pid": sid, "inp": np.array(visits), "query": np.array([target])}


def folder(out_root, name, model, arm, repeat):
    return Path(out_root) / "pretrain" / f"{name}_{model}_{COMPARISON}_{arm}_{repeat}"


def check_frozen(audit, space, repeat, model):
    K = C.module("core")
    want = {"comparison": COMPARISON, "model": model, "variant": "main", "repeat": repeat, "arms": ["P2", "P1"],
            "sampling_seed": K.SEEDS[repeat], "transform": space.digest()}
    bad = [k for k, v in want.items() if audit.get(k) != v]
    if bad or audit["status"] not in ("stopped", "budget-truncated"):
        raise ValueError(f"The frozen audit is foreign or not final: {bad or audit['status']}")


def archived(audit, task, step):
    """Archived validation loss of the frozen arm of `task` at one validation point (None if there is no such point)."""
    a = INDEX[task]
    row = [t for t in audit["trace"] if t[0] == step]
    return None if not row else row[0][1 + a] * audit["baseline_losses"][a]


class OwnRun:
    def __init__(self, cohort, space, enc, model, repeat, audit, arm, stop_at=None, check=True):
        K, tasks, PT, M, CO, P = R.modules()
        name = cohort.params.name
        if (name, model) not in SETTINGS or arm not in ARMS:
            raise ValueError(f"Unknown setting or cell {name} {model} {arm}")
        check_frozen(audit, space, repeat, model)
        task, context = ARMS[arm]
        self.name, self.model, self.arm_label, self.task, self.context, self.repeat = name, model, arm, task, context, repeat
        self.rate, self.n_features = RATE.get(arm, 0.15), space.width
        self.audit_in, self.enc, self.arm, self.p2 = audit, enc, INDEX[task], task == "P2"
        train, val = PT.people_for(cohort, "main")
        self.plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[repeat])
        if self.plan.S != audit["S"]:
            raise ValueError("The plan differs from the archive")
        if check:
            R.check_plan(self.plan, audit)
        panel = tasks.Panel(COMPARISON, cohort, enc, val)
        if K.digest(panel.audit) != audit["panel"]["sha256"]:
            raise ValueError("The validation panel differs from the archive")
        items = [example(enc, task, context, s, visits_for(task, context, len(enc[s].weeks), i, cut), i,
                         columns(cols, space.width, self.rate, [0, n]))
                 for n, (_, s, i, cut, cols) in enumerate(panel.audit)]
        new = list(panel.items)
        new[self.arm] = items
        self.panel = copy.copy(panel)
        self.panel.items = tuple(new)
        self.panel_inputs = K.digest([ex["inp"].tolist() for _, ex in items])
        self.panel_masks = None if self.p2 else K.digest([np.flatnonzero(ex["target_mask"].any(0)).tolist() for _, ex in items])
        self.seeds = M.pretrain_seeds(model, repeat)
        if self.seeds != audit["seeds"]:
            raise ValueError("The training seeds differ from the archive")
        self.width = CO.patch_width(cohort.params)
        self.net = M.make(model, space.width, self.seeds, self.width)
        self.net.pretext["p2"].load_state_dict(self.net.pretext["p1"].state_dict(), strict=True)
        self.initial = PT.state_digest(self.net.state_dict())
        if self.initial != audit["initial_sha256"][self.arm]:
            raise ValueError(f"The initial weights differ from the frozen {task} arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=PT.T.LR, weight_decay=PT.T.WD)
        self.full = self.plan.full[self.arm]
        self.replay = context == REPLAYS[task] and self.rate == 0.15
        self.base = PT.panel_loss(self.net, self.panel, self.arm, self.p2)
        if not np.isfinite(self.base) or self.base <= 0:
            raise FloatingPointError("Nonfinite or zero untrained validation loss")
        if self.replay and not np.isclose(self.base, audit["baseline_losses"][self.arm], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The replay does not reproduce the untrained validation loss")
        self.stop = C.module("stopping").PairedStop(self.plan.S, [self.base, self.base])
        self.stop.check_feasible()
        self.stop_at = None if stop_at is None else int(stop_at)
        self.step, self.cells, self.history, self.seen, self.best = 0, 0, [], set(), None
        self.stream, self.inputs, self.masks = K.digest([]), K.digest([]), K.digest([])
        self.compared, self.beyond = 0, None       # archived points compared; first point past the archived end

    @property
    def running(self):
        if self.stop_at is not None and self.step >= self.stop_at:
            return False
        return self.stop.status == "running"

    def batch(self, step):
        """(batch, frozen rows, input visits, masked columns) of one step."""
        tasks = C.module("tasks")
        rows = V.plan_rows(self.plan, step)
        visits = [visits_for(self.task, self.context, len(self.enc[s].weeks), j, cut) for _, s, j, cut, _ in rows]
        cols = [columns(c, self.n_features, self.rate, [1, self.repeat, step, pos]) for pos, (*_, c) in enumerate(rows)]
        batch = tasks.collate([example(self.enc, self.task, self.context, s, v, j, c)
                               for (_, s, j, _, _), v, c in zip(rows, visits, cols, strict=True)])
        return batch, rows, visits, cols

    def advance(self):
        """One update; True at a validation point."""
        K, _, PT, _, _, P = R.modules()
        self.step += 1
        batch, rows, visits, cols = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, self.p2, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.seen.update(k for k, *_ in rows)
        if len(self.seen) == self.full:
            self.stop.cover(0, self.step)
            self.stop.cover(1, self.step)
        self.stream = K.digest([self.stream, R.rows_audit(rows)])
        self.inputs = K.digest([self.inputs, [list(v) for v in visits]])
        if not self.p2:
            self.masks = K.digest([self.masks, [c.tolist() for c in cols]])
        if not self.stop.is_point(self.step):
            return False
        loss = PT.panel_loss(self.net, self.panel, self.arm, self.p2)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.step > self.audit_in["total_updates"]:
            if self.beyond is None:
                self.beyond = self.step
        elif self.replay:
            want = archived(self.audit_in, self.task, self.step)
            if want is None:
                raise ValueError(f"The archive lacks the validation point {self.step} inside its range")
            if not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The replay differs from the frozen {self.task} arm at step {self.step}")
            self.compared += 1
        _, new, _ = self.stop.feed(self.step, [loss, loss])
        if new:
            self.best = (self.step, self.net.encoder_state())
        return True

    def identity(self):
        return {"setting": [self.name, self.model], "arm": self.arm_label, "repeat": self.repeat, "stop_at": self.stop_at,
                "initial": self.initial, "S": self.plan.S, "full": self.full, "panel_inputs": self.panel_inputs,
                "rate": self.rate, "panel_masks": self.panel_masks,
                "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][self.arm]]}

    def state(self):
        return {"identity": self.identity(), "step": self.step, "cells": self.cells, "history": self.history,
                "seen": sorted(self.seen), "stop": self.stop.state(), "best": self.best, "stream": self.stream,
                "compared": self.compared, "beyond": self.beyond,
                "inputs": self.inputs, "masks": self.masks, "net": self.net.state_dict(), "opt": self.opt.state_dict(),
                "torch_rng": torch.get_rng_state()}

    def restore(self, s):
        if s["identity"] != self.identity():
            raise ValueError("The checkpoint belongs to another task")
        self.step, self.cells, self.history = s["step"], s["cells"], [list(x) for x in s["history"]]
        self.seen, self.best = set(s["seen"]), s["best"]
        self.compared, self.beyond = s["compared"], s["beyond"]
        self.stop = C.module("stopping").PairedStop.restore(copy.deepcopy(s["stop"]))
        self.stream, self.inputs, self.masks = s["stream"], s["inputs"], s["masks"]
        self.net.load_state_dict(s["net"], strict=True)
        self.opt.load_state_dict(s["opt"])
        torch.set_rng_state(s["torch_rng"])

    def result(self):
        """(best step, encoder state at the best step) of a finished run."""
        if self.running or self.best is None or self.stop.status not in ("stopped", "budget-truncated"):
            raise ValueError("The run has not stopped with an eligible best step")
        if self.best[0] != self.stop.best_step:
            raise ValueError("The kept encoder is not the one of the best step")
        return self.best

    def audit(self):
        PT, M = C.module("pretrain"), C.module("models")
        step, state = self.result()
        return {"cohort": self.name, "model": self.model, "comparison": COMPARISON, "arm": self.arm_label, "task": self.task,
                "context": self.context, "rate": self.rate, "repeat": self.repeat, "patch_width": self.width, "status": self.stop.status,
                "best_step": step, "best_normalised_loss": self.stop.best, "updates": self.step, "covered_at": self.stop.covered_at[0],
                "frozen_common_step": self.audit_in["common_step"], "frozen_total_updates": self.audit_in["total_updates"],
                "archived_points_compared": self.compared, "first_point_past_archive": self.beyond,
                "supervised_cells": self.cells, "supervision_sha256": self.stream, "input_sha256": self.inputs,
                "mask_sha256": None if self.p2 else self.masks, "panel_mask_sha256": self.panel_masks,
                "nest": None if self.rate == 0.15 else [V.SEED_NEST, V.KEYS[self.rate]],
                "panel_input_sha256": self.panel_inputs, "initial_sha256": self.initial, "baseline_loss": self.base,
                "trace": self.history, "transform": self.audit_in["transform"], "panel_sha256": self.audit_in["panel"]["sha256"],
                "encoder": [step, PT.state_digest(state)], "parameters": M.parameter_counts(self.net)}


def execute(make, dest, entry, max_seconds):
    """One process slice (frozen-style). Returns 0 finished, 75 continue in a new process, 76 failed once, 1 failed twice."""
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
                log.write(f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID', '-')} {os.getpid()} attempt {attempt} "
                          f"starts at step {run.step}\n")
            while run.running:
                if run.advance():
                    R.write_atomic(ck, run.state())
                    if run.running and time.perf_counter() - started > max_seconds:
                        return 75
        except FloatingPointError as e:
            P.write_json_atomic(dest / f"failure_{attempt + 1}.json", {"step": None if run is None else run.step, "reason": str(e),
                                                                       "host": socket.gethostname()})
            return 76 if attempt == 0 else 1
        step, state = run.result()
        R.write_atomic(dest / "encoder_own.pt", {"step": step, "state": state})
        P.write_json_atomic(dest / "audit.json", dict(run.audit(), entry=entry))
        return 0


def load_encoder(out_root, name, model, arm, repeat, space):
    PT = C.module("pretrain")
    dest = folder(out_root, name, model, arm, repeat)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_own.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or stored["step"] != audit["best_step"]:
        raise ValueError("The encoder differs from its audit")
    if audit["status"] not in ("stopped", "budget-truncated"):
        raise ValueError("The run did not stop")
    got = (audit["cohort"], audit["model"], audit["arm"], audit["repeat"], audit["transform"])
    if got != (name, model, arm, repeat, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ command line
def frozen_audit(root, name, model, repeat):
    return C.read(C.module("pretrain").folder_for(root, name, "main", model, COMPARISON, repeat) / "audit.json")


def inputs(root, name, model):
    """Cohort (wide where the frozen tasks are), transformation and encodings, exactly as the frozen formal tasks load them."""
    F = C.module("freeze")
    if (name, model) not in SETTINGS:
        raise ValueError("Unknown setting")
    cohort, space, _ = F.task(root, name, model, True)
    return cohort, space, F.encode_pool(cohort, space)


def entry_for(root, name, model, repeat):
    P = C.module("provenance")
    here = Path(__file__).resolve().parent
    mask = Path(R.__file__).resolve().parent
    code = {f"p1mask/{p.name}": P.sha(p) for p in sorted(mask.glob("*.py")) if not p.name.startswith("test_")}
    code.update({f"own/{p.name}": P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")})
    return {"frozen_audit": P.sha(C.module("pretrain").folder_for(root, name, "main", model, COMPARISON, repeat) / "audit.json"),
            "frozen_entry": C.module("freeze").formal_entry(root, name, model), "code": code, "environment": P.environment()}


def replay_path(out_root, name, model, task, repeat):
    return Path(out_root) / "replay" / f"{name}_{model}_{task}_{repeat}.json"


def check_credential(cred, name, model, task, repeat, frozen_sha, code, tolerance):
    """A replay credential must belong to this frozen run, this code, setting, task and repeat, and must hold at least two
    archived validation points of the frozen input that agree within the tolerance."""
    if (cred.get("setting"), cred.get("task"), cred.get("repeat")) != ([name, model], task, repeat):
        raise ValueError("The replay credential belongs to another setting, task or repeat")
    if cred["entry"]["frozen_audit"] != frozen_sha or cred["entry"]["code"] != code:
        raise ValueError("The replay credential belongs to another frozen run or code")
    first = label(task, REPLAYS[task])
    pts = cred[first]["points"]
    if cred[first]["compared"] != len(pts) or len(pts) < 2 or any(a is None for _, _, a in pts):
        raise ValueError("The replay credential lacks two archived points")
    if any(not np.isclose(v, a, rtol=tolerance, atol=0) for _, v, a in pts) or             not np.isclose(cred[first]["baseline"], cred[first]["archived_baseline"], rtol=tolerance, atol=0):
        raise ValueError("The replay credential does not agree with the archive")


def replay(root, out_root, name, model, task, repeat, points=2):
    """Acceptance: the frozen input reproduces the frozen arm through two validation points; timing of the other inputs."""
    P = C.module("provenance")
    cohort, space, enc = inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    stop = points * max(audit["S"], 64)
    out = {"setting": [name, model], "task": task, "repeat": repeat, "tolerance": P.TOLERANCE, "host": socket.gethostname(),
           "entry": entry_for(root, name, model, repeat)}
    cells = [label(task, REPLAYS[task])] + [a for a in GRID if ARMS[a][0] == task and ARMS[a][1] != REPLAYS[task]]
    for arm in cells:
        run = OwnRun(cohort, space, enc, model, repeat, audit, arm, stop_at=stop, check=arm == cells[0])
        began = time.perf_counter()
        while run.running:
            run.advance()
        out[arm] = {"baseline": run.base, "points": [[s, v, archived(audit, task, s)] for s, v in run.history],
                    "compared": run.compared, "seconds_per_update": (time.perf_counter() - began) / run.step, "cells": run.cells}
    out[cells[0]]["archived_baseline"] = audit["baseline_losses"][INDEX[task]]
    dest = replay_path(out_root, name, model, task, repeat)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, name, model, arm, repeat, max_hours):
    if (name, model) not in SETTINGS or arm not in ARMS:
        raise ValueError("Unknown setting or arm")
    if (folder(out_root, name, model, arm, repeat) / "audit.json").exists():
        print("finished earlier")
        return 0
    P, PT = C.module("provenance"), C.module("pretrain")
    code = entry_for(root, name, model, repeat)["code"]
    for r in range(3):
        path = replay_path(out_root, name, model, ARMS[arm][0], r)
        if not path.exists():
            raise ValueError("The replay of every repeat of this setting and task must pass first")
        frozen_sha = P.sha(PT.folder_for(root, name, "main", model, COMPARISON, r) / "audit.json")
        check_credential(C.read(path), name, model, ARMS[arm][0], r, frozen_sha, code, P.TOLERANCE)
    cohort, space, enc = inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    make = lambda: OwnRun(cohort, space, enc, model, repeat, audit, arm)  # noqa: E731
    return execute(make, folder(out_root, name, model, arm, repeat), entry_for(root, name, model, repeat), max_hours * 3600)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("replay", "pretrain"))
    ap.add_argument("--cohort", choices=("HMP2", "MSK"), required=True)
    ap.add_argument("--model", choices=("M2", "TPG"), required=True)
    ap.add_argument("--task", choices=("P1", "P2"))
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    print(socket.gethostname(), flush=True)
    if a.stage == "replay":
        if a.task is None:
            ap.error("--task is required")
        out = replay(C.ROOT, OUT_ROOT, a.cohort, a.model, a.task, a.repeat)
        print(json.dumps({k: v["points"] for k, v in out.items() if isinstance(v, dict) and "points" in v}))
        return 0
    if a.arm is None:
        ap.error("--arm is required")
    return pretrain(C.ROOT, OUT_ROOT, a.cohort, a.model, a.arm, a.repeat, a.max_hours)


if __name__ == "__main__":
    sys.exit(main())
