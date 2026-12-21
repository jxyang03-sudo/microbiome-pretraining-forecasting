"""History-only P1 on the target set of comparison A, with every cell at its own best step (all four settings).
POST HOC EXPLORATORY.

Targets as in the frozen comparison A: every visit of every segment with at least two visits, 15% of its features masked
(the frozen columns of the frozen plan). Three cells differ only in the input visits of an example:

  Af15   the whole segment (the frozen linked input of A)
  Ah15   the visits of the segment up to and including the target; later visits are never an input
  As15   the target visit alone at its own time (the frozen single input of A); it uses no other visit, so it is both the
         split cell with future and the split cell with history only

Each cell is trained alone and selects its own step with the frozen stopping rule applied to its own validation loss (the
frozen PairedStop fed the same normalised loss as both of its arms; eligible from the frozen minimum amount once every target
visit of the plan has been seen; patience, reset threshold and budget unchanged). The encoder at the best step is published.
Af15 and As15 are the frozen linked and single arms trained again under this rule; their trajectories are those of the frozen
arms (checked by the replay).

Everything else is taken from the frozen A run of the same setting and repeat: training people, plan (people, target visits
and order of every step, also past the archived end), the frozen mask columns, initial weights, training seeds and validation
panel rows (the panel input follows the cell's context). Cohort, transformation and encodings come from the frozen task loader
(freeze.task). Nothing of the frozen run is written. The paper's comparison A is unchanged and reported separately.

REPLAY: Af15 and As15 must reproduce the frozen linked and single arms within the frozen relative tolerance (1e-4) on the untrained validation loss
and on every validation point inside the archived range. Before a cell of a setting is trained, the replay credential of every
repeat is checked as in the B grid (own.py).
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
from submission.unified_abc_v1_p1mask import pretrain_rate as R
from submission.unified_abc_v1_p1ctx_own import own as O

COMPARISON = "A"
SETTINGS = O.SETTINGS
CELLS = {"Af15": "full", "Ah15": "history", "As15": "single"}
REPLAYS = ("Af15", "As15")                         # the frozen inputs
ARM = {"full": 0, "history": 0, "single": 1}       # arm of the frozen A run (linked, single) a context is paired with
OUT_ROOT = Path("benchmarks/unified_abc_v1_p1ctx_a/runs")


def visits_for(context, n, target):
    """Input visit indices of one example; the target is an input (its masked cells are hidden by the frozen collate)."""
    if not 0 <= target < n:
        raise ValueError("The target is not a visit of the segment")
    if context == "full":
        return tuple(range(n))
    if context == "history":
        return tuple(range(target + 1))
    if context == "single":
        return (target,)
    raise ValueError(context)


def plan_rows(plan, step):
    """Rows (person, segment, target, columns) of one A step: the random draws of the frozen Plan.step, without batches."""
    K = C.module("core")
    if plan.comparison != COMPARISON:
        raise ValueError("Not an A plan")
    number, b = divmod(step - 1, plan.S)
    first = plan._pass(number)[0][b]
    rng = np.random.default_rng([plan.seed, plan.index, 1000003, step])
    cols = [K.mask_columns(plan.width, rng) for _ in first]
    return [(k, s, i, c) for (k, (s, i)), c in zip(first, cols, strict=True)]


def rows_audit(rows):
    return [[k, s, int(i), c.tolist()] for k, s, i, c in rows]


def check_plan(plan, audit):
    """The plan, replayed over the whole archived run, must give the archived supervision digest of both frozen arms."""
    K = C.module("core")
    stream = K.digest([])
    for step in range(1, audit["total_updates"] + 1):
        stream = K.digest([stream, rows_audit(plan_rows(plan, step))])
    if audit["supervision_sha256"] != [stream, stream]:
        raise ValueError("The replayed plan differs from the archived supervision")


def folder(out_root, name, model, arm, repeat):
    return Path(out_root) / "pretrain" / f"{name}_{model}_{COMPARISON}_{arm}_{repeat}"


def check_frozen(audit, space, repeat, model):
    K = C.module("core")
    want = {"comparison": COMPARISON, "model": model, "variant": "main", "repeat": repeat, "arms": ["linked", "single"],
            "sampling_seed": K.SEEDS[repeat], "transform": space.digest()}
    bad = [k for k, v in want.items() if audit.get(k) != v]
    if bad or audit["status"] not in ("stopped", "budget-truncated"):
        raise ValueError(f"The frozen audit is foreign or not final: {bad or audit['status']}")


def archived(audit, step, arm):
    """Archived validation loss of one frozen arm at one validation point (None if there is no such point)."""
    row = [t for t in audit["trace"] if t[0] == step]
    return None if not row else row[0][1 + arm] * audit["baseline_losses"][arm]


def example(enc, context, s, n, target, cols):
    tasks = C.module("tasks")
    if context == "single":
        return tasks.p1_example(enc, s, None, target, np.asarray(cols), True)
    return tasks.p1_example(enc, s, visits_for(context, n, target), target, np.asarray(cols), False)


class ARun:
    def __init__(self, cohort, space, enc, model, repeat, audit, arm, stop_at=None, check=True):
        K, tasks, PT, M, CO, P = R.modules()
        name = cohort.params.name
        if (name, model) not in SETTINGS or arm not in CELLS:
            raise ValueError(f"Unknown setting or cell {name} {model} {arm}")
        check_frozen(audit, space, repeat, model)
        self.name, self.model, self.arm_label, self.context, self.repeat = name, model, arm, CELLS[arm], repeat
        self.arm = ARM[self.context]
        self.audit_in, self.enc = audit, enc
        train, val = PT.people_for(cohort, "main")
        self.plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[repeat])
        if self.plan.S != audit["S"]:
            raise ValueError("The plan differs from the archive")
        if check:
            check_plan(self.plan, audit)
        panel = tasks.Panel(COMPARISON, cohort, enc, val)
        if K.digest(panel.audit) != audit["panel"]["sha256"]:
            raise ValueError("The validation panel differs from the archive")
        items = [example(enc, self.context, s, len(enc[s].weeks), i, cols) for _, s, i, _, cols in panel.audit]
        new = list(panel.items)
        new[self.arm] = items
        self.panel = copy.copy(panel)
        self.panel.items = tuple(new)
        self.panel_inputs = K.digest([ex["inp"].tolist() for _, ex in items])
        self.seeds = M.pretrain_seeds(model, repeat)
        if self.seeds != audit["seeds"]:
            raise ValueError("The training seeds differ from the archive")
        self.width = CO.patch_width(cohort.params)
        self.net = M.make(model, space.width, self.seeds, self.width)
        self.net.pretext["p2"].load_state_dict(self.net.pretext["p1"].state_dict(), strict=True)
        self.initial = PT.state_digest(self.net.state_dict())
        if self.initial != audit["initial_sha256"][self.arm]:
            raise ValueError("The initial weights differ from the frozen arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=PT.T.LR, weight_decay=PT.T.WD)
        self.full = self.plan.full[self.arm]
        self.replay = arm in REPLAYS
        self.base = PT.panel_loss(self.net, self.panel, self.arm, False)
        if not np.isfinite(self.base) or self.base <= 0:
            raise FloatingPointError("Nonfinite or zero untrained validation loss")
        if self.replay and not np.isclose(self.base, audit["baseline_losses"][self.arm], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The replay does not reproduce the untrained validation loss")
        self.stop = C.module("stopping").PairedStop(self.plan.S, [self.base, self.base])
        self.stop.check_feasible()
        self.stop_at = None if stop_at is None else int(stop_at)
        self.step, self.cells, self.history, self.seen, self.best = 0, 0, [], set(), None
        self.stream, self.inputs = K.digest([]), K.digest([])
        self.compared, self.beyond = 0, None

    @property
    def running(self):
        if self.stop_at is not None and self.step >= self.stop_at:
            return False
        return self.stop.status == "running"

    def batch(self, step):
        """(batch, frozen rows, input visits) of one step."""
        tasks = C.module("tasks")
        rows = plan_rows(self.plan, step)
        visits = [visits_for(self.context, len(self.enc[s].weeks), i) for _, s, i, _ in rows]
        if self.context == "full" and any(v != self.plan.context[s] for (_, s, _, _), v in zip(rows, visits, strict=True)):
            raise ValueError("The whole segment differs from the frozen linked context")
        batch = tasks.collate([example(self.enc, self.context, s, len(self.enc[s].weeks), i, c) for _, s, i, c in rows])
        return batch, rows, visits

    def advance(self):
        """One update; True at a validation point."""
        K, _, PT, _, _, P = R.modules()
        self.step += 1
        batch, rows, visits = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, False, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.seen.update((s, i) for _, s, i, _ in rows)
        if len(self.seen) == self.full:
            self.stop.cover(0, self.step)
            self.stop.cover(1, self.step)
        self.stream = K.digest([self.stream, rows_audit(rows)])
        self.inputs = K.digest([self.inputs, [list(v) for v in visits]])
        if not self.stop.is_point(self.step):
            return False
        loss = PT.panel_loss(self.net, self.panel, self.arm, False)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.step > self.audit_in["total_updates"]:
            if self.beyond is None:
                self.beyond = self.step
        elif self.replay:
            want = archived(self.audit_in, self.step, self.arm)
            if want is None:
                raise ValueError(f"The archive lacks the validation point {self.step} inside its range")
            if not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The replay differs from the frozen {self.context} arm at step {self.step}")
            self.compared += 1
        _, new, _ = self.stop.feed(self.step, [loss, loss])
        if new:
            self.best = (self.step, self.net.encoder_state())
        return True

    def identity(self):
        return {"setting": [self.name, self.model], "arm": self.arm_label, "repeat": self.repeat, "stop_at": self.stop_at,
                "initial": self.initial, "S": self.plan.S, "full": self.full, "panel_inputs": self.panel_inputs,
                "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][self.arm]]}

    def state(self):
        return {"identity": self.identity(), "step": self.step, "cells": self.cells, "history": self.history,
                "seen": sorted(self.seen), "stop": self.stop.state(), "best": self.best, "stream": self.stream,
                "compared": self.compared, "beyond": self.beyond, "inputs": self.inputs,
                "net": self.net.state_dict(), "opt": self.opt.state_dict(), "torch_rng": torch.get_rng_state()}

    def restore(self, s):
        if s["identity"] != self.identity():
            raise ValueError("The checkpoint belongs to another task")
        self.step, self.cells, self.history = s["step"], s["cells"], [list(x) for x in s["history"]]
        self.seen, self.best = {tuple(x) for x in s["seen"]}, s["best"]
        self.compared, self.beyond = s["compared"], s["beyond"]
        self.stop = C.module("stopping").PairedStop.restore(copy.deepcopy(s["stop"]))
        self.stream, self.inputs = s["stream"], s["inputs"]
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
        return {"cohort": self.name, "model": self.model, "comparison": COMPARISON, "arm": self.arm_label, "task": "P1",
                "context": self.context, "rate": 0.15, "repeat": self.repeat, "patch_width": self.width,
                "status": self.stop.status, "best_step": step, "best_normalised_loss": self.stop.best, "updates": self.step,
                "covered_at": self.stop.covered_at[0], "frozen_common_step": self.audit_in["common_step"],
                "frozen_total_updates": self.audit_in["total_updates"], "archived_points_compared": self.compared,
                "first_point_past_archive": self.beyond, "supervised_cells": self.cells, "supervision_sha256": self.stream,
                "input_sha256": self.inputs, "panel_input_sha256": self.panel_inputs, "initial_sha256": self.initial,
                "baseline_loss": self.base, "trace": self.history, "transform": self.audit_in["transform"],
                "panel_sha256": self.audit_in["panel"]["sha256"], "encoder": [step, PT.state_digest(state)],
                "parameters": M.parameter_counts(self.net)}


execute = O.execute


def load_encoder(out_root, name, model, arm, repeat, space):
    PT = C.module("pretrain")
    dest = folder(out_root, name, model, arm, repeat)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_own.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or stored["step"] != audit["best_step"]:
        raise ValueError("The encoder differs from its audit")
    if audit["status"] not in ("stopped", "budget-truncated"):
        raise ValueError("The run did not stop")
    got = (audit["cohort"], audit["model"], audit["comparison"], audit["arm"], audit["repeat"], audit["transform"])
    if got != (name, model, COMPARISON, arm, repeat, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ command line
def frozen_audit(root, name, model, repeat):
    return C.read(C.module("pretrain").folder_for(root, name, "main", model, COMPARISON, repeat) / "audit.json")


def entry_for(root, name, model, repeat):
    P = C.module("provenance")
    here = Path(__file__).resolve().parent
    code = O.entry_for(root, name, model, repeat)["code"]
    code.update({f"ahist/{p.name}": P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")})
    return {"frozen_audit": P.sha(C.module("pretrain").folder_for(root, name, "main", model, COMPARISON, repeat) / "audit.json"),
            "frozen_entry": C.module("freeze").formal_entry(root, name, model), "code": code, "environment": P.environment()}


def replay_path(out_root, name, model, repeat):
    return Path(out_root) / "replay" / f"{name}_{model}_{repeat}.json"


def check_credential(cred, name, model, repeat, frozen_sha, code, tolerance):
    """A replay credential must belong to this frozen run, this code, setting and repeat, and must hold at least two archived
    validation points of the frozen input that agree within the tolerance."""
    if (cred.get("setting"), cred.get("comparison"), cred.get("repeat")) != ([name, model], COMPARISON, repeat):
        raise ValueError("The replay credential belongs to another setting or repeat")
    if cred["entry"]["frozen_audit"] != frozen_sha or cred["entry"]["code"] != code:
        raise ValueError("The replay credential belongs to another frozen run or code")
    for cell in REPLAYS:
        pts = cred[cell]["points"]
        if cred[cell]["compared"] != len(pts) or len(pts) < 2 or any(a is None for _, _, a in pts):
            raise ValueError("The replay credential lacks two archived points")
        if any(not np.isclose(v, a, rtol=tolerance, atol=0) for _, v, a in pts) or \
                not np.isclose(cred[cell]["baseline"], cred[cell]["archived_baseline"], rtol=tolerance, atol=0):
            raise ValueError("The replay credential does not agree with the archive")


def replay(root, out_root, name, model, repeat, points=2):
    """Acceptance: Af15 and As15 reproduce the frozen linked and single arms through two validation points; timing of Ah15."""
    P = C.module("provenance")
    cohort, space, enc = O.inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    stop = points * max(audit["S"], 64)
    out = {"setting": [name, model], "comparison": COMPARISON, "repeat": repeat, "tolerance": P.TOLERANCE,
           "host": socket.gethostname(), "entry": entry_for(root, name, model, repeat)}
    for arm in (*REPLAYS, *[a for a in CELLS if a not in REPLAYS]):
        run = ARun(cohort, space, enc, model, repeat, audit, arm, stop_at=stop, check=arm == REPLAYS[0])
        began = time.perf_counter()
        while run.running:
            run.advance()
        out[arm] = {"baseline": run.base, "points": [[s, v, archived(audit, s, run.arm)] for s, v in run.history],
                    "compared": run.compared, "seconds_per_update": (time.perf_counter() - began) / run.step, "cells": run.cells}
        if arm in REPLAYS:
            out[arm]["archived_baseline"] = audit["baseline_losses"][run.arm]
    dest = replay_path(out_root, name, model, repeat)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, name, model, arm, repeat, max_hours):
    if (name, model) not in SETTINGS or arm not in CELLS:
        raise ValueError("Unknown setting or arm")
    if (folder(out_root, name, model, arm, repeat) / "audit.json").exists():
        print("finished earlier")
        return 0
    P, PT = C.module("provenance"), C.module("pretrain")
    code = entry_for(root, name, model, repeat)["code"]
    for r in range(3):
        path = replay_path(out_root, name, model, r)
        if not path.exists():
            raise ValueError("The replay of every repeat of this setting must pass first")
        frozen_sha = P.sha(PT.folder_for(root, name, "main", model, COMPARISON, r) / "audit.json")
        check_credential(C.read(path), name, model, r, frozen_sha, code, P.TOLERANCE)
    cohort, space, enc = O.inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    make = lambda: ARun(cohort, space, enc, model, repeat, audit, arm)  # noqa: E731
    return execute(make, folder(out_root, name, model, arm, repeat), entry_for(root, name, model, repeat), max_hours * 3600)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("replay", "pretrain"))
    ap.add_argument("--cohort", choices=("HMP2", "MSK"), required=True)
    ap.add_argument("--model", choices=("M2", "TPG"), required=True)
    ap.add_argument("--arm", choices=tuple(CELLS))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2), required=True)
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    print(socket.gethostname(), flush=True)
    if a.stage == "replay":
        out = replay(C.ROOT, OUT_ROOT, a.cohort, a.model, a.repeat)
        print(json.dumps({k: v["points"] for k, v in out.items() if isinstance(v, dict) and "points" in v}))
        return 0
    if a.arm is None:
        ap.error("--arm is required")
    return pretrain(C.ROOT, OUT_ROOT, a.cohort, a.model, a.arm, a.repeat, a.max_hours)


if __name__ == "__main__":
    sys.exit(main())
