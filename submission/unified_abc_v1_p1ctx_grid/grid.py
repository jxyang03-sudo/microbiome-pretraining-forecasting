"""Task x context cells of comparison B in the other three settings (HMP2 M2, HMP2 TPG, MSK TPG). POST HOC EXPLORATORY.

Same design as submission/unified_abc_v1_p1ctx (MSK M2), with the cohort and the model as parameters:

            context: target visit only   up to the cut (+ target)   whole segment
  P1 15%    P1s15                        P1h15                      frozen P1
  P2        -                            frozen P2                  P2f (every visit except the target)

Every pretraining example reuses the frozen B row of the same setting and repeat: person, segment, target visit, cut, target
time and the frozen 15% mask columns. Initial weights of the arm, training seeds, plan, validation panel rows and the number
of updates (the frozen common step) are those of the frozen B run. Cohort, transformation and encodings come from the frozen
task loader (freeze.task, which also applies the HMP2 TPG wide setting); nothing of the frozen run is written.

REPLAY: the frozen contexts (P1 whole segment, P2 up to the cut) must reproduce the frozen arms (untrained validation loss and
every archived validation point reached, within the frozen tolerance) before any new cell of that setting is trained.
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

COMPARISON = "B"
SETTINGS = (("HMP2", "M2"), ("HMP2", "TPG"), ("MSK", "TPG"))
KNOWN = SETTINGS + (("MSK", "M2"),)               # MSK M2 runs in unified_abc_v1_p1ctx; here only for equivalence tests
ARMS = {"P1h15": ("P1", "matched"), "P1s15": ("P1", "single"), "P2f": ("P2", "full")}
REPLAYS = {"P1": "full", "P2": "past"}             # the frozen contexts
CONTEXTS = {"P1": ("matched", "single", "full"), "P2": ("past", "full")}
INDEX = {"P2": 0, "P1": 1}                         # arm index in the frozen B run
OUT_ROOT = Path("benchmarks/unified_abc_v1_p1ctx_grid/runs")
COUNTS = Path("benchmarks/unified_abc_v1_p1ctx_grid/counts")


def label(task, context):
    for arm, tc in ARMS.items():
        if tc == (task, context):
            return arm
    if (task, context) == ("P1", "full"):
        return "P1f15"
    if (task, context) == ("P2", "past"):
        return "P2p"
    raise ValueError((task, context))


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


class CtxRun:
    def __init__(self, cohort, space, enc, model, repeat, audit, task, context, stop_at=None, check=True):
        K, tasks, PT, M, CO, P = R.modules()
        name = cohort.params.name
        if (name, model) not in KNOWN or task not in CONTEXTS or context not in CONTEXTS[task]:
            raise ValueError(f"Unknown setting or cell {name} {model} {task} {context}")
        check_frozen(audit, space, repeat, model)
        self.name, self.model, self.task, self.context, self.repeat = name, model, task, context, repeat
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
        items = [example(enc, task, context, s, visits_for(task, context, len(enc[s].weeks), i, cut), i, cols)
                 for _, s, i, cut, cols in panel.audit]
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
            raise ValueError(f"The initial weights differ from the frozen {task} arm")
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=PT.T.LR, weight_decay=PT.T.WD)
        self.target = audit["common_step"] if stop_at is None else int(stop_at)
        if not 0 < self.target <= audit["common_step"]:
            raise ValueError("The run must stop at or before the frozen common step")
        self.interval = max(self.plan.S, 64)
        self.replay = context == REPLAYS[task]
        self.base = PT.panel_loss(self.net, self.panel, self.arm, self.p2)
        if not np.isfinite(self.base):
            raise FloatingPointError("Nonfinite untrained validation loss")
        if self.replay and not np.isclose(self.base, audit["baseline_losses"][self.arm], rtol=P.TOLERANCE, atol=0):
            raise ValueError("The replay does not reproduce the untrained validation loss")
        self.step, self.cells, self.history, self.encoder = 0, 0, [], None
        self.stream, self.inputs = K.digest([]), K.digest([])

    @property
    def running(self):
        return self.step < self.target

    def batch(self, step):
        tasks = C.module("tasks")
        rows = V.plan_rows(self.plan, step)
        visits = [visits_for(self.task, self.context, len(self.enc[s].weeks), j, cut) for _, s, j, cut, _ in rows]
        batch = tasks.collate([example(self.enc, self.task, self.context, s, v, j, cols)
                               for (_, s, j, _, cols), v in zip(rows, visits, strict=True)])
        return batch, rows, visits

    def advance(self):
        K, _, PT, _, _, P = R.modules()
        self.step += 1
        batch, rows, visits = self.batch(self.step)
        self.cells += PT.train_step(self.net, self.opt, batch, self.p2, self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
        self.stream = K.digest([self.stream, R.rows_audit(rows)])
        self.inputs = K.digest([self.inputs, [list(v) for v in visits]])
        if self.step % self.interval and self.step != self.target:
            return False
        loss = PT.panel_loss(self.net, self.panel, self.arm, self.p2)
        if not np.isfinite(loss):
            raise FloatingPointError("Nonfinite validation loss")
        self.history.append([self.step, loss])
        if self.replay:
            want = archived(self.audit_in, self.task, self.step)
            if want is not None and not np.isclose(loss, want, rtol=P.TOLERANCE, atol=0):
                raise ValueError(f"The replay differs from the frozen {self.task} arm at step {self.step}")
        if self.step == self.target:
            self.encoder = self.net.encoder_state()
        return True

    def identity(self):
        return {"setting": [self.name, self.model], "task": self.task, "context": self.context, "repeat": self.repeat,
                "target": self.target, "initial": self.initial, "S": self.plan.S, "panel_inputs": self.panel_inputs,
                "frozen": [self.audit_in["common_step"], self.audit_in["supervision_sha256"][self.arm]]}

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
        return {"cohort": self.name, "model": self.model, "comparison": COMPARISON, "arm": self.task, "context": self.context,
                "label": label(self.task, self.context), "repeat": self.repeat, "patch_width": self.width,
                "updates": self.step, "frozen_common_step": self.audit_in["common_step"], "supervised_cells": self.cells,
                "supervision_sha256": self.stream, "input_sha256": self.inputs, "panel_input_sha256": self.panel_inputs,
                "initial_sha256": self.initial, "baseline_loss": self.base, "trace": self.history,
                "transform": self.audit_in["transform"], "panel_sha256": self.audit_in["panel"]["sha256"],
                "encoder": [self.step, PT.state_digest(self.encoder)], "parameters": M.parameter_counts(self.net)}


def load_encoder(out_root, name, model, arm, repeat, space):
    PT = C.module("pretrain")
    dest = folder(out_root, name, model, arm, repeat)
    audit = json.loads((dest / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(dest / "encoder_common.pt", weights_only=True)
    if [stored["step"], PT.state_digest(stored["state"])] != audit["encoder"] or audit["updates"] != audit["frozen_common_step"]:
        raise ValueError("The encoder differs from its audit")
    task, context = ARMS[arm]
    got = (audit["cohort"], audit["model"], audit["arm"], audit["context"], audit["repeat"], audit["transform"])
    if got != (name, model, task, context, repeat, space.digest()):
        raise ValueError("The encoder belongs to another task")
    return stored["state"], audit


# ------------------------------------------------------------------ read-only counts
def removed(n, target, cut):
    """(visits between cut and target, visits after target, whole segment, history + target)."""
    return target - cut - 1, n - target - 1, n, cut + 2


def count_summary(rows, weights=None):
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


def counts(cohort, space, enc, model, audits):
    """Training targets of each repeat up to its common step (plan checked against the archive) and the validation panel."""
    K, tasks, PT = (C.module(x) for x in ("core", "tasks", "pretrain"))
    train, val = PT.people_for(cohort, "main")
    panel = tasks.Panel(COMPARISON, cohort, enc, val)
    out = {"note": "POST HOC EXPLORATORY, INTERNAL. Read-only counts of the B rows by time context.",
           "cohort": cohort.params.name, "model": model, "panel": None, "training": {}}
    for r, a in sorted(audits.items()):
        check_frozen(a, space, r, model)
        if K.digest(panel.audit) != a["panel"]["sha256"]:
            raise ValueError("The rebuilt validation panel differs from the archive")
        plan = tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[r])
        R.check_plan(plan, a)
        rows = [removed(len(enc[s].weeks), j, c) for step in range(1, a["common_step"] + 1)
                for _, s, j, c, _ in V.plan_rows(plan, step)]
        out["training"][str(r)] = dict(count_summary(rows), common_step=a["common_step"])
    out["panel"] = count_summary([removed(len(enc[s].weeks), i, c) for _, s, i, c, _ in panel.audit], panel.weights)
    return json.loads(json.dumps(out, allow_nan=False))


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
    code.update({f"grid/{p.name}": P.sha(p) for p in sorted(here.glob("*.py")) if not p.name.startswith("test_")})
    return {"frozen_audit": P.sha(C.module("pretrain").folder_for(root, name, "main", model, COMPARISON, repeat) / "audit.json"),
            "frozen_entry": C.module("freeze").formal_entry(root, name, model), "code": code, "environment": P.environment()}


def replay_path(out_root, name, model, task, repeat):
    return Path(out_root) / "replay" / f"{name}_{model}_{task}_{repeat}.json"


def replay(root, out_root, name, model, task, repeat, points=2):
    """Acceptance: the frozen context reproduces the frozen arm through two validation points; timing of the new contexts."""
    P = C.module("provenance")
    cohort, space, enc = inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    stop = points * max(audit["S"], 64)
    out = {"setting": [name, model], "task": task, "repeat": repeat, "tolerance": P.TOLERANCE, "host": socket.gethostname(),
           "entry": entry_for(root, name, model, repeat)}
    for context in (REPLAYS[task],) + tuple(c for c in CONTEXTS[task] if c != REPLAYS[task]):
        run = CtxRun(cohort, space, enc, model, repeat, audit, task, context, stop_at=stop, check=context == REPLAYS[task])
        began = time.perf_counter()
        while run.running:
            run.advance()
        out[context] = {"baseline": run.base, "points": [[s, v, archived(audit, task, s)] for s, v in run.history],
                        "seconds_per_update": (time.perf_counter() - began) / run.step, "cells": run.cells}
    out[REPLAYS[task]]["archived_baseline"] = audit["baseline_losses"][INDEX[task]]
    dest = replay_path(out_root, name, model, task, repeat)
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    P.write_json_atomic(dest, out)
    return out


def pretrain(root, out_root, name, model, arm, repeat, max_hours):
    if (name, model) not in SETTINGS or arm not in ARMS:
        raise ValueError("Unknown setting or arm")
    task, context = ARMS[arm]
    if (folder(out_root, name, model, arm, repeat) / "audit.json").exists():
        print("finished earlier")
        return 0
    for r in range(3):
        if not replay_path(out_root, name, model, task, r).exists():
            raise ValueError("The replay of every repeat of this setting and task must pass first")
    cohort, space, enc = inputs(root, name, model)
    audit = frozen_audit(root, name, model, repeat)
    make = lambda: CtxRun(cohort, space, enc, model, repeat, audit, task, context)  # noqa: E731
    return R.execute(make, folder(out_root, name, model, arm, repeat), entry_for(root, name, model, repeat), max_hours * 3600)


def run_counts(root, name, model):
    D = __import__("submission.unified_abc_v1_detection.decompose", fromlist=["publish"])
    out = COUNTS / f"{name}_{model}.json"
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    cohort, space, enc = inputs(root, name, model)
    audits = {r: frozen_audit(root, name, model, r) for r in range(3)}
    data = json.dumps(counts(cohort, space, enc, model, audits), indent=1).encode("utf-8")
    D.publish(out, data)
    print(out, D.sha(data))


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("counts", "replay", "pretrain"))
    ap.add_argument("--cohort", choices=("HMP2", "MSK"), required=True)
    ap.add_argument("--model", choices=("M2", "TPG"), required=True)
    ap.add_argument("--task", choices=("P1", "P2"))
    ap.add_argument("--arm", choices=tuple(ARMS))
    ap.add_argument("--repeat", type=int, choices=(0, 1, 2))
    ap.add_argument("--max-hours", type=float, default=100.0)
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if (a.cohort, a.model) not in SETTINGS:
        ap.error("Unknown setting")
    if a.stage == "counts":
        run_counts(C.ROOT, a.cohort, a.model)
        return 0
    if not a.authorized or a.repeat is None:
        ap.error("Stages that update weights need --authorized and --repeat")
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
