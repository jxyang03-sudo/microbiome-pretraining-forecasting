"""Paired pretraining of one (cohort, model, comparison, repeat) with exact resume from disk."""
import json
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch

from benchmarks.hmp2_pretrain_v1 import training as T
from . import cohorts as C, core as K, models as M, provenance as P, tasks
from .stopping import PairedStop

MICRO, VAL_MICRO = 4, 8
VARIANTS = ("main", "nonewborn")


def people_for(cohort, variant):
    if variant not in VARIANTS:
        raise ValueError(variant)
    keep = {k for k, p in cohort.pool.items() if variant == "main" or not p.newborn}
    return cohort.train & keep, cohort.val & keep


def state_digest(state):
    from benchmarks.hmp2_extpretrain_v2.run_v2 import digest
    return digest(state)


def train_step(net, opt, batch, p2, seed, micro=MICRO):
    torch.manual_seed(int(seed))
    net.train()
    opt.zero_grad(set_to_none=True)
    n = len(batch["pids"])
    for part, _ in tasks.uniform_parts(batch, micro):
        loss = tasks.objective(net, part, p2).sum() / n
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite pretraining loss")
        loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), T.CLIP)
    if not torch.isfinite(norm):
        raise FloatingPointError("Nonfinite pretraining gradient")
    opt.step()
    return int(batch["q_mask"].sum()) * batch["targets"].shape[-1] if p2 else int(batch["target_mask"].sum())


@torch.no_grad()
def panel_loss(net, panel, arm, p2):
    net.eval()
    return panel.loss(lambda b: tasks.objective(net, b, p2).numpy(), arm, VAL_MICRO)


def write_atomic(path, payload):
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class Run:
    def __init__(self, cohort, space, enc, comparison, model, repeat, variant="main", c_total=K.BLOCKS):
        self.comparison, self.model, self.repeat, self.variant = comparison, model, repeat, variant
        seed = K.SEEDS[repeat]
        train, val = people_for(cohort, variant)
        if train & val or (train | val) & set(cohort.down):
            raise ValueError("Identity isolation failure")
        c = None
        if comparison == "C":
            if variant != "main":
                raise ValueError("C has no sensitivity variant")
            lists, self.c_quota = tasks.c_lists(cohort, train, total=c_total)
            c = lists[seed]
        self.plan = tasks.Plan(comparison, cohort, enc, train, seed, c)
        self.panel = tasks.Panel(comparison, cohort, enc, val)
        self.space, self.width = space, C.patch_width(cohort.params)
        self.seeds = M.pretrain_seeds(model, repeat)
        self.nets = [M.make(model, space.width, self.seeds, self.width) for _ in range(2)]
        for net in self.nets:
            net.pretext["p2"].load_state_dict(net.pretext["p1"].state_dict(), strict=True)
        self.initial = [state_digest(net.state_dict()) for net in self.nets]
        if self.initial[0] != self.initial[1]:
            raise ValueError("The two arms start from different weights")
        self.opts = [torch.optim.AdamW(n.parameters(), lr=T.LR, weight_decay=T.WD) for n in self.nets]
        self.p2 = [tasks.is_p2(comparison, a) for a in (0, 1)]
        self.step, self.seen, self.cells = 0, [set(), set()], [0, 0]
        self.keep = {}                      # common best, arm bests and 10 S encoders with their steps
        self.stream = [K.digest([]), K.digest([])]
        self.target_visits = set()
        base = [panel_loss(n, self.panel, a, self.p2[a]) for a, n in enumerate(self.nets)]
        if not np.all(np.isfinite(base)):
            raise FloatingPointError("Nonfinite untrained validation loss")
        self.stop = PairedStop(self.plan.S, base)
        self.stop.check_feasible()

    # ---- one update
    def advance(self):
        self.step += 1
        batches, ids, audits = self.plan.step(self.step)
        for a, (net, opt, batch) in enumerate(zip(self.nets, self.opts, batches, strict=True)):
            self.cells[a] += train_step(net, opt, batch, self.p2[a], self.seeds["train"] * 1000003 % (2 ** 31) + self.step)
            self.seen[a].update(ids[a])
            self.stream[a] = K.digest([self.stream[a], audits[a]])
            if len(self.seen[a]) == self.plan.full[a]:
                self.stop.cover(a, self.step)
        if self.comparison == "B":
            self.target_visits.update((row[1], row[2]) for row in audits[0])
        if self.step == 10 * self.plan.S:
            self.keep["short"] = (self.step, [n.encoder_state() for n in self.nets])
        if not self.stop.is_point(self.step):
            return False
        losses = [panel_loss(n, self.panel, a, self.p2[a]) for a, n in enumerate(self.nets)]
        if not np.all(np.isfinite(losses)):
            raise FloatingPointError("Nonfinite validation loss")
        _, best, arms = self.stop.feed(self.step, losses)
        if best:
            self.keep["common"] = (self.step, [n.encoder_state() for n in self.nets])
        for a, new in enumerate(arms):
            if new:
                self.keep[f"own{a}"] = (self.step, self.nets[a].encoder_state())
        return True

    @property
    def running(self):
        return self.stop.status == "running"

    # ---- state
    def identity(self):
        """What a checkpoint must agree on before it may be continued."""
        return {"comparison": self.comparison, "model": self.model, "repeat": self.repeat, "variant": self.variant,
                "sampling_seed": K.SEEDS[self.repeat], "seeds": self.seeds, "width": self.width, "S": self.plan.S,
                "targets": self.plan.full, "panel": K.digest(self.panel.audit), "space": self.space.digest(), "initial": self.initial,
                "first_pass": K.digest([self.plan.step(s)[2] for s in (1, self.plan.S)])}

    def state(self):
        return {"identity": self.identity(), "step": self.step, "nets": [n.state_dict() for n in self.nets], "opts": [o.state_dict() for o in self.opts],
                "stop": self.stop.state(), "seen": [sorted(s) for s in self.seen], "cells": self.cells, "keep": self.keep,
                "stream": self.stream, "target_visits": sorted(self.target_visits), "torch_rng": torch.get_rng_state()}

    def restore(self, s):
        if s["identity"] != self.identity():
            raise ValueError("The checkpoint belongs to another task")
        # A resume may land on another node: the archived baselines stay in force, rounding differences are tolerated.
        if not np.allclose(s["stop"]["base"], self.stop.base, rtol=P.TOLERANCE, atol=0):
            raise ValueError("The untrained validation losses differ from the checkpoint")
        self.step, self.cells, self.keep, self.stream = s["step"], list(s["cells"]), dict(s["keep"]), list(s["stream"])
        for n, v in zip(self.nets, s["nets"], strict=True):
            n.load_state_dict(v, strict=True)
        for o, v in zip(self.opts, s["opts"], strict=True):
            o.load_state_dict(v)
        self.stop = PairedStop.restore(s["stop"])
        self.seen = [set(x) for x in s["seen"]]
        self.target_visits = set(s["target_visits"])
        torch.set_rng_state(s["torch_rng"])

    # ---- results
    def audit(self):
        arms = K.COMPARISONS[self.comparison]
        out = {"comparison": self.comparison, "model": self.model, "repeat": self.repeat, "variant": self.variant,
               "sampling_seed": K.SEEDS[self.repeat], "seeds": self.seeds, "arms": arms, "S": self.plan.S,
               "status": self.stop.status, "extended": self.stop.extended, "total_updates": self.step,
               "common_step": self.stop.best_step, "joint_score": self.stop.best,
               "arm_best": self.stop.arm_best, "common_minus_own_best": self.stop.gaps(),
               "arm_still_improving": self.stop.arm_flags(), "baseline_losses": self.stop.base,
               "covered_at": self.stop.covered_at, "supervised_cells": self.cells, "supervision_sha256": self.stream,
               "initial_sha256": self.initial, "transform": self.space.digest(), "trace": self.stop.history,
               "training_free": [self.panel.baselines(a, self.space) for a in (0, 1)],
               "panel": {"people": self.panel.people, "targets": self.panel.targets, "sources": dict(self.panel.sources),
                         "sha256": K.digest(self.panel.audit)},
               "parameters": M.parameter_counts(self.nets[0]),
               "encoders": {k: [v[0], [state_digest(x) for x in (v[1] if isinstance(v[1], list) else [v[1]])]]
                            for k, v in self.keep.items()}}
        if self.comparison == "B":
            out["target_visit_coverage"] = [len(self.target_visits), sum(len(c) for c in self.plan.cand.values())]
        if self.comparison == "C":
            out["quota"] = self.c_quota
        return out


def folder_for(root, cohort, variant, model, comparison, repeat):
    return Path(root) / "pretrain" / f"{cohort}_{variant}_{model}_{comparison}_{repeat}"


def publish(run, dest, entry):
    """Encoders first, the audit last and atomically: an interrupted publication is simply repeated."""
    for name, (step, states) in sorted(run.keep.items()):
        for a, s in enumerate(states if isinstance(states, list) else [states]):
            arm = a if isinstance(states, list) else int(name[-1])
            write_atomic(dest / f"encoder_{name.rstrip('01')}_{arm}.pt", {"step": step, "state": s})
    P.write_json_atomic(dest / "audit.json", dict(run.audit(), entry=entry))


def execute(make, dest, entry, max_seconds):
    """One process slice of a task. Returns 0 finished, 75 continue in a new process, 76 failed once, 1 failed twice.

    A run that reaches 150 S always ends its process and continues from disk. A nonfinite value voids the pair: the
    checkpoint is set aside and the task restarts once from the same seeds; a second failure is final.
    """
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with P.exclusive(dest):
        if (dest / "audit.json").exists():
            raise FileExistsError(dest / "audit.json")
        failures = sorted(dest.glob("failure_*.json"))
        if len(failures) >= 2:
            return 1
        P.claim(dest / "entry.json", entry)
        # One checkpoint per attempt: once a failure is on record, the voided checkpoint can no longer be reached.
        attempt = len(failures)
        ck, started, run = dest / f"checkpoint_{attempt}.pt", time.perf_counter(), None
        try:
            run = make()
            if ck.exists():
                run.restore(torch.load(ck, weights_only=False))
            with open(dest / "slices.txt", "a", encoding="utf-8") as log:
                log.write(f"{socket.gethostname()} {os.environ.get('SLURM_JOB_ID', '-')} {os.getpid()} attempt {attempt} starts at step {run.step}\n")
            extended = run.stop.extended
            while run.running:
                if run.advance():
                    write_atomic(ck, run.state())
                    if run.running and (run.stop.extended != extended or time.perf_counter() - started > max_seconds):
                        return 75
        except FloatingPointError as e:
            P.write_json_atomic(dest / f"failure_{attempt + 1}.json", {"step": None if run is None else run.step, "reason": str(e),
                                                                       "host": socket.gethostname()})
            return 76 if attempt == 0 else 1
        publish(run, dest, entry)
        return 0


def load_encoder(folder, name, arm):
    """Encoder of one arm with its digest checked against the audit."""
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    stored = torch.load(folder / f"encoder_{name}_{arm}.pt", weights_only=True)
    state = stored["state"]
    key = name + (str(arm) if name == "own" else "")
    expected = audit["encoders"][key][1][0 if name == "own" else arm]
    if state_digest(state) != expected or stored["step"] != audit["encoders"][key][0]:
        raise ValueError("Archived encoder digest or step differs")
    return state, audit
