"""Plan, pretrain and evaluate the six MSK mechanism arms."""
import argparse
import hashlib
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from benchmarks.hmp2_pretrain_v1.models import Net
from benchmarks.hmp2_pretrain_v1_models.models_more import NetX
from benchmarks.hmp2_pretrain_v1_batch2.models import Net as BatchNet
from benchmarks.hmp2_pretrain_v1_batch2.run import bind
from benchmarks.msk_validation_v1 import run as R
from benchmarks.small_sample_stats_v1.run import read
from . import design as D
from .recount_budget import auxiliary_weekly_budget
from benchmarks.msk_validation_v1.data import GenusSpace

MODELS = {"M2": Net, "M1": Net, "M5": NetX, "M7F": BatchNet}
ARMS = ("C-linked", "C-single", "A-linked", "A-single", "P1", "P2")
JOBS = tuple((r, f, n, s) for r in range(3) for f in range(5) for n in R.SIZES for s in D.SEEDS)
MICRO = {"M1": 16, "M2": 2, "M5": 16, "M7F": 2}
TARGETS = 16
STEPS_PER_ROUND = 32
DEFAULT_STEPS = 960
T = R.T


def setup(dev, aux, r, f, n):
    schedule = {p: SimpleNamespace(weeks=np.asarray(D.days(seq)) / 7) for p, seq in dev.items()}
    outer, test = R.split(schedule, r, f)
    part = R.nested(schedule, outer, r, f)[n]
    if part is None:
        raise ValueError("Locked downstream subset is infeasible")
    inner, early = part
    tr, va, source = D.pool(aux, dev, inner, early, test, r, f, n)
    return inner, early, test, tr, va, source


def transform_record(pre):
    return {"names": pre.names, "genera": pre.genera, "eps": pre.eps, "mean": pre.mean.tolist(),
            "sd": pre.sd.tolist(), "sha256": R.V.pre_fingerprint(pre)}


def restore_transform(record):
    pre = GenusSpace()
    pre.names, pre.genera, pre.eps = record["names"], record["genera"], record["eps"]
    pre.mean, pre.sd = np.asarray(record["mean"]), np.asarray(record["sd"])
    pre.M = np.eye(len(pre.names))
    pre.index = {name: i for i, name in enumerate(pre.names)}
    if R.V.pre_fingerprint(pre) != record["sha256"]:
        raise ValueError("Cached transformation digest differs")
    return pre


def plan(dev, aux):
    diagnostics = {}
    for r, f, n in dict.fromkeys(job[:3] for job in JOBS):
        inner, early, _, tr, va, source = setup(dev, aux, r, f, n)
        diag = {str(s): auxiliary_weekly_budget(tr, source, s)[2] for s in D.SEEDS}
        diagnostics[f"{r}:{f}:{n}"] = {
            "candidate_A": len(inner), "candidate_B": len(aux), "downstream_early_stop": len(early),
            "pretraining_validation": len(va), "C": diag, "P2_train": D.pair_counts(D.pair_index(tr), source),
            "pool_fingerprint": D.fingerprint([sorted(tr), sorted(va)]),
            "transform": transform_record(D.model_space(tr)),
            "P2_validation": D.pair_counts(D.pair_index(va), source)}
    k = min(row["K"] for diag in diagnostics.values() for row in diag["C"].values())
    if not k:
        raise ValueError("No common feasible K under the fixed matching rules")
    return {"suggested_K": k, "C_policy": "auxiliary_only_weekly", "diagnostics": diagnostics}


def scheduled_targets(sequence_ids, indices, seed, step):
    visits = [(p, i) for p in sequence_ids for i in indices[p]]
    blocks = (len(visits) + TARGETS - 1) // TARGETS
    cycle, block = divmod(step - 1, blocks)
    start = block * TARGETS
    order = np.random.default_rng([seed, cycle, 23]).permutation(len(visits))
    return [visits[j] for j in order[start:start + TARGETS]]


def masks(targets, width, rng):
    if width < 3:
        raise ValueError("At least three features are required for matched cell masking")
    count = min(width - 1, max(2, round(width * .15)))
    return [(p, i, rng.choice(width, count, replace=False)) for p, i in targets]


def p1_batch(encoded, selection, targets, singleton):
    examples, selected = [], {}
    for p, i, cols in targets:
        selected.setdefault(p, []).append((i, cols))
    if singleton:
        split = {}
        for p, visits in selected.items():
            item = encoded[p]
            for i, cols in visits:
                key = f"{p}|visit:{i}"
                split[key] = R.V.Encoded(key, item.weeks[i:i + 1], item.Z[i:i + 1])
                mask = np.zeros((1, item.Z.shape[1]), bool)
                mask[0, cols] = True
                examples.append({"pid": key, "inp": np.array([0]), "target_mask": mask})
        return T.collate(examples, split)
    for p, visits in selected.items():
        mask = np.zeros_like(encoded[p].Z, dtype=bool)
        for i, cols in visits:
            mask[i, cols] = True
        examples.append({"pid": p, "inp": np.array(selection[p]), "target_mask": mask})
    return T.collate(examples, encoded)


def p2_examples(index, rng, count):
    order = rng.permutation(len(index))
    result = []
    for offset in range(count):
        slot = index[order[offset % len(index)]]
        pid = rng.choice(sorted(slot))
        history, target = slot[pid][int(rng.integers(len(slot[pid])))]
        result.append({"pid": pid, "inp": np.array(history), "query": np.array([target])})
    return result


def arm_data(raw, source, seed, k):
    linked, unlinked, report = auxiliary_weekly_budget(raw, source, seed, k)
    all_multi = {p: list(range(len(seq))) for p, seq in raw.items() if len(seq) > 1}
    index = D.pair_index(raw)
    elig = set().union(*index)
    common = {p: all_multi[p] for p in sorted(elig)}
    return {"C-linked": linked, "C-single": unlinked, "A-linked": all_multi, "A-single": all_multi,
            "P1": common, "P2": common}, index, report


def objective(net, batch, p2):
    return T.forecast_loss(net.p2(batch), batch) if p2 else T.p1_loss(net.p1(batch), batch)


def train_step(net, opt, batch, p2, seed):
    torch.manual_seed(seed)
    net.train()
    opt.zero_grad(set_to_none=True)
    weight = lambda part: part["q_mask"].sum().item() if p2 else part["target_mask"].sum().item()
    denominator = weight(batch)
    if not denominator:
        raise ValueError("No supervised cells")
    # Cell weighting makes linked and single-visit versions share the loss denominator.
    for part, _ in T.chunks(batch, 1):
        loss = objective(net, part, p2) * (weight(part) / denominator)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite pretraining loss")
        loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), T.CLIP, error_if_nonfinite=True)
    opt.step()
    return int(denominator * batch["values"].shape[-1] if p2 else denominator)


def partitions(dev, aux, r, f, n, plan_record):
    inner, early, test, tr, va, source = setup(dev, aux, r, f, n)
    record = plan_record["diagnostics"][f"{r}:{f}:{n}"]
    if D.fingerprint([sorted(tr), sorted(va)]) != record["pool_fingerprint"]:
        raise ValueError("Cached transformation pool differs")
    pre = restore_transform(record["transform"])
    fingerprint = D.fingerprint({"inner": sorted(inner), "early": sorted(early), "test": sorted(test),
                                 "pool": sorted(tr), "pre_validation": sorted(va),
                                 "transform": R.V.pre_fingerprint(pre)})
    return inner, early, test, tr, va, source, pre, fingerprint


def pretrain(dev, aux, job, model, k, steps, folder, plan_record):
    r, f, n, seed = job
    _, _, _, tr, va, source, pre, fingerprint = partitions(dev, aux, r, f, n, plan_record)
    selections, index, diagnostics = arm_data(tr, source, seed, k)
    cohort, _ = pre.msk(tr | va)
    enc = R.encode(cohort, sorted(cohort), pre)
    seeds = R.V.seeds_for(r, f, "M2")
    nets = {g: MODELS[model](model, pre.n_features, seeds) for g in ARMS}
    if len({R.V.digest(net.state_dict()) for net in nets.values()}) != 1:
        raise ValueError("Pretraining initialization differs")
    opts = {g: torch.optim.AdamW(net.parameters(), lr=T.LR, weight_decay=T.WD) for g, net in nets.items()}
    count = {g: 0 for g in ARMS}
    val_index = D.pair_index(va)
    val_sel = {p: list(range(len(seq))) for p, seq in va.items()}
    rng = np.random.default_rng([seed, 19])
    val_targets = masks([(p, int(rng.choice(val_sel[p]))) for p in sorted(val_sel)], pre.n_features, rng)
    validate_p1 = p1_batch(enc, val_sel, val_targets, False)
    val_pairs = []
    for p in sorted(va):
        strata = [slot[p] for slot in val_index if p in slot]
        matches = strata[int(rng.integers(len(strata)))]
        history, target = matches[int(rng.integers(len(matches)))]
        val_pairs.append({"pid": p, "inp": np.array(history), "query": np.array([target])})
    validate_p2 = T.collate(val_pairs, enc)
    if set(validate_p1["pids"]) != set(validate_p2["pids"]) or set(validate_p2["pids"]) != set(va):
        raise ValueError("Validation patient rosters differ")
    trace, best, initial, best_step, since, chosen = [], float("inf"), None, 0, 0, {}
    started = perf_counter()
    mask_hashes = {g: hashlib.sha256() for g in ("A-linked", "A-single")}
    for step in range(1, steps + 1):
        for g, net in nets.items():
            rng = np.random.default_rng([seed, step])
            if g == "P2":
                batch = T.collate(p2_examples(index, rng, TARGETS), enc)
            else:
                selection = selections[g]
                targets = masks(scheduled_targets(sorted(selection), selection, seed, step), pre.n_features, rng)
                if g in mask_hashes:
                    mask_hashes[g].update(D.fingerprint([(p, int(i), cols.tolist())
                                                        for p, i, cols in targets]).encode())
                batch = p1_batch(enc, selection, targets, g.endswith("single"))
            count[g] += train_step(net, opts[g], batch, g == "P2", seed * 1000 + step)
        if step % STEPS_PER_ROUND == 0 or step == steps:
            values = {}
            with torch.no_grad():
                for g, net in nets.items():
                    net.eval()
                    batch = validate_p2 if g == "P2" else validate_p1
                    values[g] = float(T.chunked_value(lambda n, b: objective(n, b, g == "P2"), net, batch, 1))
            if not all(np.isfinite(value) for value in values.values()):
                raise ValueError("Nonfinite validation loss")
            trace.append({"step": step, "loss": values, "round_seconds": perf_counter() - started})
            started = perf_counter()
            initial = initial or values
            score = np.mean([v / max(initial[g], 1e-12) for g, v in values.items()])
            if since < T.PATIENCE:
                if score < best:
                    best, best_step, since = score, step, 0
                    chosen = {g: net.encoder_state() for g, net in nets.items()}
                else:
                    since += 1
    if count["A-linked"] != count["A-single"] or count["C-linked"] != count["C-single"]:
        raise ValueError("Matched P1 arms have unequal supervision")
    mask_digests = {g: digest.hexdigest() for g, digest in mask_hashes.items()}
    if len(set(mask_digests.values())) != 1:
        raise ValueError("A masks differ")
    folder.mkdir(mode=0o700, parents=True)
    for g, state in chosen.items():
        R.V.write_state(folder / f"{g}.pt", state)
    R.write_json(folder / "audit.json", {"fingerprint": fingerprint, "job": job, "model": model,
                 "K": k, "steps": steps,
                 "selected_step": best_step, "supervised_cells": count, "C": diagnostics,
                 "A_mask_digests": mask_digests, "A_visits": sum(map(len, selections["A-linked"].values())),
                 "P1_P2_common_sequences": len(selections["P1"]),
                 "P2": D.pair_counts(index, source), "trace": trace,
                 "digests": {g: R.V.digest(state) for g, state in chosen.items()}})


def downstream(dev, aux, job, model, root, epochs, evaluate, plan_record):
    r, f, n, _ = job
    inner, early, test, _, _, _, pre, fingerprint = partitions(dev, aux, r, f, n, plan_record)
    directory = root / "pretrain"
    audit = read(directory / "audit.json")
    if (audit["fingerprint"] != fingerprint or audit["job"] != list(job) or audit["model"] != model):
        raise ValueError("Pretraining pool or transformation fingerprint differs")
    seeds = R.V.seeds_for(r, f, "M2")
    factory = SimpleNamespace(Net=MODELS[model], digest=R.V.digest)
    original = bind(R.initialized, V=factory)
    training = SimpleNamespace(**dict(vars(T), MICRO=MICRO))
    fit = bind(R.fit_forecast, initialized=original, T=training)
    cohort, _ = pre.msk(dev)
    encoded = R.encode(cohort, inner + early, pre)
    shared = {"F": pre.n_features}
    dest = root / "downstream"
    dest.mkdir(mode=0o700)
    scores, records, heads = {}, {}, set()
    for group in ("Scratch", *ARMS):
        state = None if group == "Scratch" else torch.load(directory / f"{group}.pt", weights_only=True)
        if state is not None and R.V.digest(state) != audit["digests"][group]:
            raise ValueError("Archived encoder digest differs")
        net, rec = fit(model, group, shared, encoded, inner, early, seeds, state, epochs)
        heads.add(rec["head_init_sha256"])
        records[group] = rec
        if evaluate:
            test_enc = R.encode(cohort, test, pre)
            examples = list(R.forecast_examples(test_enc, test))
            if len(examples) != len(test):
                raise ValueError("Test eligibility changed")
            scores[group] = R.score(R.predict(net, examples, test_enc), examples, test_enc, pre)
    if len(heads) != 1:
        raise ValueError("Downstream head initialization differs")
    R.write_json(dest / "audit.json", {"fingerprint": fingerprint, "job": job, "model": model, "fits": records})
    if evaluate:
        R.write_json(dest / "private.json", scores)


def job_root(root, model, job):
    return root / model / "_".join(map(str, job))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("plan", "precheck", "pretrain", "downstream"))
    p.add_argument("--msk", type=Path, required=True)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, default="M2")
    p.add_argument("--index", type=int, choices=range(len(JOBS)), default=0)
    p.add_argument("--k", type=int)
    p.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    p.add_argument("--authorized", action="store_true", required=True)
    a = p.parse_args()
    if a.root.resolve().is_relative_to(a.msk.resolve()):
        p.error("Output must be outside the input root")
    if a.stage != "plan" and (a.k is None or a.k <= 0 or a.k % 4 or a.steps <= 0):
        p.error("A positive approved K divisible by four and positive update budget are required")
    if a.stage == "precheck" and JOBS[a.index][:2] != (0, 0):
        p.error("Precheck only uses outer fold zero")
    torch.set_num_threads(2)
    raw, _, _ = D.read_all(a.msk)
    dev, aux = D.separate(raw)
    if (len(dev), len(aux)) != (423, 806):
        raise ValueError("MSK input counts differ from the approved population")
    if a.stage == "plan":
        a.root.mkdir(mode=0o700, parents=True)
        R.write_json(a.root / "plan.json", plan(dev, aux))
        return
    job = JOBS[a.index]
    root = job_root(a.root, a.model, job)
    plan_record = read(a.root / "plan.json")
    if plan_record.get("C_policy") != "auxiliary_only_weekly":
        p.error("Create a new plan for auxiliary-only weekly matching")
    if a.k > plan_record["suggested_K"]:
        p.error("Approved K exceeds the common feasible budget")
    if a.stage in ("pretrain", "precheck"):
        start = perf_counter()
        pretrain(dev, aux, job, a.model, a.k, min(a.steps, 64) if a.stage == "precheck" else a.steps,
                 root / "pretrain", plan_record)
        R.write_json(root / "pretrain_timing.json", {"seconds": perf_counter() - start, "peak_mib": R.peak_mib()})
    if a.stage in ("downstream", "precheck"):
        if a.stage == "downstream":
            record = read(root / "pretrain" / "audit.json")
            if record["K"] != a.k or record["steps"] != a.steps or (root / "precheck.json").exists():
                p.error("Pretraining budget differs or the archive is from precheck")
        start = perf_counter()
        downstream(dev, aux, job, a.model, root, 2 if a.stage == "precheck" else T.MAX_EPOCHS,
                   a.stage == "downstream", plan_record)
        R.write_json(root / ("precheck.json" if a.stage == "precheck" else "downstream_timing.json"),
                     {"seconds": perf_counter() - start, "peak_mib": R.peak_mib()})


if __name__ == "__main__":
    main()
