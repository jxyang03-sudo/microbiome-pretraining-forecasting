"""Downstream fine-tuning of one outer fold: Scratch or the arms of one pretraining run, all label levels.

Early stopping counts optimisation updates, so that small label levels (one update per epoch) are not stopped after a
handful of steps. Scratch and the arms of one repeat share the downstream random stream. Tasks resume fit by fit.
"""
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.hmp2_pretrain_v1 import training as T
from . import cohorts as C, core as K, models as M, pretrain as PT, provenance as P, tasks

MICRO = 4
SENSITIVITY_LEVELS = (8, 64)
# (epochs, updates): the larger of both applies to patience and to the limit; interval in (epochs, updates) likewise.
PATIENCE, LIMIT, INTERVAL = (10, 100), (300, 1200), (1, 4)
# Encoder learning rates relative to the head. Chosen per fold, level and initialisation (Scratch included) on the
# labelled validation patients of repeat 0 and reused by repeats 1 and 2 of the same fold. The default (first) is
# replaced only if the smaller rate lowers the validation loss by at least LR_MARGIN (guard against negative transfer).
ENCODER_LR, LR_MARGIN = (1.0, 0.1), 0.01


def arms_of(variant, comparison):
    """[(tag, encoder name, arm index, levels or None)] fitted from one pretraining run."""
    names = K.COMPARISONS[comparison]
    if variant == "nonewborn":
        return [(f"{comparison}.{n}.nonewborn", "common", a, SENSITIVITY_LEVELS) for a, n in enumerate(names)]
    return [(f"{comparison}.{n}", "common", a, None) for a, n in enumerate(names)] + \
        [(f"{comparison}.{n}.own", "own", a, SENSITIVITY_LEVELS) for a, n in enumerate(names)]


def example(cohort, key):
    days = next(iter(cohort.down[key].segments.values()))[0]
    return {"pid": key, "inp": cohort.history_index(days), "query": cohort.target_index(days)}


def losses(net, b):
    """Patient-level forecast losses in the standardised CLR space."""
    m = b["q_mask"].float().unsqueeze(-1)
    return ((net.forecast(b) - b["targets"]) ** 2 * m).sum((1, 2)) / (m.sum((1, 2)) * b["targets"].shape[-1])


def fit_loop(net, rows, enc, vb, seed, ratio, patience=PATIENCE, limit=LIMIT):
    """AdamW with validation-based early stopping measured in updates; the best weights are restored."""
    encoder, heads = list(net.encoder.parameters()), list(net.heads.parameters())
    params = encoder + heads
    opt = torch.optim.AdamW([{"params": encoder, "lr": T.LR * ratio}, {"params": heads, "lr": T.LR}], weight_decay=T.WD)
    per = -(-len(rows) // T.BATCH)
    wait, cap, every = (max(e * per, u) for e, u in (patience, limit, INTERVAL))
    began = time.perf_counter()
    best, best_update, state, update, epoch, trace, seen = float("inf"), 0, None, 0, 0, [], set()
    while update < cap and update - best_update < wait:
        epoch += 1
        for b in T.batches(rows, enc, np.random.default_rng([int(seed), epoch])):
            update += 1
            torch.manual_seed(int(seed) * 100003 % (2 ** 31) + update)
            net.train()
            opt.zero_grad(set_to_none=True)
            n, total = len(b["pids"]), 0.0
            seen.update(b["pids"])
            for part, _ in tasks.uniform_parts(b, MICRO):
                loss = losses(net, part).sum() / n
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite training loss")
                loss.backward()
                total += float(loss.detach())
            torch.nn.utils.clip_grad_norm_(params, T.CLIP, error_if_nonfinite=True)
            opt.step()
            if update % every and update != cap:
                continue
            v = evaluate_loss(net, vb)
            if not np.isfinite(v):
                raise FloatingPointError("nonfinite validation loss")
            trace.append([update, total, v])
            if v < best:
                best, best_update = v, update
                state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            elif update - best_update >= wait:
                break
            if update >= cap:
                break
    net.load_state_dict(state, strict=True)
    net.eval()
    return {"best_update": best_update, "updates": update, "best_val": best, "trace": trace, "seen": sorted(seen), "seconds": time.perf_counter() - began,
            "patience": wait, "limit": cap, "interval": every, "at_limit": update >= cap}


@torch.no_grad()
def evaluate_loss(net, vb):
    net.eval()
    return sum(float(losses(net, part).double().sum()) for part, _ in tasks.uniform_parts(vb, MICRO)) / len(vb["pids"])


class Fold:
    """Rosters and encodings of one outer fold; test patients are encoded only by `test`."""

    def __init__(self, cohort, space, r, f):
        self.cohort, self.space, self.r, self.f = cohort, space, r, f
        self.val, self.train, self._test = cohort.roster(r, f)
        people = [cohort.down[k] for k in (*self.val, *self.train)]
        self.enc = C.encode(cohort, space, people)
        if set(self.enc) & set(self._test):
            raise ValueError("Test patients were encoded before evaluation")
        self.vb = T.collate([example(cohort, k) for k in self.val], self.enc)
        self.fingerprint = K.digest([sorted(self.val), self.train, sorted(self._test), space.digest()])

    def fit(self, model, level, repeat, state, ratio, patience=PATIENCE, limit=LIMIT):
        ids = self.train[:level]
        rows = [example(self.cohort, k) for k in ids]
        if len(rows) != level or any(r["inp"].size < 2 or not r["query"].size for r in rows):
            raise ValueError("Effective training roster differs from the level")
        seeds = M.downstream_seeds(model, self.r, self.f, repeat)
        net = M.make(model, self.space.width, seeds, C.patch_width(self.cohort.params))
        head = PT.state_digest(net.heads.state_dict())
        if state is not None:
            net.load_encoder_state(state)
        start = PT.state_digest(net.encoder.state_dict())
        seed = seeds["base"] + 100 + self.cohort.params.levels.index(level)
        rec = fit_loop(net, rows, self.enc, self.vb, seed, ratio, patience, limit)
        if rec.pop("seen") != sorted(ids):
            raise ValueError("The batches do not cover exactly the labelled patients")
        return net, {"level": level, "repeat": repeat, "encoder_lr_ratio": ratio, **rec, "head_init_sha256": head, "encoder_init_sha256": start,
                     "roster_sha256": K.digest(ids), "validation_sha256": K.digest(sorted(self.val)),
                     "final_sha256": PT.state_digest(net.state_dict())}

    def select(self, model, level, state, patience=PATIENCE, limit=LIMIT):
        """Repeat 0: fit both encoder learning rates; the smaller one needs a clear validation advantage."""
        best = None
        tried = []
        for ratio in ENCODER_LR:
            net, rec = self.fit(model, level, 0, state, ratio, patience, limit)
            tried.append([ratio, rec["best_val"], rec["best_update"], rec["updates"], rec["at_limit"], rec["seconds"]])
            if best is None or rec["best_val"] <= (1 - LR_MARGIN) * best[1]["best_val"]:
                best = net, rec
        best[1]["tried"] = tried
        best[1]["seconds"] = sum(t[5] for t in tried)
        return best

    def network(self, model, repeat):
        return M.make(model, self.space.width, M.downstream_seeds(model, self.r, self.f, repeat), C.patch_width(self.cohort.params))

    def test(self):
        if not self._test:
            raise ValueError("Empty test roster")
        enc = C.encode(self.cohort, self.space, [self.cohort.down[k] for k in self._test])
        return enc, [example(self.cohort, k) for k in self._test]


@torch.no_grad()
def predict(net, rows, enc):
    """Standardised CLR forecasts, one patient per call (no dependence on other patients)."""
    net.eval()
    return [net.forecast(T.collate([r], enc))[0, :len(r["query"])].numpy() for r in rows]


def archive(path, cohort, space, rows, enc, predictions):
    """predictions: {(tag, level): [array per patient]}. Returns per-patient MSE recomputed from the stored file."""
    owner = np.concatenate([np.full(len(r["query"]), i) for i, r in enumerate(rows)])
    days = [next(iter(cohort.down[r["pid"]].segments.values()))[0] for r in rows]
    stack = lambda key: space.to_clr(np.concatenate([enc[r["pid"]].Z[r[key]] for r in rows])).astype(np.float32)  # noqa: E731
    data = {"people": np.array([r["pid"] for r in rows]), "features": np.array(space.names), "row_person": owner,
            "row_day": np.concatenate([d[r["query"]] for d, r in zip(days, rows)]),
            "row_visit": np.concatenate([r["query"] for r in rows]),
            "history_day": np.concatenate([d[r["inp"]] for d, r in zip(days, rows)]),
            "history_person": np.concatenate([np.full(len(r["inp"]), i) for i, r in enumerate(rows)]),
            "history_clr": stack("inp"), "observed": np.ones((len(owner), space.width), bool),
            "truth_clr": stack("query"), "transform": np.array(space.digest())}
    for (tag, level), p in predictions.items():
        if [len(x) for x in p] != [len(r["query"]) for r in rows]:
            raise ValueError("Prediction rows differ from the queried visits")
        data[f"pred|{tag}|{level}"] = space.to_clr(np.concatenate(p)).astype(np.float32)
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **data)
    os.replace(tmp, path)                       # only ever called for a task without an audit
    return recompute(path)


def target_record(path):
    """(exact fingerprint of people, visits, days, features and observation flags; true CLR values)."""
    a = np.load(path)
    return K.digest([[str(p) for p in a["people"]], a["row_person"].tolist(), a["row_day"].tolist(), a["row_visit"].tolist(),
                     a["history_person"].tolist(), a["history_day"].tolist(), [str(x) for x in a["features"]],
                     int(a["observed"].sum()), list(a["observed"].shape), str(a["transform"])]), a["truth_clr"]


def recompute(path):
    a = np.load(path)
    people, owner, truth = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
    if len(set(people)) != len(people) or not np.all(a["observed"]):
        raise ValueError("Unexpected archive content")
    out = {}
    for name in a.files:
        if name.startswith("pred|"):
            _, tag, level = name.split("|")
            row = ((a[name].astype(float) - truth) ** 2).mean(1)
            out.setdefault(tag, {})[level] = {p: float(row[owner == i].mean()) for i, p in enumerate(people)}
    return out


def direct_mse(space, rows, enc, p):
    return {r["pid"]: float(((space.to_clr(x) - space.to_clr(enc[r["pid"]].Z[r["query"]])) ** 2).mean())
            for r, x in zip(rows, p)}


def folder_for(root, cohort, model, r, f, kind):
    return root / "downstream" / f"{cohort}_{model}_r{r}_f{f}_{kind}"


def expected_fits(variant, comparison, levels):
    """Exact tag|level set of one task (comparison None: Scratch)."""
    arms = [("Scratch", None, None, None)] if comparison is None else arms_of(variant, comparison)
    return {f"{tag}|{level}" for tag, _, _, only in arms for level in levels if only is None or level in only}


def chosen_ratio(tried):
    """The learning-rate rule applied to the recorded validation losses of repeat 0."""
    if [t[0] for t in tried] != list(ENCODER_LR) or not all(np.isfinite(t[1]) for t in tried):
        raise ValueError("The learning-rate record is incomplete")
    best = tried[0]
    for t in tried[1:]:
        if t[1] <= (1 - LR_MARGIN) * best[1]:
            best = t
    return best


def check_fit(rec, level, repeat, encoder_sha, head_sha, ratio):
    """A fit record must come from exactly this initialisation, level, repeat and learning-rate decision."""
    if rec["level"] != level or rec["repeat"] != repeat or rec["encoder_init_sha256"] != encoder_sha or rec["head_init_sha256"] != head_sha:
        raise ValueError("A fit belongs to another arm, level, repeat or initialisation")
    point = min(rec["trace"], key=lambda t: t[2])                           # the earliest of the best validation points
    if [point[0], point[2]] != [rec["best_update"], rec["best_val"]]:
        raise ValueError("The selected point does not follow from the validation trace")
    if repeat == 0:
        best = chosen_ratio(rec["tried"])
        if [rec[k] for k in ("encoder_lr_ratio", "best_val", "best_update", "updates", "at_limit")] != best[:5]:
            raise ValueError("The learning-rate choice does not follow from its record")
    elif ratio is None or rec["encoder_lr_ratio"] != ratio or "tried" in rec:
        raise ValueError("A later repeat must reuse the learning rate of repeat 0")


def stored_fit(dest, name, level, repeat, encoder_sha, head_sha, ratio):
    rec, weights = dest / f"fit_{name}.json", dest / f"weights_{name}.pt"
    if not rec.exists():
        return None
    rec = json.loads(rec.read_text(encoding="utf-8"))
    state = torch.load(weights, weights_only=True)
    if PT.state_digest(state) != rec["final_sha256"]:
        raise ValueError("Stored weights differ from their record")
    check_fit(rec, level, repeat, encoder_sha, head_sha, ratio)
    return rec, state


def execute(root, cohort, space, model, r, f, repeat, source, entry, levels=None, patience=PATIENCE, limit=LIMIT, evaluate=True):
    """source: None for Scratch, else (variant, comparison) of the finished pretraining run of this repeat."""
    name, levels = cohort.params.name, tuple(levels or cohort.params.levels)
    if source is None:
        kind, arms = f"scratch_{repeat}", [("Scratch", None, None, None)]
    else:
        variant, comparison = source
        kind, arms = f"{variant}_{comparison}_{repeat}", arms_of(variant, comparison)
    if not evaluate:
        kind = "dry_" + kind
    dest = folder_for(root, name, model, r, f, kind)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with P.exclusive(dest):
        return _execute(root, cohort, space, model, r, f, repeat, source, entry, levels, patience, limit, evaluate, kind, arms, dest)


def first_repeat(root, name, model, r, f, kind, fold, entry):
    """Audit of repeat 0 whose learning-rate choice is reused."""
    other = kind[:-1] + "0"
    a = json.loads((folder_for(root, name, model, r, f, other) / "audit.json").read_text(encoding="utf-8"))
    want = {"cohort": name, "model": model, "r": r, "f": f, "repeat": 0, "kind": other, "fingerprint": fold.fingerprint, "entry": entry}
    if any(a[k] != v for k, v in want.items()):
        raise ValueError("The learning-rate choice comes from another task, fold or input version")
    return a


def encoder_of(root, name, model, variant, comparison, repeat, encoder, arm, space, entry):
    """(state, step) of one arm of the finished pretraining run; every field of its identity is checked."""
    state, pa = PT.load_encoder(PT.folder_for(root, name, variant, model, comparison, repeat), encoder, arm)
    want = {"comparison": comparison, "model": model, "repeat": repeat, "variant": variant, "transform": space.digest(),
            "sampling_seed": K.SEEDS[repeat], "entry": entry, "arms": list(K.COMPARISONS[comparison])}
    if any(pa[k] != v for k, v in want.items()) or pa["status"] not in ("stopped", "budget-truncated"):
        raise ValueError("The encoder comes from another pretraining task or input version")
    return state, pa["encoders"][encoder + (str(arm) if encoder == "own" else "")][0]


def reused_choices(root, model, kind, fold, entry, source, arms, levels):
    """{tag|level: ratio} of repeat 0, derived again from its stored fits instead of being read from its audit.

    Every fit must come from the initialisation of repeat 0, its weights and rosters must match, its trace must give its
    selected point and the 1% rule must give its learning rate.
    """
    name, r, f = fold.cohort.params.name, fold.r, fold.f
    audit, dest, out = first_repeat(root, name, model, r, f, kind, fold, entry), folder_for(root, name, model, r, f, kind[:-1] + "0"), {}
    blank = fold.network(model, 0)
    head = PT.state_digest(blank.heads.state_dict())
    for tag, encoder, arm, only in arms:
        net = blank if encoder is None else fold.network(model, 0)
        if encoder is not None:
            net.load_encoder_state(encoder_of(root, name, model, *source, 0, encoder, arm, fold.space, entry)[0])
        sha = PT.state_digest(net.encoder.state_dict())
        for level in levels:
            if only is None or level in only:
                done = stored_fit(dest, f"{tag}_{level}", level, 0, sha, head, None)
                if done is None or done[0] != audit["fits"].get(f"{tag}|{level}"):
                    raise ValueError("The audit of repeat 0 differs from its stored fits")
                check_rosters(done[0], fold, level)
                out[f"{tag}|{level}"] = done[0]["encoder_lr_ratio"]
    if set(out) != set(audit["fits"]):
        raise ValueError("The audit of repeat 0 holds other fits")
    return out


def check_rosters(rec, fold, level):
    if rec["roster_sha256"] != K.digest(fold.train[:level]) or rec["validation_sha256"] != K.digest(sorted(fold.val)):
        raise ValueError("A stored fit used another roster")


def _execute(root, cohort, space, model, r, f, repeat, source, entry, levels, patience, limit, evaluate, kind, arms, dest):
    name = cohort.params.name
    if (dest / "audit.json").exists():
        raise FileExistsError(dest / "audit.json")
    P.claim(dest / "entry.json", entry)
    started, fold = time.perf_counter(), Fold(cohort, space, r, f)
    ratios = reused_choices(root, model, kind, fold, entry, source, arms, levels) if repeat else {}
    records, nets, sources = {}, {}, {}
    blank = fold.network(model, repeat)                                     # the only admissible random initialisation
    scratch_sha, head_sha = PT.state_digest(blank.encoder.state_dict()), PT.state_digest(blank.heads.state_dict())
    for tag, encoder, arm, only in arms:
        state, sha = None, scratch_sha
        if encoder is not None:
            state, step = encoder_of(root, name, model, *source, repeat, encoder, arm, space, entry)
            sha = PT.state_digest(state)
            sources[tag] = [encoder, arm, step, sha]
        for level in levels:
            if only is not None and level not in only:
                continue
            fit_name, ratio = f"{tag}_{level}", ratios.get(f"{tag}|{level}")
            done = stored_fit(dest, fit_name, level, repeat, sha, head_sha, ratio)
            if done is None:
                net, rec = fold.select(model, level, state, patience, limit) if repeat == 0 else \
                    fold.fit(model, level, repeat, state, ratio, patience, limit)
                PT.write_atomic(dest / f"weights_{fit_name}.pt", net.state_dict())
                P.write_json_atomic(dest / f"fit_{fit_name}.json", rec)
            else:
                rec, net = done[0], fold.network(model, repeat)
                net.load_state_dict(done[1], strict=True)
            check_fit(rec, level, repeat, sha, head_sha, ratio)
            check_rosters(rec, fold, level)
            records[f"{tag}|{level}"], nets[tag, level] = rec, net
    audit = {"cohort": name, "model": model, "r": r, "f": f, "repeat": repeat, "kind": kind, "fingerprint": fold.fingerprint,
             "transform": space.digest(), "n_val": len(fold.val), "n_train": len(fold.train), "evaluated": evaluate,
             "fits": records, "encoders": sources, "entry": entry, "seconds": time.perf_counter() - started}
    if evaluate:                                  # test patients are encoded only after every fit is stored
        enc, rows = fold.test()
        preds = {k: predict(net, rows, enc) for k, net in nets.items()}
        stored = archive(dest / "predictions.npz", cohort, space, rows, enc, preds)
        for (tag, level), p in preds.items():
            direct = direct_mse(space, rows, enc, p)
            if set(direct) != set(stored[tag][str(level)]) or any(
                    abs(stored[tag][str(level)][k] - v) > 1e-5 * max(1.0, v) for k, v in direct.items()):
                raise ValueError("The archived predictions do not reproduce the patient errors")
        audit["n_test"], audit["archive_sha256"] = len(rows), P.sha(dest / "predictions.npz")
        audit["targets"] = target_record(dest / "predictions.npz")[0]
    P.write_json_atomic(dest / "audit.json", audit)
    return json.loads((dest / "audit.json").read_text(encoding="utf-8"))
