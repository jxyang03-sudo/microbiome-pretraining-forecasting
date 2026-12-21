"""Downstream fits of the own-best task x context grid (five cells, four settings) at every frozen label level of the
cohort, as the frozen P1 and P2 arms. POST HOC EXPLORATORY.

  P1f15, P1h15, P1s15   frozen partner: the P1 arm of the frozen B task of the same setting, fold and repeat
  P2p, P2f              frozen partner: the P2 arm
  P1f05, P1f50          mask-rate sensitivity; frozen partner: the P1 arm; sensitivity levels (8, 64) only

One task = one setting, one outer fold (r, f), one training seed (repeat) and one arm. The frozen downstream machinery is used
unchanged (fold rosters, initialisation, seeds, early stopping, learning-rate rule, predictions archive). Repeat 0 fits both
encoder learning rates and keeps the frozen rule; repeats 1 and 2 reuse the choice of repeat 0 of the same setting, arm and
fold, derived again from its stored fits. Before fitting, the frozen B task must have the same fold fingerprint,
transformation and head initialisation (the pretraining step is the cell's own, not the frozen common step); after fitting,
the archived test targets must be identical. The frozen archive is only read.
"""
import json
from pathlib import Path
import sys
import time

from submission.unified_abc_v1 import common as C
from . import own as G

OUT_ROOT = G.OUT_ROOT
ARMS = tuple(G.ARMS)


def levels(cohort, arm):
    return tuple(C.module("downstream").SENSITIVITY_LEVELS) if arm in G.MASK else tuple(cohort.params.levels)


def modules():
    return (C.module(x) for x in ("downstream", "pretrain", "provenance"))


def tag(arm):
    return f"B.{G.ARMS[arm][0]}.{arm}"


def folder(out_root, name, model, r, f, arm, repeat, evaluate=True):
    return Path(out_root) / "downstream" / f"{'' if evaluate else 'dry_'}{name}_{model}_r{r}_f{f}_{arm}_{repeat}"


def frozen_partner(root, name, model, r, f, repeat, fold, space):
    DS = C.module("downstream")
    a = C.read(DS.folder_for(Path(root), name, model, r, f, f"main_B_{repeat}") / "audit.json")
    want = {"cohort": name, "model": model, "r": r, "f": f, "repeat": repeat, "kind": f"main_B_{repeat}",
            "fingerprint": fold.fingerprint, "transform": space.digest(), "evaluated": True}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if bad:
        raise ValueError(f"The frozen B task differs: {bad}")
    return a


def reused(out_root, name, model, r, f, arm, fold, space):
    """{level: ratio} of repeat 0 of this setting, arm and fold, derived again from its stored fits."""
    DS, PT, _ = modules()
    dest = folder(out_root, name, model, r, f, arm, 0)
    audit = C.read(dest / "audit.json")
    if (audit["cohort"], audit["model"], audit["r"], audit["f"], audit["repeat"], audit["arm"], audit["fingerprint"]) != \
            (name, model, r, f, 0, arm, fold.fingerprint):
        raise ValueError("The learning-rate choice comes from another task")
    state = G.load_encoder(out_root, name, model, arm, 0, space)[0]
    head = PT.state_digest(fold.network(model, 0).heads.state_dict())
    out = {}
    for level in levels(fold.cohort, arm):
        done = DS.stored_fit(dest, f"{tag(arm)}_{level}", level, 0, PT.state_digest(state), head, None)
        if done is None or done[0] != audit["fits"].get(f"{tag(arm)}|{level}"):
            raise ValueError("The audit of repeat 0 differs from its stored fits")
        DS.check_rosters(done[0], fold, level)
        out[level] = done[0]["encoder_lr_ratio"]
    if set(audit["fits"]) != {f"{tag(arm)}|{level}" for level in levels(fold.cohort, arm)}:
        raise ValueError("The audit of repeat 0 holds other fits")
    return out


def execute(root, out_root, cohort, space, model, r, f, repeat, arm, entry, patience=None, limit=None, evaluate=True):
    DS, _, P = modules()
    name = cohort.params.name
    if (name, model) not in G.SETTINGS or arm not in ARMS:
        raise ValueError("Unknown setting or arm")
    dest = folder(out_root, name, model, r, f, arm, repeat, evaluate)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with P.exclusive(dest):
        if (dest / "audit.json").exists():
            raise FileExistsError(dest / "audit.json")
        P.claim(dest / "entry.json", entry)
        return _execute(root, out_root, cohort, space, model, r, f, repeat, arm, entry, patience or DS.PATIENCE,
                        limit or DS.LIMIT, evaluate, dest)


def _execute(root, out_root, cohort, space, model, r, f, repeat, arm, entry, patience, limit, evaluate, dest):
    DS, PT, P = modules()
    name = cohort.params.name
    started, fold = time.perf_counter(), DS.Fold(cohort, space, r, f)
    partner = frozen_partner(root, name, model, r, f, repeat, fold, space)
    state, pa = G.load_encoder(out_root, name, model, arm, repeat, space)
    task = G.ARMS[arm][0]
    if partner["encoders"][f"B.{task}"][:3] != ["common", G.INDEX[task], pa["frozen_common_step"]]:
        raise ValueError(f"The pretraining belongs to another frozen run than the frozen {task} fit")
    head_sha, sha = PT.state_digest(fold.network(model, repeat).heads.state_dict()), PT.state_digest(state)
    for level in levels(cohort, arm):
        if partner["fits"][f"B.{task}|{level}"]["head_init_sha256"] != head_sha:
            raise ValueError(f"The head initialisation differs from the frozen {task} fit")
    ratios = reused(out_root, name, model, r, f, arm, fold, space) if repeat else {}
    records, nets, label = {}, {}, tag(arm)
    for level in levels(cohort, arm):
        fit_name, ratio = f"{label}_{level}", ratios.get(level)
        done = DS.stored_fit(dest, fit_name, level, repeat, sha, head_sha, ratio)
        if done is None:
            net, rec = fold.select(model, level, state, patience, limit) if repeat == 0 else \
                fold.fit(model, level, repeat, state, ratio, patience, limit)
            PT.write_atomic(dest / f"weights_{fit_name}.pt", net.state_dict())
            P.write_json_atomic(dest / f"fit_{fit_name}.json", rec)
        else:
            rec, net = done[0], fold.network(model, repeat)
            net.load_state_dict(done[1], strict=True)
        DS.check_fit(rec, level, repeat, sha, head_sha, ratio)
        DS.check_rosters(rec, fold, level)
        records[f"{label}|{level}"], nets[label, level] = rec, net
    audit = {"cohort": name, "model": model, "r": r, "f": f, "repeat": repeat, "arm": arm, "tag": label,
             "fingerprint": fold.fingerprint, "transform": space.digest(), "n_val": len(fold.val), "n_train": len(fold.train),
             "evaluated": evaluate, "fits": records, "encoder": [pa["encoder"][0], sha], "pretrain_audit": pa["encoder"],
             "frozen_partner": P.sha(DS.folder_for(Path(root), name, model, r, f, f"main_B_{repeat}") / "audit.json"),
             "entry": entry, "seconds": time.perf_counter() - started}
    if evaluate:                                  # test patients are encoded only after every fit is stored
        enc, rows = fold.test()
        preds = {k: DS.predict(net, rows, enc) for k, net in nets.items()}
        stored = DS.archive(dest / "predictions.npz", cohort, space, rows, enc, preds)
        for (t, level), p in preds.items():
            direct = DS.direct_mse(space, rows, enc, p)
            if set(direct) != set(stored[t][str(level)]) or any(
                    abs(stored[t][str(level)][k] - v) > 1e-5 * max(1.0, v) for k, v in direct.items()):
                raise ValueError("The archived predictions do not reproduce the patient errors")
        audit["n_test"], audit["archive_sha256"] = len(rows), P.sha(dest / "predictions.npz")
        audit["targets"] = DS.target_record(dest / "predictions.npz")[0]
        if audit["targets"] != partner["targets"]:
            raise ValueError("The test targets differ from the frozen B task")
    P.write_json_atomic(dest / "audit.json", audit)
    return json.loads((dest / "audit.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------ command line
def tasks():
    """(cohort, model, r, f, repeat, arm) in submission order: the grid before the mask-rate cells; within each, every
    repeat 0 first (later repeats reuse its choice)."""
    return [(name, model, r, f, s, arm) for group in (G.GRID, G.MASK) for s in range(3) for name, model in G.SETTINGS
            for arm in group for r in range(3) for f in range(5)]


def main(argv=None):
    import argparse
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, required=True)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--authorized", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(2)
    if not a.authorized:
        ap.error("Stages that update weights need --authorized")
    name, model, r, f, repeat, arm = tasks()[a.index]
    cohort, space, _ = C.module("freeze").task(C.ROOT, name, model, True)
    entry = {"pretrain": G.entry_for(C.ROOT, name, model, repeat), "task": [name, model, r, f, repeat, arm]}
    out = execute(C.ROOT, OUT_ROOT, cohort, space, model, r, f, repeat, arm, entry, evaluate=not a.dry)
    print(json.dumps({"task": [name, model, r, f, repeat, arm], "fits": sorted(out["fits"]), "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
