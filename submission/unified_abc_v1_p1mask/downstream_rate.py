"""Downstream fits of the P1 mask-rate supplement (MSK, M2, levels 8 and 64); P1 mask-rate sensitivity plan, revision 2.
POST HOC EXPLORATORY.

One task = one outer fold (r, f), one training seed (repeat) and one mask rate. It uses the frozen downstream machinery
unchanged (fold rosters, initialisation, seeds, early stopping, learning-rate rule, predictions archive) with the encoder of
the supplement pretraining of the same repeat. Repeat 0 fits both encoder learning rates and keeps the frozen rule; repeats
1 and 2 reuse the choice of repeat 0 of the same rate and fold, derived again from its stored fits.

Pairing with the frozen comparison is checked before and after fitting: the frozen B task of the same fold and repeat must
have the same fold fingerprint, transformation and head initialisation, its P1 encoder must come from the frozen common step
this supplement trained to, and the archived test targets must be identical. The frozen archive is only read.
"""
import json
from pathlib import Path
import sys
import time

from submission.unified_abc_v1 import common as C
from . import pretrain_rate as R

LEVELS = (8, 64)
OUT_ROOT = R.OUT_ROOT


def modules():
    return (C.module(x) for x in ("downstream", "pretrain", "provenance"))


def tag(rate):
    return f"B.P1.{R.label(rate)}"


def folder(out_root, r, f, rate, repeat, evaluate=True):
    return Path(out_root) / "downstream" / f"{'' if evaluate else 'dry_'}{R.COHORT}_{R.MODEL}_r{r}_f{f}_{R.label(rate)}_{repeat}"


def frozen_partner(root, r, f, repeat, fold, space):
    """Audit of the frozen B task of this fold and repeat."""
    DS = C.module("downstream")
    a = C.read(DS.folder_for(Path(root), R.COHORT, R.MODEL, r, f, f"main_B_{repeat}") / "audit.json")
    want = {"cohort": R.COHORT, "model": R.MODEL, "r": r, "f": f, "repeat": repeat, "kind": f"main_B_{repeat}",
            "fingerprint": fold.fingerprint, "transform": space.digest(), "evaluated": True}
    bad = [k for k, v in want.items() if a.get(k) != v]
    if bad:
        raise ValueError(f"The frozen B task differs: {bad}")
    return a


def encoder_sha(state):
    return C.module("pretrain").state_digest(state)


def reused(out_root, r, f, rate, fold, space):
    """{level: ratio} of repeat 0 of this rate and fold, derived again from its stored fits."""
    DS, PT, _ = modules()
    dest = folder(out_root, r, f, rate, 0)
    audit = C.read(dest / "audit.json")
    if (audit["r"], audit["f"], audit["repeat"], audit["rate"], audit["fingerprint"]) != (r, f, 0, rate, fold.fingerprint):
        raise ValueError("The learning-rate choice comes from another task")
    state = R.load_encoder(out_root, rate, 0, space)[0]
    head = PT.state_digest(fold.network(R.MODEL, 0).heads.state_dict())
    out = {}
    for level in LEVELS:
        done = DS.stored_fit(dest, f"{tag(rate)}_{level}", level, 0, encoder_sha(state), head, None)
        if done is None or done[0] != audit["fits"].get(f"{tag(rate)}|{level}"):
            raise ValueError("The audit of repeat 0 differs from its stored fits")
        DS.check_rosters(done[0], fold, level)
        out[level] = done[0]["encoder_lr_ratio"]
    if set(audit["fits"]) != {f"{tag(rate)}|{level}" for level in LEVELS}:
        raise ValueError("The audit of repeat 0 holds other fits")
    return out


def execute(root, out_root, cohort, space, r, f, repeat, rate, entry, patience=None, limit=None, evaluate=True):
    DS, _, P = modules()
    if rate not in R.RATES or tuple(LEVELS) != tuple(DS.SENSITIVITY_LEVELS):
        raise ValueError("Unknown rate or levels")
    dest = folder(out_root, r, f, rate, repeat, evaluate)
    dest.mkdir(mode=0o700, parents=True, exist_ok=True)
    with P.exclusive(dest):
        if (dest / "audit.json").exists():
            raise FileExistsError(dest / "audit.json")
        P.claim(dest / "entry.json", entry)
        return _execute(root, out_root, cohort, space, r, f, repeat, rate, entry, patience or DS.PATIENCE, limit or DS.LIMIT,
                        evaluate, dest)


def _execute(root, out_root, cohort, space, r, f, repeat, rate, entry, patience, limit, evaluate, dest):
    DS, PT, P = modules()
    started, fold = time.perf_counter(), DS.Fold(cohort, space, r, f)
    partner = frozen_partner(root, r, f, repeat, fold, space)
    state, pa = R.load_encoder(out_root, rate, repeat, space)
    if partner["encoders"]["B.P1"][:3] != ["common", 1, pa["frozen_common_step"]]:
        raise ValueError("The frozen P1 encoder of this repeat comes from another step")
    head_sha, sha = PT.state_digest(fold.network(R.MODEL, repeat).heads.state_dict()), encoder_sha(state)
    for level in LEVELS:
        if partner["fits"][f"B.P1|{level}"]["head_init_sha256"] != head_sha:
            raise ValueError("The head initialisation differs from the frozen P1 fit")
    ratios = reused(out_root, r, f, rate, fold, space) if repeat else {}
    records, nets, name = {}, {}, tag(rate)
    for level in LEVELS:
        fit_name, ratio = f"{name}_{level}", ratios.get(level)
        done = DS.stored_fit(dest, fit_name, level, repeat, sha, head_sha, ratio)
        if done is None:
            net, rec = fold.select(R.MODEL, level, state, patience, limit) if repeat == 0 else \
                fold.fit(R.MODEL, level, repeat, state, ratio, patience, limit)
            PT.write_atomic(dest / f"weights_{fit_name}.pt", net.state_dict())
            P.write_json_atomic(dest / f"fit_{fit_name}.json", rec)
        else:
            rec, net = done[0], fold.network(R.MODEL, repeat)
            net.load_state_dict(done[1], strict=True)
        DS.check_fit(rec, level, repeat, sha, head_sha, ratio)
        DS.check_rosters(rec, fold, level)
        records[f"{name}|{level}"], nets[name, level] = rec, net
    audit = {"cohort": R.COHORT, "model": R.MODEL, "r": r, "f": f, "repeat": repeat, "rate": rate, "tag": name,
             "fingerprint": fold.fingerprint, "transform": space.digest(), "n_val": len(fold.val), "n_train": len(fold.train),
             "evaluated": evaluate, "fits": records, "encoder": [pa["encoder"][0], sha], "pretrain_audit": pa["encoder"],
             "frozen_partner": P.sha(DS.folder_for(Path(root), R.COHORT, R.MODEL, r, f, f"main_B_{repeat}") / "audit.json"),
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
    """(r, f, repeat, rate) in submission order: repeat 0 first (later repeats reuse its learning-rate choice)."""
    return [(r, f, s, rate) for s in range(3) for rate in R.RATES for r in range(3) for f in range(5)]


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
    r, f, repeat, rate = tasks()[a.index]
    CO, F = C.module("cohorts"), C.module("freeze")
    cohort = CO.load(R.COHORT)
    _, space = F.verify(C.ROOT, R.COHORT, cohort)
    if F.is_wide(C.ROOT, R.COHORT, R.MODEL):
        raise ValueError("Unexpected wide setting")
    entry = {"pretrain": R.entry_for(C.ROOT, repeat), "task": [r, f, repeat, rate]}
    out = execute(C.ROOT, OUT_ROOT, cohort, space, r, f, repeat, rate, entry, evaluate=not a.dry)
    print(json.dumps({"task": [r, f, repeat, rate], "fits": sorted(out["fits"]), "seconds": out["seconds"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
