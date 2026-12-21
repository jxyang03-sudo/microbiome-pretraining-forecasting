"""Read-only inventory. Never call the training entry points or auto-resume logic."""
from pathlib import Path
from itertools import product

import numpy as np
import torch

from .panel import (LEVELS, MODELS, TAGS, MANIFEST_SHA, frozen, require, checked, read, sha,
                    score_archive, make_panel, validate_space, BUILT, CACHE_SHA)
from .summary import KEYS

SOURCES = {
    "Ah15": ("A", "P1", "history", "A.linked", 0),
    "As15": ("A", "P1", "single", "A.single", 1),
    "P1h15": ("B", "P1", "matched", "B.P1", 1),
    "P2p": ("B", "P2", "past", "B.P2", 0),
}


def version(model):
    require(frozen.PACKAGE == "unified_abc_v1_frozen", "Real evaluation requires the released package")
    F = frozen.module("freeze")
    manifest = read(checked(frozen.ROOT / "manifest_HMP2.json", MANIFEST_SHA))
    cohort, space, entry = F.task(frozen.ROOT, "HMP2", model, True)
    C = frozen.module("cohorts")
    require(cohort.params == (C.HMP2_WIDE if model == "TPG" else C.HMP2)
            and entry["wide"] == (model == "TPG") and tuple(cohort.params.levels) == LEVELS
            and len(cohort.eligible()) == 107, "Wrong release or patch width")
    with np.load(checked(BUILT, CACHE_SHA), allow_pickle=False) as z:
        validate_space(space, z["species"].tolist(), cohort.features, manifest["report"]["transform"])
    return cohort, space, entry


def folder(m, a, r, f, s):
    stem = f"HMP2_{m}_r{r}_f{f}_"
    if a == "Scratch":
        return frozen.ROOT / "downstream" / (stem + f"scratch_{s}")
    suffix = "a" if SOURCES[a][0] == "A" else "own"
    return Path(f"benchmarks/unified_abc_v1_p1ctx_{suffix}/runs/downstream") / (stem + f"{a}_{s}")


def load_checked(path, digest, template, encoder=False):
    obj = torch.load(path, weights_only=True, map_location="cpu")
    if encoder:
        require(obj["step"] == digest[0], "Wrong encoder checkpoint")
        obj, digest = obj["state"], digest[1]
    require(frozen.module("pretrain").state_digest(obj) == digest, "Weight digest mismatch")
    require(obj.keys() == template.keys(), "State keys differ")
    for k, v in obj.items():
        require(v.shape == template[k].shape and v.dtype == template[k].dtype
                and torch.isfinite(v).all().item(), "Invalid tensor in stored state")
    return obj


def fields(record, **expected):
    for k, v in expected.items():
        require(record[k] == v, f"Audit mismatch: {k}")


def verify_selection(pa, passes):
    """Replay the original own-best stop decisions, without any model updates."""
    stop = frozen.module("stopping").PairedStop(passes, [pa["baseline_loss"]]*2)
    covered = pa["covered_at"]
    require(isinstance(covered, int) and 0 < covered <= pa["updates"], "Missing target coverage")
    for i in (0, 1):
        stop.cover(i, covered)
    require(pa["trace"] and pa["trace"][-1][0] == pa["updates"], "Incomplete selection trace")
    last = 0
    for step, loss in pa["trace"]:
        require(step == min((last//stop.interval + 1)*stop.interval, stop.cap), "Missing validation point")
        stop.feed(step, [loss]*2)
        last = step
    fields(pa, status=stop.status, best_step=stop.best_step, best_normalised_loss=stop.best)


def verify_encoder(model, arm, s, space, params, template, entry):
    line, task, context, _, i = SOURCES[arm]
    PT, C = frozen.module("pretrain"), frozen.module("cohorts")
    base = folder(model, arm, 0, 0, s).parents[1] / "pretrain" / f"HMP2_{model}_{line}_{arm}_{s}"
    pa = read(base / "audit.json")
    fields(pa, cohort="HMP2", model=model, arm=arm, comparison=line, task=task, context=context,
           repeat=s, transform=space.digest(), patch_width=C.patch_width(params))
    require(pa["status"] in ("stopped", "budget-truncated") and pa["best_step"] == pa["encoder"][0]
            and (task == "P2" or pa["rate"] == .15), "Unexpected pretraining selection")
    source = PT.folder_for(frozen.ROOT, "HMP2", "main", model, line, s) / "audit.json"
    fields(pa["entry"], frozen_entry=entry, frozen_audit=sha(source),
           environment=frozen.module("provenance").environment())
    require(read(base/"entry.json") == pa["entry"], "Pretraining entry mismatch")
    orig = read(source)
    K = frozen.module("core")
    fields(orig, model=model, comparison=line, repeat=s, variant="main", entry=entry, transform=space.digest(),
           arms=list(K.COMPARISONS[line]), sampling_seed=K.SEEDS[s])
    require(orig["status"] in ("stopped", "budget-truncated"), "Unfinished original pretraining task")
    fields(pa, initial_sha256=orig["initial_sha256"][i], panel_sha256=orig["panel"]["sha256"],
           frozen_common_step=orig["common_step"], frozen_total_updates=orig["total_updates"],
           parameters=orig["parameters"])
    verify_selection(pa, orig["S"])
    load_checked(base / "encoder_own.pt", pa["encoder"], template, encoder=True)
    return pa


def archived(dest, audit, fold, space, tag):
    DS = frozen.module("downstream")
    path = checked(dest / "predictions.npz", audit["archive_sha256"])
    require(DS.target_record(path)[0] == audit["targets"], "Archived target digest mismatch")
    enc, rows = fold.test()
    ids = [r["pid"] for r in rows]
    require(ids == sorted(set(ids)), "Unsorted or duplicate test patients")
    with np.load(path, allow_pickle=False) as z:
        require(z["people"].tolist() == ids and z["features"].tolist() == list(space.names)
                and str(z["transform"]) == space.digest(), "Wrong archive axes")
        for key, prefix in (("inp", "history"), ("query", "row")):
            values = np.concatenate([enc[r["pid"]].Z[r[key]] for r in rows])
            expected = space.to_clr(values).astype("f4")
            days = np.concatenate([next(iter(fold.cohort.down[r["pid"]].segments.values()))[0][r[key]] for r in rows])
            who = np.repeat(np.arange(len(ids)), [len(r[key]) for r in rows])
            require(np.array_equal(z[prefix+"_day"], days) and np.array_equal(z[prefix+"_person"], who)
                    and np.array_equal(z["history_clr" if key == "inp" else "truth_clr"], expected),
                    "HMP2 archived labels, dates or histories differ")
        require(np.array_equal(z["row_visit"], np.concatenate([r["query"] for r in rows]))
                and np.array_equal(z["observed"], np.ones_like(expected, dtype=bool)), "Wrong archived query mask")
        require({k for k in z.files if k.startswith("pred|")} == {f"pred|{tag}|{lv}" for lv in LEVELS},
                "Unexpected prediction keys")
        for lv in LEVELS:
            y = z[f"pred|{tag}|{lv}"]
            require(y.shape == expected.shape and np.isfinite(y).all(), "Invalid stored forecasts")
        return enc, rows, z[f"pred|{tag}|8"]


def verify_source(dest, audit, a, m, r, f, s, entry, pa, head):
    require(read(dest/"entry.json") == audit["entry"], "Downstream entry mismatch")
    if a == "Scratch":
        fields(audit, kind=f"scratch_{s}", entry=entry, encoders={})
        return
    line, _, _, fit, i = SOURCES[a]
    partner = frozen.ROOT / "downstream" / f"HMP2_{m}_r{r}_f{f}_main_{line}_{s}" / "audit.json"
    p = read(checked(partner, audit["frozen_partner"]))
    fields(p, cohort="HMP2", model=m, r=r, f=f, repeat=s, evaluated=True, kind=f"main_{line}_{s}",
           transform=audit["transform"], targets=audit["targets"], fingerprint=audit["fingerprint"], entry=entry)
    require(p["encoders"][fit][:3] == ["common", i, pa["frozen_common_step"]]
            and all(p["fits"][f"{fit}|{lv}"]["head_init_sha256"] == head for lv in LEVELS),
            "Wrong frozen partner")
    fields(audit, arm=a, tag=TAGS[a], encoder=pa["encoder"], pretrain_audit=pa["encoder"])
    fields(audit["entry"], task=["HMP2", m, r, f, s, a], pretrain=pa["entry"])


def inventory(contexts):
    """Full CPU validation. Return serializable provenance and original Scratch scores for linear checks."""
    DS, PT = frozen.module("downstream"), frozen.module("pretrain")
    index, scratch, ratios, encoders = {}, {}, {}, {}
    replays = []
    rosters = read(checked(frozen.ROOT/"manifest_HMP2.json", MANIFEST_SHA))["report"]["rosters"]
    for model in MODELS:
        cohort, space, entry = contexts[model]
        for r, f in product(range(3), range(5)):
            fold = DS.Fold(cohort, space, r, f)
            cell = f"{r}{f}"
            require(fold.fingerprint == rosters["fingerprint"][cell]
                    and frozen.module("core").digest(sorted(fold._test)) == rosters["test"][cell],
                    "Frozen fold mismatch")
            for s in range(3):
                net = fold.network(model, s)
                head = PT.state_digest(net.heads.state_dict())
                blank = PT.state_digest(net.encoder.state_dict())
                for a, tag in TAGS.items():
                    dest = folder(model, a, r, f, s)
                    audit = read(dest / "audit.json")
                    fields(audit, cohort="HMP2", model=model, r=r, f=f, repeat=s, evaluated=True,
                           transform=space.digest(), fingerprint=fold.fingerprint, n_test=len(fold._test),
                           n_train=len(fold.train), n_val=len(fold.val), targets=rosters["targets"][cell])
                    require(set(audit["fits"]) == {f"{tag}|{lv}" for lv in LEVELS}, "Wrong fit set")
                    for prefix, ext in (("weights","pt"), ("fit","json")):
                        require({v.name for v in dest.glob(f"{prefix}_*.{ext}")} ==
                                {f"{prefix}_{tag}_{lv}.{ext}" for lv in LEVELS}, "Unexpected fit files")
                    if a != "Scratch" and (model, a, s) not in encoders:
                        encoders[model, a, s] = verify_encoder(model, a, s, space, cohort.params,
                                                               net.encoder.state_dict(), entry)
                    pa = encoders.get((model, a, s))
                    verify_source(dest, audit, a, model, r, f, s, entry, pa, head)
                    original, rows, expected = archived(dest, audit, fold, space, tag)
                    if a == "Scratch":
                        scratch[model, r, f, s] = DS.recompute(dest / "predictions.npz")[tag]
                    for lv in LEVELS:
                        name = f"{tag}_{lv}"
                        rec = read(dest / f"fit_{name}.json")
                        require(rec == audit["fits"][f"{tag}|{lv}"], "Fit and task audit differ")
                        key = (model, a, lv, r, f)
                        DS.check_fit(rec, lv, s, blank if pa is None else pa["encoder"][1], head, ratios.get(key))
                        DS.check_rosters(rec, fold, lv)
                        fields(rec, roster_sha256=rosters["fits"][cell][str(lv)],
                               validation_sha256=rosters["fits"][cell]["validation"])
                        if s == 0:
                            ratios[key] = rec["encoder_lr_ratio"]
                        path = dest / f"weights_{name}.pt"
                        state = load_checked(path, rec["final_sha256"], net.state_dict())
                        net.load_state_dict(state, strict=True)
                        token = key_string((*key, s))
                        require(token not in index, "Duplicate fit")
                        index[token] = dict(state=rec["final_sha256"], audit=sha(dest/"audit.json"),
                                            file=sha(path), fit=sha(dest / f"fit_{name}.json"))
                        if (r, f, s, lv) == (0, 0, 0, 8):
                            pred = DS.predict(net, rows[:1], original)[0]
                            got = space.to_clr(pred).astype("f4")
                            require(got.shape == expected[:len(pred)].shape and len(pred) == len(rows[0]["query"])
                                    and np.allclose(got, expected[:len(pred)], rtol=1e-5, atol=1e-5),
                                    "HMP2 neural replay mismatch")
                            replays.append([model, a])
    require(set(index) == {key_string(k) for k in KEYS} and len(replays) == 10, "Incomplete inventory")
    return {"weights": index, "hmp2_replays": replays}, scratch


def key_string(key):
    return "|".join(map(str, key))


def verify_inventory(index):
    require(set(index) == {key_string(k) for k in KEYS}, "Inventory is incomplete")
    for key in KEYS:
        m, a, lv, r, f, s = key
        src, rec = folder(m, a, r, f, s), index[key_string(key)]
        if lv == LEVELS[0]:
            checked(src / "audit.json", rec["audit"])
        name = f"{TAGS[a]}_{lv}"
        checked(src / f"fit_{name}.json", rec["fit"])
        checked(src / f"weights_{name}.pt", rec["file"])


def evaluate(contexts, index, report, dest):
    DS = frozen.module("downstream")
    verify_inventory(index)
    scores = {}
    for m in MODELS:
        cohort, space, _ = contexts[m]
        with np.load(checked(BUILT, CACHE_SHA), allow_pickle=False) as z:
            panel = make_panel(z, cohort.params, space, report)
        if m == MODELS[0]:
            base = panel
        else:
            require(base.people == panel.people and base.features == panel.features
                    and all(np.array_equal(x, y) for x, y in zip(base.days+base.truth, panel.days+panel.truth, strict=True)),
                    "Unpaired external data")
        net = DS.Fold(cohort, space, 0, 0).network(m, 0)
        for key in KEYS:
            model, a, lv, r, f, s = key
            if m != model:
                continue
            token, src = key_string(key), folder(m, a, r, f, s)
            rec = index[token]
            checked(src/"audit.json", rec["audit"])
            state = load_checked(src/f"weights_{TAGS[a]}_{lv}.pt", rec["state"], net.state_dict())
            net.load_state_dict(state, strict=True)
            forecasts = DS.predict(net, panel.rows, panel.inputs)
            scores[key] = score_archive(dest/(token.replace("|", "_")+".npz"), panel, space, forecasts)
    return base, scores
