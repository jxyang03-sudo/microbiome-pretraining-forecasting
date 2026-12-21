"""Feasibility check of the P1 mask-rate supplement of comparison B (MSK, M2), as specified
in the review of the P1 mask-rate supplement. Read-only: frozen inputs, the frozen transformation and the three archived pretraining audits.
No training; no downstream model, prediction or error is read (the frozen loader reads the cohort inputs, downstream
included, only to verify their digest). Aggregates only.

For the rates RATES (the planned training rates), masks are nested around the frozen 15% mask of every target: the lower
rate draws its columns from the 15% set, the higher rate adds columns from its complement (independent stream SEED_NEST).
DESCRIPTIVE rates (30%, 80%; never trained in the first round) are built the same way from the 15% mask, each with its own
fixed stream key: each contains the 15% mask, but they are not nested with 50% or with each other. Every rate has a fixed key
(KEYS), so adding a descriptive rate leaves the masks of RATES unchanged. Column counts follow the frozen rule
min(W - 1, max(2, round(W * rate))). The two panel masks of a target differ at 15% but may coincide at 5%; they are kept
as they are.

Per target visit of P1 (the target visit with the masked columns, plus the other visits of the same segment):
  k                   masked columns;
  masked_detected     share of masked columns detected at the target (composed abundance > 0);
  visible_detected    detected features among the visible columns of the target (summaries add the share with none);
  recoverable         among masked columns detected at the target, the share detected in at least one other visit of the
                      segment (undefined when no masked column is detected);
  offset              |sum of the visible CLR values| / (W - k): the CLR shift that would centre the visible values of the
                      target (input-only control), in CLR units.
Populations: the frozen validation panel (person-equal weights, as the frozen panel loss) and the training targets of each
seed up to its common checkpoint (example-equal), rebuilt from the frozen plan and checked against the archived supervision
digests.

Training-free references on the validation panel, per rate, in the standardised CLR space of the frozen loss:
  training_mean  predicts the training mean (frozen);
  zero_sum       splits the masked CLR total evenly (frozen);
  mean_total     training mean plus an even share of the gap between the masked CLR total and the masked training means;
  mean_total_sd  descriptive only: the same gap shared in proportion to the squared frozen SDs (the smallest correction in
                 the standardised space that meets the total).
At 15% the first two must equal the archived `training_free` values. Only mean_total at 15% enters the gate.

Screening gate, fixed before any mean_total value was computed: per seed,
  ratio = (training_mean - mean_total) / (training_mean - P1 at the common checkpoint),
defined only when P1 < training_mean. The input-only control is considered only if at least GATE_SEEDS of the three seeds
reach GATE. Reaching it means a simple reference reproduces much of the reconstruction gain; it does not show that the network
uses the same shortcut.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_detection import decompose as D

OUT = Path("benchmarks/unified_abc_v1_p1mask/feasibility.json")
COHORT, MODEL, COMPARISON = "MSK", "M2", "B"
RATES = (0.05, 0.15, 0.50)
DESCRIPTIVE = (0.30, 0.80)
ALL = tuple(sorted(RATES + DESCRIPTIVE))
KEYS = {0.05: 0, 0.15: 1, 0.50: 2, 0.30: 3, 0.80: 4}      # fixed stream keys: 0-2 are those of the reviewed version
REFERENCE = 0.15
SEED_NEST = 2026120707
GATE, GATE_SEEDS = 0.70, 2
QUANTILES = (0.1, 0.5, 0.9)
NOTE = ("POST HOC EXPLORATORY, INTERNAL. Feasibility of the P1 mask-rate supplement, specified after the internal view of "
        "2026-12-07. Pretraining inputs and archived pretraining validation losses only; no downstream result is read.")


# ------------------------------------------------------------------ masks
def count(width, rate):
    K = C.module("core")
    return min(width - 1, max(2, K.rnd(width * rate)))


def nested(cols, width, key):
    """{rate: sorted columns} around the frozen reference columns; key: integers naming the target."""
    cols = np.sort(np.asarray(cols, int))
    if len(cols) != count(width, REFERENCE) or len(set(cols.tolist())) != len(cols):
        raise ValueError("The reference mask does not follow the frozen rule")
    rest = np.setdiff1d(np.arange(width), cols)
    out = {}
    for rate in ALL:
        k, rng = count(width, rate), np.random.default_rng([SEED_NEST, *key, KEYS[rate]])
        if k == len(cols):
            out[rate] = cols
        elif k < len(cols):
            out[rate] = np.sort(rng.choice(cols, k, replace=False))
        else:
            out[rate] = np.sort(np.concatenate([cols, rng.choice(rest, k - len(cols), replace=False)]))
    return out


# ------------------------------------------------------------------ per target
def describe(detected, clr, others, cols):
    """detected, clr: target row [W]; others: detected rows [n, W] of the other visits of the segment."""
    W, mask = len(clr), np.zeros(len(clr), bool)
    mask[cols] = True
    hit = detected & mask
    seen = others.any(0) if len(others) else np.zeros(W, bool)
    return {"k": int(mask.sum()), "masked_detected": float(hit.sum() / mask.sum()),
            "visible_detected": int((detected & ~mask).sum()),
            "recoverable": float((hit & seen).sum() / hit.sum()) if hit.any() else np.nan,
            "offset": float(abs(clr[~mask].sum()) / (~mask).sum())}


def references(z, cols, space):
    """Squared errors (mean over masked cells) of the training-free references on one target; z standardised."""
    z = np.asarray(z, float)
    mask = np.zeros(len(z), bool)
    mask[cols] = True
    clr, k = space.to_clr(z), int(mask.sum())
    total = -clr[~mask].sum()
    even = (np.full(k, total / k) - space.mean[mask]) / space.sd[mask]
    gap, sd = total - space.mean[mask].sum(), space.sd[mask]
    shift, scaled = gap / k / sd, gap * sd / (sd ** 2).sum()
    return {"training_mean": float((z[mask] ** 2).mean()), "zero_sum": float(((even - z[mask]) ** 2).mean()),
            "mean_total": float(((shift - z[mask]) ** 2).mean()), "mean_total_sd": float(((scaled - z[mask]) ** 2).mean())}


def segments(cohort, space, sids):
    """{segment id: (detected [n, W], clr [n, W])} in the model feature space."""
    out = {}
    for p in cohort.pool.values():
        for s, (_, x) in p.segments.items():
            if s in sids:
                y = space.compose(x)
                out[s] = y > 0, space.clr(y)
    return out


def summary(rows, weights=None):
    """rows: [describe()] -> means and quantiles (weighted if weights are given)."""
    K = C.module("core")
    w = np.ones(len(rows)) if weights is None else np.asarray(weights, float)
    out = {"targets": len(rows)}
    vis = np.array([r["visible_detected"] for r in rows], float)
    out["no_visible_detected"] = float(np.sum((vis == 0) * w) / np.sum(w))
    for key in ("k", "masked_detected", "visible_detected", "recoverable", "offset"):
        v = np.array([r[key] for r in rows], float)
        ok = np.isfinite(v)
        out[key] = {"mean": float(np.sum(v[ok] * w[ok]) / np.sum(w[ok])) if ok.any() else None,
                    **{f"q{int(q * 100)}": K.weighted_quantile(v[ok], w[ok], q) if ok.any() else None for q in QUANTILES},
                    "min": float(v[ok].min()) if ok.any() else None, "max": float(v[ok].max()) if ok.any() else None}
        if key == "recoverable":
            out[key]["undefined"] = int((~ok).sum())
    return out


# ------------------------------------------------------------------ populations
def plan_rows(plan, step):
    """Rows (person, segment, target, cut, columns) of one B step: the random draws of the frozen Plan.step, without batches."""
    K = C.module("core")
    number, b = divmod(step - 1, plan.S)
    first = plan._pass(number)[0][b]
    rng = np.random.default_rng([plan.seed, plan.index, 1000003, step])
    rows = []
    for k, _ in first:
        keys = sorted(plan.cand[k])
        sid, j = keys[int(rng.integers(len(keys)))]
        cuts = plan.cand[k][sid, j]
        rows.append((k, sid, j, cuts[int(rng.integers(len(cuts)))], K.mask_columns(plan.width, rng)))
    return rows


def training(plan, audit, seg, width, seed_index):
    """Rows up to the common checkpoint, checked against the archived supervision digests and target coverage."""
    K = C.module("core")
    stream, visits, out = K.digest([]), set(), {r: [] for r in ALL}
    for step in range(1, audit["total_updates"] + 1):
        rows = plan_rows(plan, step)
        stream = K.digest([stream, [[k, s, int(j), int(c), cols.tolist()] for k, s, j, c, cols in rows]])
        visits.update((s, j) for _, s, j, _, _ in rows)
        if step > audit["common_step"]:
            continue
        for pos, (_, s, j, _, cols) in enumerate(rows):
            det, clr = seg[s]
            others = np.delete(det, j, axis=0)
            for rate, c in nested(cols, width, [1, seed_index, step, pos]).items():
                out[rate].append(describe(det[j], clr[j], others, c))
    if audit["supervision_sha256"] != [stream, stream]:
        raise ValueError("The rebuilt training targets differ from the archived supervision")
    if audit["target_visit_coverage"][0] != len(visits):
        raise ValueError("The rebuilt target visits differ from the archive")
    return {str(r): summary(v) for r, v in out.items()}


def panel_part(panel, cohort, space, seg, width):
    rows = {r: [] for r in ALL}
    refs = {r: [] for r in ALL}
    for n, ((e, ex), (k, s, i, _, cols)) in enumerate(zip(panel.items[1], panel.audit, strict=True)):
        if not np.array_equal(np.flatnonzero(ex["target_mask"][i]), cols):
            raise ValueError("The panel mask differs from its audit")
        det, clr = seg[s]
        others = np.delete(det, i, axis=0)
        for rate, c in nested(cols, width, [0, n]).items():
            rows[rate].append(describe(det[i], clr[i], others, c))
            refs[rate].append(references(e.Z[i].astype(float), c, space))
    w = panel.weights
    out = {}
    for r in ALL:
        out[str(r)] = {"inputs": summary(rows[r], w),
                       "references": {key: float(sum(x[key] * v for x, v in zip(refs[r], w, strict=True)))
                                      for key in ("training_mean", "zero_sum", "mean_total", "mean_total_sd")}}
    return out


def gate(audits, ref):
    """Per-seed screening ratio at the reference rate; see the module docstring."""
    seeds = []
    for r in sorted(audits):
        a = audits[r]
        row = [t for t in a["trace"] if t[0] == a["common_step"]]
        if len(row) != 1:
            raise ValueError("The common checkpoint is missing from the trace")
        p1 = row[0][2] * a["baseline_losses"][1]
        tm, mt = ref["training_mean"], ref["mean_total"]
        ratio = (tm - mt) / (tm - p1) if p1 < tm else None
        seeds.append({"repeat": r, "common_step": a["common_step"], "p1": p1, "ratio": ratio,
                      "reached": ratio is not None and ratio >= GATE})
    return {"threshold": GATE, "seeds_needed": GATE_SEEDS, "by_seed": seeds,
            "met": sum(s["reached"] for s in seeds) >= GATE_SEEDS}


def check_audit(a, space, panel):
    K = C.module("core")
    want = {"comparison": COMPARISON, "model": MODEL, "variant": "main", "arms": ["P2", "P1"], "transform": space.digest()}
    bad = [key for key, v in want.items() if a.get(key) != v]
    if bad or a["status"] not in ("stopped", "budget-truncated"):
        raise ValueError(f"The audit is foreign or not final: {bad or a['status']}")
    if a["panel"]["sha256"] != K.digest(panel.audit):
        raise ValueError("The rebuilt validation panel differs from the archive")


def feasibility(cohort, space, enc, audits):
    """audits: {repeat: archived pretraining audit}."""
    K, tasks = C.module("core"), C.module("tasks")
    train, val = C.module("pretrain").people_for(cohort, "main")
    panel = tasks.Panel(COMPARISON, cohort, enc, val)
    width = space.width
    for a in audits.values():
        check_audit(a, space, panel)
    plans = {r: tasks.Plan(COMPARISON, cohort, enc, train, K.SEEDS[r]) for r in sorted(audits)}
    sids = {s for _, s, *_ in panel.audit} | {s for p in plans.values() for c in p.cand.values() for s, _ in c}
    seg = segments(cohort, space, sids)
    pan = panel_part(panel, cohort, space, seg, width)
    ref = pan[str(REFERENCE)]["references"]
    for a in audits.values():
        tf = a["training_free"][1]
        if not all(np.isclose(tf[key], ref[key], rtol=1e-9, atol=0) for key in ("training_mean", "zero_sum")):
            raise ValueError("The recomputed frozen references differ from the archive")
    out = {"note": NOTE, "cohort": COHORT, "model": MODEL, "width": width, "rates": list(RATES), "descriptive": list(DESCRIPTIVE),
           "counts": {str(r): count(width, r) for r in ALL}, "nest_seed": SEED_NEST, "keys": {str(r): KEYS[r] for r in ALL},
           "panel": {"people": panel.people, "targets": panel.targets, "masks_per_target": len(panel.items[1]) // panel.targets,
                     "rates": pan},
           "training": {str(r): training(plans[r], audits[r], seg, width, r) for r in sorted(audits)},
           "gate": gate(audits, ref)}
    return json.loads(json.dumps(out, allow_nan=False))


# ------------------------------------------------------------------ the run
def run(root, out):
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    if out.exists():
        raise FileExistsError(out)
    CO, F, PT = C.module("cohorts"), C.module("freeze"), C.module("pretrain")
    cohort = CO.load(COHORT)
    _, space = F.verify(root, COHORT, cohort)
    if F.is_wide(root, COHORT, MODEL):
        raise ValueError("Unexpected wide setting")
    audits = {r: C.read(PT.folder_for(root, COHORT, "main", MODEL, COMPARISON, r) / "audit.json") for r in range(3)}
    for r, a in audits.items():
        if a["repeat"] != r or a["entry"] != json.loads(json.dumps(F.formal_entry(root, COHORT, MODEL))):
            raise ValueError("The audit belongs to another task")
    summary_ = feasibility(cohort, space, F.encode_pool(cohort, space), audits)
    data = json.dumps(summary_, indent=1).encode("utf-8")
    D.publish(out, data)
    print(out, D.sha(data))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    run(C.ROOT, OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
