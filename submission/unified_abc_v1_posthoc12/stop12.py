"""Pretraining stopping status of every reported arm, and downstream set sizes per fold (Supplementary Methods table).

Read-only: reads audit.json files only (no archive, no encoder, no patient value) and prints one JSON document to standard
output. Run from the project root on the cluster:
    U1_PACKAGE=unified_abc_v1_frozen .venvs/b-global-v1/bin/python -B - < stop12.py > stop12.json

Arms (three training seeds each, both cohorts and models):
  A (benchmarks/unified_abc_v1_p1ctx_a/runs/pretrain): Ah15, As15, Af15;
  B (benchmarks/unified_abc_v1_p1ctx_own/runs/pretrain): P2p, P1h15, P2f, P1f15, P1h05, P1h50;
  C (frozen pretraining, benchmarks/unified_abc_v1_frozen/runs/formal/pretrain, *_main_*_C_*): linked and single, selected at
    a common step (and each arm's own best step).
S of A and B is read from the frozen audit of the same comparison, cohort, model and seed (the new arms reuse its schedule);
an arm counts as continued when its updates exceed 150 S. Checks (any failure stops): identity fields of every audit match
its folder; status is stopped or budget-truncated; the best step is at most the number of updates; the new arms' recorded
frozen schedule (frozen_total_updates or frozen_common_step) equals the frozen audit; every downstream Scratch audit is
evaluated and the three repetitions of a fold set have 45 audits per setting.
"""
import json
from pathlib import Path
import sys

B = Path("benchmarks")
A_ROOT, B_ROOT = B / "unified_abc_v1_p1ctx_a/runs/pretrain", B / "unified_abc_v1_p1ctx_own/runs/pretrain"
FROZEN_PT = B / "unified_abc_v1_frozen/runs/formal/pretrain"
FROZEN_DOWN = B / "unified_abc_v1_frozen/runs/formal/downstream"
COHORTS, MODELS, SEEDS = ("HMP2", "MSK"), ("M2", "TPG"), (0, 1, 2)
ARMS = {"A": ("Ah15", "As15", "Af15"), "B": ("P2p", "P1h15", "P2f", "P1f15", "P1h05", "P1h50")}
ROOTS = {"A": A_ROOT, "B": B_ROOT}
FINAL = ("stopped", "budget-truncated")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def frozen(cohort, model, comp, seed):
    a = read(FROZEN_PT / f"{cohort}_main_{model}_{comp}_{seed}" / "audit.json")
    if (a["comparison"], a["model"], a["repeat"], a["variant"]) != (comp, model, seed, "main") or a["status"] not in FINAL:
        raise ValueError(f"frozen audit {cohort} {model} {comp} {seed}")
    return a


def new_arm(cohort, model, comp, arm, seed):
    a = read(ROOTS[comp] / f"{cohort}_{model}_{comp}_{arm}_{seed}" / "audit.json")
    if (a["cohort"], a["model"], a["comparison"], a["arm"], a["repeat"]) != (cohort, model, comp, arm, seed):
        raise ValueError(f"identity {cohort} {model} {arm} {seed}")
    if a["status"] not in FINAL or not 0 < a["best_step"] <= a["updates"] or a["encoder"][0] != a["best_step"]:
        raise ValueError(f"status or steps {cohort} {model} {arm} {seed}")
    f = frozen(cohort, model, comp, seed)
    if a["frozen_total_updates"] != f["total_updates"] or a["frozen_common_step"] != f["common_step"]:
        raise ValueError(f"frozen schedule {cohort} {model} {arm} {seed}")
    S = f["S"]
    return {"cohort": cohort, "model": model, "comparison": comp, "arm": arm, "seed": seed, "S": S, "status": a["status"],
            "best_step": a["best_step"], "updates": a["updates"], "best_passes": a["best_step"] / S,
            "updates_passes": a["updates"] / S, "continued": a["updates"] > 150 * S, "covered_at": a["covered_at"],
            "supervised_cells": a["supervised_cells"], "baseline_loss": a["baseline_loss"],
            "best_normalised_loss": a["best_normalised_loss"], "parameters": a["parameters"]}


def c_pair(cohort, model, seed):
    f = frozen(cohort, model, "C", seed)
    if f["arms"] != ["linked", "single"] or not 0 < f["common_step"] <= f["total_updates"]:
        raise ValueError(f"C audit {cohort} {model} {seed}")
    S = f["S"]
    rows = []
    for i, arm in enumerate(f["arms"]):
        own_loss, own_step = f["arm_best"][i]
        rows.append({"cohort": cohort, "model": model, "comparison": "C", "arm": arm, "seed": seed, "S": S,
                     "status": f["status"], "extended": f["extended"], "common_step": f["common_step"],
                     "updates": f["total_updates"], "common_passes": f["common_step"] / S,
                     "updates_passes": f["total_updates"] / S, "own_best_step": own_step,
                     "common_minus_own_best": f["common_minus_own_best"][i], "still_improving": f["arm_still_improving"][i],
                     "covered_at": f["covered_at"][i], "supervised_cells": f["supervised_cells"][i],
                     "baseline_loss": f["baseline_losses"][i], "joint_score": f["joint_score"]})
    return rows


def downstream_sizes(cohort, model):
    """Per (repetition, fold): test, validation and available training patients, from the frozen Scratch audits."""
    out = {}
    for r in range(3):
        for f in range(5):
            got = set()
            for s in SEEDS:
                a = read(FROZEN_DOWN / f"{cohort}_{model}_r{r}_f{f}_scratch_{s}" / "audit.json")
                if not a.get("evaluated") or (a["cohort"], a["model"], a["r"], a["f"]) != (cohort, model, r, f):
                    raise ValueError(f"Scratch audit {cohort} {model} {r} {f} {s}")
                got.add((a["n_test"], a["n_val"], a["n_train"]))
            if len(got) != 1:
                raise ValueError("seeds disagree on set sizes")
            out[f"r{r}_f{f}"] = dict(zip(("test", "validation", "training_available"), got.pop()))
    return out


def main():
    rows = []
    for c in COHORTS:
        for m in MODELS:
            for comp, arms in ARMS.items():
                for arm in arms:
                    for s in SEEDS:
                        rows.append(new_arm(c, m, comp, arm, s))
            for s in SEEDS:
                rows.extend(c_pair(c, m, s))
    sizes = {f"{c}_{m}": downstream_sizes(c, m) for c in COHORTS for m in MODELS}
    for c in COHORTS:
        if sizes[f"{c}_M2"] != sizes[f"{c}_TPG"]:
            raise ValueError(f"{c}: fold sizes differ between models")
    if len(rows) != 2 * 2 * (9 * 3 + 6):
        raise ValueError(f"{len(rows)} rows")
    json.dump({"note": "Audit fields only; no patient value. Pretraining stopping status and downstream set sizes.",
               "rows": rows, "downstream_sizes": sizes}, sys.stdout, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
