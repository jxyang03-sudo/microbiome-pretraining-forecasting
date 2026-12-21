"""Post hoc exploratory MAE for comparison A (review of the preview results, section 4). Read-only; writes one aggregate file.

Proposed after the internal view of 2026-12-07 and labelled as such. No p value, no q value, not part of the 210/24/72 rows.

For every main-A block whose tasks are all complete (same rule as the preview), each task passes the frozen `stats.load`.
Per patient, the absolute error is averaged over features and target visits exactly as the frozen `recompute` averages the
squared error; the squared version is recomputed here and must equal the frozen value for every patient and fit.
Pairing, seed and repeat averaging and equal patient weights reuse the frozen `Results`, `paired`, `patient_mean` and
`scratch_mean`. Intervals: 2,000 patient-level paired bootstrap draws, relative differences recomputed in every draw with
the Scratch macro MAE of the same cell as denominator. Patient-level values never leave this process.
"""
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_down import units as U
from submission.unified_abc_v1_preview import preview as PV

OUT = Path("benchmarks/unified_abc_v1_mae_posthoc")
SEED = 2026120701
BOOT = 2000
NOTE = ("POST HOC EXPLORATORY, INTERNAL. Proposed after the internal view of 2026-12-07. Descriptive bootstrap intervals only; "
        "no test, no p or q value. Negative: the first arm has the lower patient-macro CLR MAE.")


def errors(path):
    """({tag: {level: {patient: MAE}}}, same for MSE) in the layout of the frozen `downstream.recompute`."""
    a = np.load(path)
    people, owner, truth = [str(p) for p in a["people"]], a["row_person"], a["truth_clr"].astype(float)
    if len(set(people)) != len(people) or not np.all(a["observed"]):
        raise ValueError("Unexpected archive content")
    mae, mse = {}, {}
    for name in a.files:
        if name.startswith("pred|"):
            _, tag, level = name.split("|")
            diff = a[name].astype(float) - truth
            for out, row in ((mae, np.abs(diff).mean(1)), (mse, (diff ** 2).mean(1))):
                out.setdefault(tag, {})[level] = {p: float(row[owner == i].mean()) for i, p in enumerate(people)}
    return mae, mse


def describe(d, scratch, rng):
    ids = sorted(d)
    if ids != sorted(scratch):
        raise ValueError("Scratch covers different patients")
    x, s = np.array([d[p] for p in ids]), np.array([scratch[p] for p in ids])
    idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
    rel = x[idx].mean(1) / s[idx].mean(1)
    return {"n_patients": len(ids), "mean_difference": float(x.mean()),
            "ci95": [float(np.quantile(x[idx].mean(1), q)) for q in (.025, .975)], "scratch_macro": float(s.mean()),
            "relative": float(x.mean() / s.mean()), "relative_ci95": [float(np.quantile(rel, q)) for q in (.025, .975)],
            "share_first_better": float(np.mean(x < 0))}


def main():
    stats, K = C.module("stats"), C.module("core")
    root = C.ROOT
    PV.check_open(root)
    done = PV.completed(root)
    blocks = [b for b in PV.ready(done) if b.kind == "main" and b.comparison == "A"]
    missing = [b for b in PV.blocks() if b.kind == "main" and b.comparison == "A" and b not in blocks]
    if not blocks:
        print("No main-A block is complete.")
        return 0
    jobs, context = U.jobs(), stats.Context(root)
    res = {"mae": stats.Results(), "mse": stats.Results()}
    tasks = sorted({i for b in blocks for i in PV.needs(b)})
    for i in tasks:
        c, m, r, f, s, source = jobs[i]
        kind = U.kind_of(source, s, False)
        audit, mse_frozen, truth = stats.load(context, c, m, r, f, kind)
        mae, mse = errors(DS_path(root, c, m, r, f, kind))
        if mse.keys() != mse_frozen.keys() or any(mse[t].keys() != mse_frozen[t].keys() or mse[t][lv] != mse_frozen[t][lv]
                                                  for t in mse for lv in mse[t]):
            raise ValueError(f"The squared errors differ from the frozen recompute: {c} {m} r{r} f{f} {kind}")
        res["mae"].add(audit, mae, truth, s)
        res["mse"].add(audit, mse, truth, s)
    for x in res.values():
        x.check()
    one, two = K.COMPARISONS["A"]
    out = []
    for b in blocks:
        rows = []
        for n, level in enumerate(stats.LEVELS[b.cohort]):
            for k, (a, z) in enumerate(((one, "Scratch"), (two, "Scratch"), (one, two))):
                row = {"level": level, "first": a, "second": z}
                for metric, r in res.items():
                    rng = np.random.default_rng([SEED, PV.blocks().index(b), n, k])
                    d = stats.paired(r, b.cohort, b.model, stats.tag("A", a), stats.tag("A", z), level)
                    row[metric] = describe(stats.patient_mean(d), stats.scratch_mean(r, b.cohort, b.model, level), rng)
                row["same_direction"] = bool(np.sign(row["mae"]["mean_difference"]) == np.sign(row["mse"]["mean_difference"]))
                rows.append(row)
        out.append({"cohort": b.cohort, "model": b.model, "rows": rows})
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    body = {"note": NOTE, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "script_sha256": code, "seed": SEED, "boot": BOOT,
            "tasks": len(tasks), "blocks": out, "not_complete": [f"{b.cohort} {b.model}" for b in missing]}
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = OUT / f"mae_A_{time.strftime('%Y%m%d_%H%M%S')}.json"
    if path.exists():
        raise ValueError("Output exists")
    path.write_text(json.dumps(body, indent=1), encoding="utf-8")
    print(NOTE, "\n")
    for blk in out:
        print(f"## {blk['cohort']}, {blk['model']}, A\n")
        print("| Level | Contrast | MAE difference (95% CI) | MAE relative (95% CI) | First better (MAE) | MSE relative | Same direction |")
        print("|---:|---|---|---|---:|---:|:---:|")
        for r in blk["rows"]:
            e, q = r["mae"], r["mse"]
            print(f"| {r['level']} | {r['first']} − {r['second']} | {e['mean_difference']:+.4f} [{e['ci95'][0]:+.4f}, {e['ci95'][1]:+.4f}] | "
                  f"{100 * e['relative']:+.2f}% [{100 * e['relative_ci95'][0]:+.2f}%, {100 * e['relative_ci95'][1]:+.2f}%] | "
                  f"{100 * e['share_first_better']:.0f}% | {100 * q['relative']:+.2f}% | {'yes' if r['same_direction'] else 'NO'} |")
        print()
    print("Scratch patient-macro MAE by level:", {f"{b['cohort']} {b['model']}": [round(r['mae']['scratch_macro'], 4)
          for r in b['rows'] if r['second'] == 'Scratch' and r['first'] == one] for b in out})
    print("Not yet complete:", body["not_complete"] or "none")
    print(f"Written {path} (script sha256 {code})")
    return 0


def DS_path(root, c, m, r, f, kind):
    return C.module("downstream").folder_for(root, c, m, r, f, kind) / "predictions.npz"


if __name__ == "__main__":
    sys.exit(main())
