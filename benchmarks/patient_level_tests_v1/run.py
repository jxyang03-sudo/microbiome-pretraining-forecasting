"""Patient-level paired tests for completed forecasting runs (exploratory, read-only).

Each test patient appears once per repeat. For a contrast A - B, the per-patient CLR MSE difference is averaged over the
repeats in which the patient was tested, giving one paired difference per patient. Reported: the mean difference, the
relative effect (mean difference / mean Scratch MSE of the same patients), the share of patients with A better, a
two-sided sign-flip permutation p value for the mean difference, and a patient bootstrap 95% interval of the relative
effect. Inference is conditional on the trained models (it ignores training-set variability). Only aggregates are
written.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.small_sample_stats_v1.run import check_output, load, publish

B = Path("benchmarks")
FAMILIES = {
    "v1": [B / "hmp2_pretrain_v1/runs/full_v1"],
    "v1_models": [B / "hmp2_pretrain_v1_models/runs/full_v1"],
    "batch2": [B / "hmp2_pretrain_v1_batch2/runs/full_v1"],
    # M3+id and E-shuf-P2 runs use another result layout and reuse the kind name M3; they are not merged here.
    "v2": [B / "hmp2_extpretrain_v2/runs/full_v2", B / "hmp2_extpretrain_v2_more/runs/full_v1"],
    "labels10": [B / "label_efficiency_v1/runs/labels10_v1"],
    "cohort30": [B / "label_efficiency_v1/runs/cohort_v1/30"],
}
EXT_P1, EXT_P2 = ("E-all-P1", "E-adult-P1"), ("E-all-P2", "E-adult-P2")
PERMUTATIONS, BOOT, SEED = 20000, 2000, 2026112800


def merged_family(roots):
    """Merge fold rows of runs that share splits; patients must agree, duplicate tags keep the first source."""
    merged = {}
    for root in roots:
        if not root.exists():
            continue
        for key, row in load(root).items():
            target = merged.setdefault(key, {})
            for tag, scores in row["forecast"].items():
                if tag in target:
                    if set(target[tag]) != set(scores):
                        raise ValueError(f"{tag}: patient sets differ across merged sources")
                    continue
                target[tag] = scores
    return merged


def per_patient(merged, tag):
    sums, counts = defaultdict(float), defaultdict(int)
    for row in merged.values():
        for pid, value in row.get(tag, {}).items():
            sums[pid] += float(value[0])
            counts[pid] += 1
    return {p: sums[p] / counts[p] for p in sums}, counts


def mean_of(merged, tags):
    parts = [per_patient(merged, t)[0] for t in tags]
    ids = set.intersection(*(set(p) for p in parts))
    return {p: float(np.mean([part[p] for part in parts])) for p in ids}


def contrast(a, b, scratch, rng):
    ids = sorted(set(a) & set(b) & set(scratch))
    d = np.asarray([a[p] - b[p] for p in ids])
    s = np.asarray([scratch[p] for p in ids])
    observed = d.mean()
    signs = rng.choice((-1.0, 1.0), size=(PERMUTATIONS, len(d)))
    p = (1 + np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(observed) - 1e-12)) / (PERMUTATIONS + 1)
    idx = rng.integers(0, len(d), size=(BOOT, len(d)))
    rel = d[idx].mean(axis=1) / s[idx].mean(axis=1)
    return {"n_patients": len(ids), "mean_d_mse": float(observed), "relative": float(observed / s.mean()),
            "share_A_better": float(np.mean(d < 0)), "perm_p": float(p),
            "boot95_relative": [float(np.quantile(rel, .025)), float(np.quantile(rel, .975))]}


def family_tests(merged, rng):
    tags = {t for row in merged.values() for t in row}
    out = []
    for model, frac in sorted({(t.split("|")[0], t.split("|")[2]) for t in tags if t.count("|") == 2}):
        have = {t.split("|")[1] for t in tags if t.count("|") == 2 and t.split("|")[0] == model
                and t.split("|")[2] == frac}
        if "Scratch" not in have:
            continue
        get = lambda g: per_patient(merged, f"{model}|{g}|{frac}")[0]  # noqa: E731
        scratch = get("Scratch")
        specs = [(g, "Scratch", get(g), scratch) for g in sorted(have - {"Scratch"})]
        for a, b in (("E-all-P1", "E-shuf-P1"), ("E-all-P2", "E-shuf-P2")):
            if {a, b} <= have:
                specs.append((a, b, get(a), get(b)))
        ext = [g for g in EXT_P1 + EXT_P2 if g in have]
        if len(ext) == 4:
            full = lambda gs: mean_of(merged, [f"{model}|{g}|{frac}" for g in gs])  # noqa: E731
            specs.append(("P2 mean", "P1 mean", full(EXT_P2), full(EXT_P1)))
            specs.append(("External mean", "Scratch", full(ext), scratch))
            if {"I-P1", "I-P2"} <= have:
                specs.append(("External mean", "In-cohort mean", full(ext), full(["I-P1", "I-P2"])))
        if "HistoryMean" in {t for t in tags if "|" not in t}:
            hm = per_patient(merged, "HistoryMean")[0]
            specs.append(("Scratch", "HistoryMean", scratch, hm))
        for a_name, b_name, a, b in specs:
            out.append({"model": model, "fraction": frac, "A": a_name, "B": b_name, **contrast(a, b, scratch, rng)})
    return out


def markdown(results):
    lines = ["# Patient-level paired tests (exploratory)", "",
             "Per-patient CLR MSE differences averaged over repeats; relative = mean difference / mean Scratch MSE. "
             "p: two-sided sign-flip permutation (20,000). Conditional on the trained models; no multiplicity "
             "correction.", ""]
    for family, rows in results.items():
        lines += [f"## {family}", "", "| Model | Labels | A − B | n | Relative | Patients A better | p | Bootstrap 95% |",
                  "|---|---|---|---:|---:|---:|---:|---|"]
        for r in rows:
            lo, hi = r["boot95_relative"]
            lines.append(f"| {r['model']} | {r['fraction']} | {r['A']} − {r['B']} | {r['n_patients']} | "
                         f"{r['relative']:+.2%} | {r['share_A_better']:.0%} | {r['perm_p']:.4g} | "
                         f"[{lo:+.2%}, {hi:+.2%}] |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    roots = [r for rs in FAMILIES.values() for r in rs if r.exists()]
    check_output(args.output, *roots)
    rng = np.random.default_rng(SEED)
    results = {family: family_tests(merged_family(rs), rng) for family, rs in FAMILIES.items()
               if any(r.exists() for r in rs)}
    publish(args.output, {"exploratory": True, "seed": SEED, "permutations": PERMUTATIONS, "bootstrap": BOOT,
                          "families": results}, markdown(results))


if __name__ == "__main__":
    main()
