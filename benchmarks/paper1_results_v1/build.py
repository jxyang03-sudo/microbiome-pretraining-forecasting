"""Paper-1 A/B/C tables (with between-model contrasts and BH q-values) and learning-curve aggregates.

Both outputs come from one pass of the validated loaders in load.py. Aggregates only.

Within-model contrasts, per dataset x comparison x model x level (patient-level, same as the formal tables):
  direct contrast (single/cross-sectional minus linked, or P2 minus P1) and each pretraining arm minus Scratch;
  relative = mean difference / mean same-run Scratch; two-sided sign-flip permutation p (20,000) and patient
  bootstrap 95% (2,000) from benchmarks.patient_level_tests_v1.run.contrast.
Between-model contrasts, per dataset x comparison x level: the difference between M2 and TPG in the relative
  direct contrast. Per patient d = (A-B)_M2 / mean Scratch_M2 - (A-B)_TPG / mean Scratch_TPG on identical
  patients; sign-flip p on d; patient bootstrap of the difference of the two ratio-of-means effects.
Multiplicity: Benjamini-Hochberg over every contrast in the output (one family). Duplicate contrast keys and
  non-finite p-values are rejected.
Learning curves: per dataset x model x comparison x level, mean patient CLR MSE of Scratch and both arms with
  patient bootstrap 95%, each arm's change vs Scratch with paired bootstrap 95%, share of patients below Scratch,
  and per-fold labelled training (and MSK validation) patient counts. No History Mean anywhere.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.patient_level_tests_v1 import run as P
from benchmarks.small_sample_stats_v1.run import check_output, publish, read
from . import load as L

MODELS = ("TPG", "M2")      # order kept from the earlier HMP2 tables so that their random draws reproduce
BOOT_CURVES, SEED_CURVES = 2000, 2026112801


def bh(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-value")
    m = len(p)
    order = np.argsort(p, kind="stable")
    q = np.minimum(np.minimum.accumulate((p[order] * m / np.arange(1, m + 1))[::-1])[::-1], 1.0)
    out = np.empty(m)
    out[order] = q
    return out


def between_models(m2, tpg, a, b, rng):
    ids = sorted(m2["Scratch"])
    if set(ids) != set(tpg["Scratch"]):
        raise ValueError("Models were evaluated on different patients")
    get = lambda d, arm: np.array([d[arm][p] for p in ids])  # noqa: E731
    dm, sm = get(m2, a) - get(m2, b), get(m2, "Scratch")
    dt, st = get(tpg, a) - get(tpg, b), get(tpg, "Scratch")
    d = dm / sm.mean() - dt / st.mean()
    observed = dm.mean() / sm.mean() - dt.mean() / st.mean()
    signs = rng.choice((-1.0, 1.0), size=(P.PERMUTATIONS, len(d)))
    p = (1 + np.count_nonzero(np.abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-12)) / (P.PERMUTATIONS + 1)
    idx = rng.integers(0, len(ids), size=(P.BOOT, len(ids)))
    boot = dm[idx].mean(axis=1) / sm[idx].mean(axis=1) - dt[idx].mean(axis=1) / st[idx].mean(axis=1)
    return {"n_patients": len(ids), "relative_M2": float(dm.mean() / sm.mean()),
            "relative_TPG": float(dt.mean() / st.mean()), "relative": float(observed), "perm_p": float(p),
            "boot95_relative": [float(np.quantile(boot, .025)), float(np.quantile(boot, .975))]}


def curve(per_arm, arms, rng):
    ids = sorted(per_arm["Scratch"])
    matrix = np.array([[per_arm[arm][p] for p in ids] for arm in arms])
    boot = matrix[:, rng.integers(0, len(ids), size=(BOOT_CURVES, len(ids)))].mean(axis=2)
    out = {}
    for i, arm in enumerate(arms):
        row = {"mean_mse": float(matrix[i].mean()), "n_patients": len(ids),
               "boot95": [float(np.quantile(boot[i], .025)), float(np.quantile(boot[i], .975))]}
        if i:
            rel = boot[i] / boot[0] - 1
            row.update({"relative_to_scratch": float(matrix[i].mean() / matrix[0].mean() - 1),
                        "relative_boot95": [float(np.quantile(rel, .025)), float(np.quantile(rel, .975))],
                        "share_patients_lower_than_scratch": float(np.mean(matrix[i] < matrix[0]))})
        out[arm] = row
    return out


def span(values):
    if not values:
        return None
    return [int(min(values)), int(max(values))]


def fmt_span(pair):
    return "–" if pair is None else (f"{pair[0]}" if pair[0] == pair[1] else f"{pair[0]}–{pair[1]}")


def tables_markdown(rows, m):
    lines = ["# Paper-1 strict A/B/C: patient-level paired tests (exploratory)", "",
             "Patients averaged over 3 repeats x 3 sampling seeds. relative = mean difference / mean same-run Scratch. "
             "p: two-sided sign-flip permutation (20,000). Between-model rows: difference between M2 and TPG in the "
             f"relative direct contrast on identical patients. q: Benjamini-Hochberg over all {m} contrasts.", ""]
    section = None
    for r in rows:
        head = f"{r['dataset']} · {r['comparison']}"
        if head != section:
            section = head
            lines += ["", f"## {head}", "",
                      "| Model | Level | Contrast | n | Relative | Patients A lower | p | q (BH) | Bootstrap 95% |",
                      "|---|---|---|---:|---:|---:|---:|---:|---|"]
        lo, hi = r["boot95_relative"]
        share = f"{r['share_A_better']:.0%}" if "share_A_better" in r else "–"
        contrast = (f"{r['A']} − {r['B']}" if r["model"] != "M2 − TPG"
                    else f"({r['A']} − {r['B']}): M2 {r['relative_M2']:+.2%} vs TPG {r['relative_TPG']:+.2%}")
        lines.append(f"| {r['model']} | {r['level']} | {contrast} | {r['n_patients']} | {r['relative']:+.2%} | "
                     f"{share} | {r['perm_p']:.4g} | {r['q_bh']:.4g} | [{lo:+.2%}, {hi:+.2%}] |")
    return "\n".join(lines) + "\n"


def curves_markdown(curves):
    lines = ["# Learning-curve aggregates (exploratory)", "",
             "Mean patient CLR MSE (patients averaged over 3 repeats x 3 sampling seeds) with 95% patient bootstrap; "
             "arms also as change vs the same-run Scratch with a 95% paired bootstrap. Descriptive; formal tests and "
             "q-values are in the tables. HMP2 and MSK are on different scales and are plotted separately.", ""]
    for section, levels in curves.items():
        lines += [f"## {section}", "",
                  "| Level | Labelled patients | Arm | Mean MSE | Bootstrap 95% | vs Scratch | 95% | Patients lower |",
                  "|---|---|---|---:|---|---:|---|---:|"]
        for level, row in levels.items():
            label = fmt_span(row["training_patients"])
            for arm, s in row["arms"].items():
                lo, hi = s["boot95"]
                rel = (f"{s['relative_to_scratch']:+.2%} | [{s['relative_boot95'][0]:+.2%}, "
                       f"{s['relative_boot95'][1]:+.2%}] | {s['share_patients_lower_than_scratch']:.0%}"
                       if "relative_to_scratch" in s else "– | – | –")
                lines.append(f"| {level} | {label} | {arm} | {s['mean_mse']:.4f} | [{lo:.4f}, {hi:.4f}] | {rel} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hmp2-formal", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"), required=True)
    ap.add_argument("--hmp2-supplement", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"))
    ap.add_argument("--hmp2-levels", nargs="+", default=list(L.HMP2_LEVELS), choices=L.HMP2_LEVELS)
    ap.add_argument("--msk", type=Path)
    ap.add_argument("--msk-roots", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"))
    ap.add_argument("--between-models", nargs="*", default=["A", "B", "C"], choices=("A", "B", "C"))
    a = ap.parse_args()
    if bool(a.msk) != bool(a.msk_roots):
        ap.error("--msk and --msk-roots go together")
    if not a.hmp2_supplement and set(a.hmp2_levels) & set(L.HMP2_SUPPLEMENT):
        ap.error("Levels 0.5 / 0.75 need --hmp2-supplement")
    check_output(a.output, *a.hmp2_formal, *(a.hmp2_supplement or ()), *(a.msk_roots or ()))
    root_of = lambda pair, model: pair[0 if model == "M2" else 1]  # noqa: E731
    loaded, counts = {}, {}
    for comparison in ("A", "B", "C"):
        for model in MODELS:
            supplement = root_of(a.hmp2_supplement, model) if a.hmp2_supplement else None
            loaded["HMP2", comparison, model], c = L.load_hmp2(root_of(a.hmp2_formal, model), supplement, model,
                                                               comparison, a.hmp2_levels, model == "TPG")
            counts["HMP2", comparison, model] = {lv: (c.get(lv, []), []) for lv in a.hmp2_levels}
    if a.msk_roots:
        from benchmarks.msk_tpg_v1 import run as tpg_msk
        api = tpg_msk.install()
        raw, _, _ = api.D.read_all(a.msk)
        dev, aux = api.D.separate(raw)
        plans = [read(Path(r) / "plan.json") for r in a.msk_roots]
        if plans[0] != plans[1]:
            raise ValueError("MSK plans differ between models")
        cache = {}
        for comparison in ("A", "B", "C"):
            for model in MODELS:
                loaded["MSK", comparison, model], c = L.load_msk(api, (dev, aux, plans[0]),
                                                                 root_of(a.msk_roots, model), model, comparison,
                                                                 L.MSK_SIZES, model == "TPG", cache)
                counts["MSK", comparison, model] = c
    datasets = ["HMP2"] + (["MSK"] if a.msk_roots else [])
    levels_of = {"HMP2": list(a.hmp2_levels), "MSK": list(L.MSK_SIZES)}
    arms_of = {"HMP2": L.HMP2_ARMS, "MSK": L.MSK_ARMS}
    rng = np.random.default_rng(P.SEED + 13)
    rows, seen = [], set()

    def add(row):
        key = (row["dataset"], row["comparison"], row["model"], str(row["level"]), row["A"], row["B"])
        if key in seen:
            raise ValueError(f"Duplicate contrast {key}")
        seen.add(key)
        rows.append(row)

    for dataset in datasets:
        for comparison in ("A", "B", "C"):
            first, second = sorted(arms_of[dataset][comparison])
            for model in MODELS:
                for level in levels_of[dataset]:
                    tab = loaded[dataset, comparison, model][level]
                    for x, y in ((second, first), (first, "Scratch"), (second, "Scratch")):
                        add({"dataset": dataset, "comparison": comparison, "model": model, "level": str(level),
                             "A": x, "B": y, **P.contrast(tab[x], tab[y], tab["Scratch"], rng)})
            if comparison in a.between_models:
                for level in levels_of[dataset]:
                    add({"dataset": dataset, "comparison": comparison, "model": "M2 − TPG", "level": str(level),
                         "A": second, "B": first,
                         **between_models(loaded[dataset, comparison, "M2"][level],
                                          loaded[dataset, comparison, "TPG"][level], second, first, rng)})
    for row, q in zip(rows, bh([r["perm_p"] for r in rows]), strict=True):
        row["q_bh"] = float(q)
    curves, crng = {}, np.random.default_rng(SEED_CURVES)
    for dataset in datasets:
        for model in ("M2", "TPG"):
            for comparison in ("A", "B", "C"):
                arms = ("Scratch", *arms_of[dataset][comparison])
                section = {}
                for level in levels_of[dataset]:
                    train, val = counts[dataset, comparison, model][level]
                    section[str(level)] = {"training_patients": span(train), "validation_patients": span(val),
                                           "arms": curve(loaded[dataset, comparison, model][level], arms, crng)}
                curves[f"{dataset} · {model} · {comparison}"] = section
    summary = {"exploratory": True, "seeds": L.SEEDS, "datasets": datasets, "hmp2_levels": a.hmp2_levels,
               "between_models": a.between_models, "multiplicity": {"method": "Benjamini-Hochberg",
                                                                    "family_size": len(rows)},
               "contrasts": rows}
    extras = {"curves.json": json.dumps({"exploratory": True, "curves": curves}, ensure_ascii=False,
                                        indent=2, allow_nan=False),
              "CURVES.md": curves_markdown(curves)}
    publish(a.output, summary, tables_markdown(rows, len(rows)), extras)


if __name__ == "__main__":
    main()
