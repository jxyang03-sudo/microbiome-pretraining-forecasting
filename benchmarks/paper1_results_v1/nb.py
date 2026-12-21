"""Nadeau-Bengio corrected resampled t-test for the paper-1 contrasts (HMP2; aggregates only).

Unit = outer fold (3 repeats x 5 folds = 15). For each fold, each arm's mean CLR MSE over the fold's test
patients is averaged over the 3 sampling seeds; the fold statistic is the relative contrast
(mean A - mean B) / mean same-run Scratch (between models: the M2 minus TPG difference of that statistic).
Corrected variance (Nadeau & Bengio): (1/J + n_test/n_train) * s^2 with J = 15 and n_test/n_train = 1/4 for
5-fold outer cross-validation; t with J - 1 degrees of freedom, two-sided p.
"""
import argparse
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.small_sample_stats_v1.run import check_output, publish
from . import load as L

RATIO = 1 / 4


def _betacf(a, b, x, iters=300, eps=1e-15):
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, iters + 1):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1) < eps:
            break
    return h


def betainc(a, b, x):
    """Regularized incomplete beta I_x(a, b) (continued fraction)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x))
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1 - front * _betacf(b, a, 1 - x) / b


def t_two_sided(t, df):
    return betainc(df / 2, 0.5, df / (df + t * t))


def nb_test(values):
    v = np.asarray(values, dtype=float)
    j = len(v)
    mean, s2 = float(v.mean()), float(v.var(ddof=1))
    se = math.sqrt((1 / j + RATIO) * s2)
    t = mean / se if se > 0 else math.inf
    return {"folds": j, "mean_relative": mean, "sd": math.sqrt(s2), "t": t,
            "p_nb": t_two_sided(t, j - 1) if math.isfinite(t) else 0.0, "favourable_folds": int(np.sum(v < 0))}


def fold_stats(raw, fold_of, arms):
    """{(r, f): {arm: fold mean MSE averaged over seeds}}"""
    acc = defaultdict(lambda: defaultdict(list))
    for arm in arms:
        for pid, keys in raw[arm].items():
            for (r, seed), v in keys.items():
                acc[r, fold_of[pid, r]][arm, seed].append(v)
    out = {fold: {arm: float(np.mean([np.mean(cells[arm, s]) for s in L.SEEDS])) for arm in arms}
           for fold, cells in acc.items()}
    if len(out) != 15:
        raise ValueError("Expected 15 outer folds")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--hmp2-formal", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"), required=True)
    ap.add_argument("--hmp2-supplement", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"))
    ap.add_argument("--hmp2-levels", nargs="+", default=list(L.HMP2_LEVELS), choices=L.HMP2_LEVELS)
    ap.add_argument("--msk", type=Path)
    ap.add_argument("--msk-roots", type=Path, nargs=2, metavar=("M2_ROOT", "TPG_ROOT"))
    ap.add_argument("--msk-models", nargs="+", default=["M2", "TPG"], choices=("M2", "TPG"),
                    help="MSK models to include (between-model rows need both)")
    a = ap.parse_args()
    if bool(a.msk) != bool(a.msk_roots):
        ap.error("--msk and --msk-roots go together")
    check_output(a.output, *a.hmp2_formal, *(a.hmp2_supplement or ()), *(a.msk_roots or ()))
    rows = hmp2_rows(a)
    if a.msk_roots:
        rows += msk_rows(a)
    lines = ["# Nadeau–Bengio corrected resampled t-test", "",
             "Unit: 15 outer folds (seed-averaged fold means). Corrected variance (1/J + 1/4) s^2, df = 14, two-sided.",
             "", "| Dataset | Comparison | Model | Level | Contrast | Mean relative (folds) | Favourable folds | t | p (NB) |",
             "|---|---|---|---|---|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['dataset']} | {r['comparison']} | {r['model']} | {r['level']} | {r['A']} − {r['B']} | "
                     f"{r['mean_relative']:+.2%} | {r['favourable_folds']}/15 | {r['t']:.2f} | {r['p_nb']:.4g} |")
    publish(a.output, {"exploratory": True, "method": "Nadeau-Bengio", "ratio_test_train": RATIO, "rows": rows},
            "\n".join(lines) + "\n")


def contrast_rows(dataset, comparison, level, per_model, first, second):
    rows = []
    for model, stats in per_model.items():
        for x, y in ((second, first), (first, "Scratch"), (second, "Scratch")):
            vals = [(s[x] - s[y]) / s["Scratch"] for s in stats.values()]
            rows.append({"dataset": dataset, "comparison": comparison, "model": model, "level": str(level),
                         "A": x, "B": y, **nb_test(vals)})
    if set(per_model) == {"M2", "TPG"}:
        m2, tpg = per_model["M2"], per_model["TPG"]
        vals = [(m2[f][second] - m2[f][first]) / m2[f]["Scratch"]
                - (tpg[f][second] - tpg[f][first]) / tpg[f]["Scratch"] for f in sorted(m2)]
        rows.append({"dataset": dataset, "comparison": comparison, "model": "M2 − TPG", "level": str(level),
                     "A": second, "B": first, **nb_test(vals)})
    return rows


def msk_rows(a):
    from benchmarks.msk_tpg_v1 import run as tpg_msk
    from benchmarks.small_sample_stats_v1.run import read
    api = tpg_msk.install()
    raw_data, _, _ = api.D.read_all(a.msk)
    dev, aux = api.D.separate(raw_data)
    plan = read(Path(a.msk_roots[0]) / "plan.json")
    rows, cache = [], {}
    for comparison in ("A", "B", "C"):
        first, second = sorted(L.MSK_ARMS[comparison])
        arms = ("Scratch", first, second)
        loaded = {}
        for model in a.msk_models:
            root = a.msk_roots[0 if model == "M2" else 1]
            _, _, raws, fold_of = L.load_msk(api, (dev, aux, plan), root, model, comparison, L.MSK_SIZES,
                                             model == "TPG", cache, raw=True)
            loaded[model] = (raws, fold_of)
        for n in L.MSK_SIZES:
            per_model = {m: fold_stats(raws[n], fold_of, arms) for m, (raws, fold_of) in loaded.items()}
            rows += contrast_rows("MSK", comparison, n, per_model, first, second)
    return rows


def hmp2_rows(a):
    rows = []
    for comparison in ("A", "B", "C"):
        first, second = sorted(L.HMP2_ARMS[comparison])
        arms = ("Scratch", first, second)
        loaded = {}
        for model in ("TPG", "M2"):
            k = 0 if model == "M2" else 1
            supp = a.hmp2_supplement[k] if a.hmp2_supplement else None
            _, _, raw, fold_of = L.load_hmp2(a.hmp2_formal[k], supp, model, comparison, a.hmp2_levels,
                                             model == "TPG", raw=True)
            loaded[model] = (raw, fold_of)
        for level in a.hmp2_levels:
            per_model = {m: fold_stats({arm: raw[level, arm] for arm in arms}, fold_of, arms)
                         for m, (raw, fold_of) in loaded.items()}
            rows += contrast_rows("HMP2", comparison, level, per_model, first, second)
    return rows


if __name__ == "__main__":
    main()
