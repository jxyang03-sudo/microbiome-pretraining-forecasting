"""Tables of a complete run. Pretraining and completeness checks precede any comparison. Aggregates only."""
from collections import defaultdict
import json

import numpy as np

from benchmarks.small_sample_stats_v1.run import check_output, publish
from . import core as K, models as M, pretrain as PT, stats


def pretraining(context):
    rows = []
    for cohort in stats.COHORTS:
        for variant in PT.VARIANTS if cohort == "HMP2" else ("main",):
            for model in M.MODELS:
                for c in K.COMPARISONS if variant == "main" else "AB":
                    for s in range(3):
                        a = context.pretraining(cohort, variant, model, c, s)
                        rows.append({"cohort": cohort, **{k: v for k, v in a.items() if k != "entry"}})
    return rows


def acceptance(root):
    """C matching, spans, ages, overlap, rosters and identity as accepted before training."""
    out = {}
    for name in stats.COHORTS:
        r = json.loads((root / f"manifest_{name}.json").read_text(encoding="utf-8"))["report"]
        out[name] = {k: v for k, v in r.items() if k in ("derived", "identity", "rosters", "features", "C quota", "parameters")
                     or k.startswith(("schedule", "panel"))}
    return out


def fits_summary(res):
    """Learning-rate choices, limit hits, updates and slow tasks per cohort, model and fit."""
    groups = defaultdict(list)
    for r in res.fits:
        groups[r["cohort"], r["model"], r["fit"]].append(r)
    out = []
    for (c, m, fit), rows in sorted(groups.items()):
        sec = np.array([r["seconds"] for r in rows])
        out.append({"cohort": c, "model": m, "fit": fit, "fits": len(rows), "at_limit": sum(r["at_limit"] for r in rows),
                    "share_small_encoder_lr": float(np.mean([r["encoder_lr_ratio"] != 1 for r in rows])),
                    "median_best_update": float(np.median([r["best_update"] for r in rows])),
                    "median_updates": float(np.median([r["updates"] for r in rows])), "median_seconds": float(np.median(sec)),
                    "slower_than_3x_median": int(np.sum(sec > 3 * np.median(sec)))})
    return out


def curves(res):
    """Mean patient MSE of Scratch and every main arm with patient bootstrap intervals, and change vs Scratch."""
    out, rng = [], np.random.default_rng([stats.SEED, 9999])
    q = lambda v: [float(np.quantile(v, p)) for p in (.025, .975)]  # noqa: E731
    for cohort in stats.COHORTS:
        for model in M.MODELS:
            for c, arms in K.COMPARISONS.items():
                for level in stats.LEVELS[cohort]:
                    base = stats.scratch_mean(res, cohort, model, level)
                    ids = sorted(base)
                    idx = rng.integers(0, len(ids), size=(stats.BOOT, len(ids)))
                    s = np.array([base[p] for p in ids])
                    for arm in ("Scratch", *arms):
                        x = s
                        if arm != "Scratch":
                            mean = stats.patient_mean(res.arm[cohort, model, f"{c}.{arm}", level])
                            x = np.array([mean[p] for p in ids])
                        rel = x[idx].mean(1) / s[idx].mean(1) - 1
                        out.append({"cohort": cohort, "model": model, "comparison": c, "level": level, "arm": arm, "n_patients": len(ids),
                                    "mean_mse": float(x.mean()), "ci95": q(x[idx].mean(1)),
                                    "relative": float(x.mean() / s.mean() - 1), "relative_ci95": q(rel)})
    return out


def curves_table(rows):
    lines = ["# Learning curves (patient-macro CLR MSE)", "", "Within one cohort, all levels share one fixed transformation.", "",
             "| Cohort | Model | Comparison | Labelled patients | Arm | n | Mean MSE (95% CI) | Change vs Scratch (95% CI) |",
             "|---|---|---|---:|---|---:|---|---|"]
    for r in rows:
        rel = "–" if r["arm"] == "Scratch" else f"{r['relative']:+.2%} [{r['relative_ci95'][0]:+.2%}, {r['relative_ci95'][1]:+.2%}]"
        lines.append(f"| {r['cohort']} | {r['model']} | {r['comparison']} | {r['level']} | {r['arm']} | {r['n_patients']} | "
                     f"{r['mean_mse']:.4f} [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] | {rel} |")
    return "\n".join(lines) + "\n"


def key(r):
    return r["cohort"], r["comparison"], r["model"], r["level"], r["first"], r["second"]


def table(title, rows, note, beside=None):
    """Main quantities of every row; `beside` adds the matching primary row (descriptive, not tested)."""
    extra = " Primary analysis |" if beside else ""
    lines = [f"# {title}", "", note, "", "| Cohort | Comparison | Model | Level | Contrast | n | Difference (95% CI) | Relative (95% CI) | "
             "First arm better | p | q |" + extra, "|---|---|---|---:|---|---:|---|---|---:|---:|---:|" + ("---|" if beside else "")]
    ref = {key(r): r for r in beside or ()}
    for r in rows:
        if "relative" in r:
            rel = f"{r['relative']:+.2%} [{r['relative_ci95'][0]:+.2%}, {r['relative_ci95'][1]:+.2%}]"
        else:
            m, d = r["relative_by_model"], r["relative_difference_ci95"]
            rel = f"M2 {m['M2']:+.2%}, TPG {m['TPG']:+.2%}; difference [{d[0]:+.2%}, {d[1]:+.2%}]"
        tail = ""
        if beside:
            x = ref[key(r)]
            tail = f" {x['relative']:+.2%} [{x['relative_ci95'][0]:+.2%}, {x['relative_ci95'][1]:+.2%}] |"
        lines.append(f"| {r['cohort']} | {r['comparison']} | {r['model']} | {r['level']} | {r['first']} − {r['second']} | {r['n_patients']} | "
                     f"{r['mean_difference']:+.4f} [{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {rel} | {r['share_first_better']:.0%} | "
                     f"{r['p']:.4g} | {r['q_bh']:.4g} |" + tail)
    return "\n".join(lines) + "\n"


def nb_table(rows):
    lines = ["# Nadeau–Bengio sensitivity (supplement)", "", "15 outer folds; test/train ratio 1/4 of the outer split (an approximation); "
             "the uncertainty of the shared encoders is not included. Uncorrected p.", "",
             "| Cohort | Comparison | Model | Level | Contrast | Mean difference | Favourable folds | t | p |", "|---|---|---|---:|---|---:|---:|---:|---:|"]
    f = lambda v, s: "–" if v is None else format(v, s)  # noqa: E731
    for r in rows:
        n = r["nb"]
        lines.append(f"| {r['cohort']} | {r['comparison']} | {r['model']} | {r['level']} | {r['first']} − {r['second']} | "
                     f"{n['mean_difference']:+.4f} | {n['favourable_folds']}/{n['folds']} | {f(n['t'], '.2f')} | {f(n['p_nb'], '.4g')}"
                     f"{' (degenerate)' if n['degenerate'] else ''} |")
    return "\n".join(lines) + "\n"


def documents(res, pre, acc):
    main, new, own = stats.primary(res), stats.newborn(res), stats.own_step(res)
    if (len(main), len(new), len(own)) != (210, 24, 72):
        raise ValueError("Unexpected number of rows")
    curve, dump = curves(res), lambda x: json.dumps(x, indent=1, allow_nan=False)
    note = "Negative: the first arm has the lower patient-macro CLR MSE. Exploratory; patient-level inference conditional on the trained models."
    extras = {"NB.md": nb_table(main), "CURVES.md": curves_table(curve), "curves.json": dump(curve),
              "NEWBORN.md": table("HMP2 pretraining without newborns (own BH family of 24)", new, note, main),
              "OWN_STEP.md": table("Each arm at its own best step (own BH family of 72)", own, note, main),
              "pretraining.json": dump(pre), "acceptance.json": dump(acc), "fits.json": dump(fits_summary(res))}
    bare = lambda rows: [{k: v for k, v in r.items() if k != "nb"} for r in rows]  # noqa: E731
    summary = {"exploratory": True, "primary": bare(main), "newborn": bare(new), "own_step": bare(own),
               "levels": {k: list(v) for k, v in stats.LEVELS.items()}}
    extras["nb.json"] = dump([{**{k: r[k] for k in ("cohort", "model", "comparison", "level", "first", "second")}, **r["nb"]}
                              for r in main + new + own])
    return summary, table("Primary contrasts (one BH family of 210)", main, note), extras


def build(root, output):
    check_output(output, root)
    context = stats.Context(root)
    pre, acc = pretraining(context), acceptance(root)
    publish(output, *documents(stats.load_all(context), pre, acc))
