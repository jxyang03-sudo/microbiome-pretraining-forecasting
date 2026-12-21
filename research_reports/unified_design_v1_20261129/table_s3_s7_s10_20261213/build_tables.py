"""Supplementary Tables S3-S7 and S10 (English markdown) from the checked aggregate files.

Every input is SHA-256 checked first; nothing is recomputed except formatting, and two cross-checks between sources stop
the build if they disagree. Outputs are written next to this script and never overwritten.
Run from the project root: python -B research_reports/unified_design_v1_20261129/table_s3_s7_s10_20261213/build_tables.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
U = HERE.parent
ROOT = U.parents[1]
INPUTS = {
    "paired6": (ROOT / "benchmarks/unified_abc_v1_posthoc6/paired6.json",
                "046759db4479f59c6a1f0f68291e26304bf0c8605889480ff9a10eb9aaac6fc9"),
    "strata7": (ROOT / "benchmarks/unified_abc_v1_posthoc7/strata7.json", None),
    "strata7_v3": (ROOT / "benchmarks/unified_abc_v1_posthoc7/strata7_v3.json", None),
    "linear": (U / "linear_baselines_20261208/aggregate.json",
               "8b64d69ffaf0e7283a697212cacda7f3234246f865b68423fdc699f554c4c75a"),
    "simple": (U / "simple_baselines_20261201/aggregate.json",
               "9e9f60d133eec1bab7b6d16254a433da61bac1b3dfca8b9b5bf433f1e3164f02"),
}
PREFIX = {"strata7": "3b03b8e5620ac47e", "strata7_v3": "fbe3130d876246a4"}   # full digests recorded below at run time
FIG = U / "figure_data_20261210/checked_v2"
CHECKED = {"a_HMP2_M2": "99f6941e89832f5c5f55c38877ead77cc00fc9652948ab5e27f6a886c699d36a",
           "a_HMP2_TPG": "bcbfdba86ec4966acbc6004c3a36633f0ebb5656ee3bca5d76350c5bcbfed2db",
           "a_MSK_M2": "24d4a2a4bcfec2aef4785423658bb45180529f50285287e370bcb178a973adf5",
           "a_MSK_TPG": "387113d8f845406d9b44c873dd740928383c7c27f963055cbcf90fe4b453f7f9",
           "b_HMP2_M2": "cf6f0a0b720d4935a03dd00e13cadd69eb47c64905080c86f23192dbb9b3f9fb",
           "b_HMP2_TPG": "c5527f1e6cc23f1cbb13641feb126d211bba1ee52303cd6daa87301c8d58532c",
           "b_MSK_M2": "e49fe7511be6f3ff43edcb3504222f0bd177b3fa4ee4fd6cf661abe09b76151c",
           "b_MSK_TPG": "540d6931f9c7215f0937f76ea4d85b04f4f14a251a9b0dc28484a2b52afd71c0"}
MASK = U / "view_20261210"
MASK_PREFIX = {"HMP2_M2": "f97725e137febe4b", "HMP2_TPG": "37a0f167189def74", "MSK_M2": "4b29b1a83d5abf01",
               "MSK_TPG": "4c18d1b760cf864f"}
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
ARM = {"Scratch": "Scratch", "Ah15": "A: with history", "As15": "A: single visit", "P2p": "B: P2", "P1h15": "B: P1",
       "P1h05": "B: P1, 5% masked", "P1h50": "B: P1, 50% masked", "lme": "Linear mixed-effects model",
       "pooled_ridge": "Pooled ridge regression", "history_mean": "History Mean", "last_observation": "Last Observation"}
SHORT = {"Scratch": "Scratch", "Ah15": "With history", "As15": "Single visit", "P2p": "P2", "P1h15": "P1",
         "P1h05": "P1 (5%)", "P1h50": "P1 (50%)", "lme": "LME", "pooled_ridge": "Pooled ridge",
         "history_mean": "History Mean", "last_observation": "Last Observation"}
STRAT = {"bc_last_history_to_target": "Bray–Curtis, last history visit to targets (observed change)",
         "history_visits": "Number of history visits", "history_interval_median": "Median days between history visits",
         "bc_consecutive_history": "Bray–Curtis between consecutive history visits", "diagnosis": "Diagnosis"}
COMMON = ("Each patient's error was averaged over three training seeds within each of three outer repetitions and then over "
          "repetitions. Intervals: percentiles of 2,000 patient-bootstrap resamples. Labeled patients: labeled training "
          "patients per fold. Exploratory analysis, not adjusted for multiplicity and not tested. The cohorts use different "
          "feature panels, so values are not comparable between cohorts.")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_checked(path, want=None, prefix=None):
    h = sha(path)
    if (want and h != want) or (prefix and not h.startswith(prefix)):
        raise SystemExit(f"input changed: {path}")
    return json.loads(Path(path).read_text(encoding="utf-8")), h


def s(v, nd=3):
    t = f"{v:.{nd}f}"
    if t.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"
    return t.replace("-", "−") if t.startswith("-") else "+" + t


def ci(v, lo, hi, nd=3):
    return f"{s(v, nd)} ({s(lo, nd)} to {s(hi, nd)})"


def write(name, lines):
    out = HERE / name
    if out.exists():
        raise SystemExit(f"{out} exists")
    text = "\n".join(lines) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    return name, hashlib.sha256(text.encode("utf-8")).hexdigest()


def s3(p6):
    lines = ["# Supplementary Table S3. Pretrained arms compared with Scratch at the same or a larger label size", "",
             "| Cohort | Architecture | Arm | Labeled patients, arm | Labeled patients, Scratch | Difference (95% CI) "
             "| % of Scratch at its label size (95% CI) | Patients with lower error, % |",
             "|---|---|---|---:|---:|---|---|---:|"]
    n = 0
    for c in COHORTS:
        for m in MODELS:
            for r in sorted(p6["equivalence"][c][m], key=lambda r: (("P2p", "P1h15", "Ah15").index(r["arm"]),
                                                                     r["arm_level"], r["scratch_level"])):
                lines.append(f"| {c} | {MODEL[m]} | {ARM[r['arm']]} | {r['arm_level']} | {r['scratch_level']} "
                             f"| {ci(r['macro_difference'], *r['macro_difference_ci95'])} "
                             f"| {ci(100 * r['relative_difference'], *(100 * x for x in r['relative_difference_ci95']), nd=1)} "
                             f"| {round(100 * r['share_arm_lower'])} |")
                n += 1
    if n != 180:
        raise SystemExit(f"S3: {n} rows")
    lines += ["", "Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the paired difference in patient-level "
              "CLR mean squared error, pretrained arm at its label size minus Scratch at the same or a larger label size, on "
              "the same test patients; negative values indicate lower error for the pretrained arm. The percentage is relative "
              "to the Scratch error at the Scratch label size and is recomputed in every resample. A: masked-reconstruction "
              "pretraining with each person's earlier visits as context. B: P2, forecasting pretraining; P1, "
              "masked-reconstruction pretraining with the same history. " + COMMON]
    return write("table_s3_label_sizes.md", lines)


def s4(p6):
    lines = ["# Supplementary Table S4. Neural models compared with the linear references", "",
             "| Cohort | Architecture | Neural model | Reference | Labeled patients | Reference error | Difference (95% CI) "
             "| % of reference (95% CI) | Patients with lower error than the reference, % |",
             "|---|---|---|---|---:|---:|---|---|---:|"]
    n = 0
    order = ("Scratch", "Ah15", "P2p", "P1h15")
    for key, ref in (("versus_lme", "lme"), ("versus_pooled_ridge", "pooled_ridge")):
        rows = p6[key]
        if len(rows) != 80:
            raise SystemExit(f"S4: {key} has {len(rows)} rows")
        for c in COHORTS:
            for m in MODELS:
                for arm in order:
                    for lv in LEVELS[c]:
                        r, = [r for r in rows if (r["cohort"], r["model"], r["level"]) == (c, m, lv)
                              and r["comparison"].split(" - ")[0] == arm]
                        lines.append(f"| {c} | {MODEL[m]} | {ARM[arm]} | {ARM[ref]} | {lv} | {r['reference_macro_mse']:.3f} "
                                     f"| {ci(r['macro_difference'], *r['macro_difference_ci95'])} "
                                     f"| {ci(100 * r['relative_difference'], *(100 * x for x in r['relative_difference_ci95']), nd=1)} "
                                     f"| {round(100 * r['share_neural_lower'])} |")
                        n += 1
    if n != 160:
        raise SystemExit(f"S4: {n} rows")
    lines += ["", "Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the paired difference in patient-level "
              "CLR mean squared error, neural model minus linear reference, paired by test patient and outer repetition "
              "(the neural error is first averaged over training seeds); negative values indicate lower error for the neural "
              "model. The percentage is relative to the reference error and is recomputed in every resample. The references "
              "were fitted on the same labeled patients at each label size and used only each person's own history at "
              "prediction time. Neural models: Scratch; A, masked-reconstruction pretraining with each person's earlier "
              "visits as context; B, P2 (forecasting pretraining) and P1 (masked-reconstruction pretraining with the same "
              "history). " + COMMON]
    return write("table_s4_linear_references.md", lines)


def s5(p6, lin, simple, checked):
    lines = ["# Supplementary Table S5. Forecast error at every label size", ""]
    for c in COHORTS:
        lv = LEVELS[c]
        lines += [f"**{c}**", "", "| | " + " | ".join(f"{x} labeled" for x in lv) + " |", "|---|" + "---:|" * len(lv)]
        for m in MODELS:
            lines.append(f"| **{MODEL[m]}** |" + " |" * len(lv))
            for arm, mode in (("Scratch", "a"), ("Ah15", "a"), ("As15", "a"), ("P2p", "b"), ("P1h15", "b")):
                vals = []
                for x in lv:
                    v = checked[mode, c, m]["levels"][str(x)]["macro_mse"][arm][0]
                    if arm == "Scratch":
                        other = checked["b", c, m]["levels"][str(x)]["macro_mse"]["Scratch"][0]
                        if v != other:
                            raise SystemExit("Scratch differs between the A and B figure data")
                    vals.append(f"{v:.3f}")
                lines.append(f"| {ARM[arm]} | " + " | ".join(vals) + " |")
        lines.append("| **References** |" + " |" * len(lv))
        lme = [p6["lme"][c]["lme"][str(x)]["patient_macro_mse"] for x in lv]
        pooled = [p6["pooled_ridge"][c][str(x)]["patient_macro_mse"] for x in lv]
        pooled_lin = [lin[c]["pooled"][str(x)]["patient_macro_mse"] for x in lv]
        if any(abs(a - b) > 1e-9 * b for a, b in zip(pooled, pooled_lin, strict=True)):
            raise SystemExit("pooled ridge differs between paired6.json and the linear-baseline aggregate")
        per = [lin[c]["per_feature"][str(x)]["patient_macro_mse"] for x in lv]
        hm, lo = simple[c]["history_mean"]["patient_macro_mse"], simple[c]["last_observation"]["patient_macro_mse"]
        for name, vals in (("Linear mixed-effects model", lme), ("Pooled ridge regression", pooled),
                           ("Per-feature ridge regression", per), ("History Mean", [hm] * len(lv)),
                           ("Last Observation", [lo] * len(lv))):
            lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in vals) + " |")
        lines.append("")
    lines += ["Values are patient-level CLR mean squared error averaged over test patients (HMP2, n = 107; MSK, n = 210); "
              "lower is better. For the neural models, each patient's error was averaged over three training seeds within "
              "each of three outer repetitions and then over repetitions; for the fitted references, over the three outer "
              "repetitions. A: masked-reconstruction pretraining with each person's earlier visits as context (with "
              "history) or on single visits. B: P2, forecasting pretraining; P1, masked-reconstruction pretraining with the "
              "same history. History Mean and Last Observation do not depend on the number of labeled patients. The cohorts "
              "use different feature panels, so values are not comparable between cohorts. Exploratory analysis."]
    return write("table_s5_absolute_error.md", lines)


def tertile_label(g):
    return f"{g['min']:.2f}–{g['max']:.2f} (n = {g['patients']})"


def value_range(k, g):
    """Range of a stratum in native units: visits as integers, days to 0.1, Bray–Curtis to 0.01."""
    if k == "history_visits":
        fmt = lambda x: f"{x:.0f}"
    elif k == "history_interval_median":
        fmt = lambda x: f"{x:.1f}".rstrip("0").rstrip(".")
    else:
        fmt = lambda x: f"{x:.2f}"
    lo, hi = fmt(g["min"]), fmt(g["max"])
    return lo if lo == hi else f"{lo}–{hi}"


DIAG = {"CD": "CD", "UC": "UC", "nonIBD": "Non-IBD"}


def s6(st, st3):
    f = "bc_last_history_to_target"
    lines = ["# Supplementary Table S6. Forecast error by observed compositional change", "",
             "Part a. Absolute error by tertile", "",
             "| Cohort | Architecture | Labeled patients | Tertile (Bray–Curtis range) | Forecast | Error (95% CI) |",
             "|---|---|---:|---|---|---|"]
    forecasts = ("Scratch", "Ah15", "As15", "P2p", "P1h15", "history_mean", "last_observation", "lme", "pooled_ridge")
    for c in COHORTS:
        for m in MODELS:
            for lv in ("8", "64"):
                for i, g in enumerate(st3["cohorts"][c]["models"][m][lv][f]):
                    for k in forecasts:
                        a = g["absolute"][k]
                        lines.append(f"| {c} | {MODEL[m]} | {lv} | T{i + 1}: {tertile_label(g)} | {ARM[k]} "
                                     f"| {a['mean']:.3f} ({a['ci95'][0]:.3f} to {a['ci95'][1]:.3f}) |")
    lines += ["", "Part b. Paired differences by tertile", "",
              "| Cohort | Architecture | Labeled patients | Contrast | Tertile | Difference (95% CI) | Relative difference, % (95% CI) "
              "| Patients with lower error for the first forecast, % |",
              "|---|---|---:|---|---|---|---|---:|"]
    arm_contrasts = st["contrasts"]
    ref_contrasts = [f"{a} - {r}" for a in ("Scratch", "Ah15", "As15", "P2p", "P1h15") for r in ("history_mean", "pooled_ridge", "lme")]
    for c in COHORTS:
        for m in MODELS:
            for lv in ("8", "64"):
                tert = st3["cohorts"][c]["models"][m][lv][f]
                for con in arm_contrasts:
                    rec = st["cohorts"][c]["models"][m][lv][con][f]
                    for i, g in enumerate(rec["strata"]):
                        if g["patients"] != tert[i]["patients"]:
                            raise SystemExit("strata differ between strata7 and strata7_v3")
                        a, b = con.split(" - ")
                        lines.append(f"| {c} | {MODEL[m]} | {lv} | {SHORT[a]} − {SHORT[b]} | T{i + 1} "
                                     f"| {ci(g['mean_difference'], *g['ci95'])} "
                                     f"| {ci(g['relative_pct_of_scratch'], *g['relative_pct_ci95'], nd=1)} "
                                     f"| {round(100 * g['share_first_lower'])} |")
                    d = rec["last_minus_first_stratum"]
                    lines.append(f"| {c} | {MODEL[m]} | {lv} | {SHORT[a]} − {SHORT[b]} | T{len(rec['strata'])} − T1 "
                                 f"| {ci(d['last_minus_first'], *d['ci95'])} | | |")
                for con in ref_contrasts:
                    a, b = con.split(" - ")
                    for i, g in enumerate(tert):
                        x = g["differences"][con]
                        lines.append(f"| {c} | {MODEL[m]} | {lv} | {SHORT[a]} − {SHORT[b]} | T{i + 1} "
                                     f"| {ci(x['mean_difference'], *x['ci95'])} "
                                     f"| {ci(x['relative_pct'], *x['relative_pct_ci95'], nd=1)} "
                                     f"| {round(100 * x['share_arm_lower'])} |")
    lines += ["", "Tertiles of the patient-level mean Bray–Curtis dissimilarity between the last history visit and the target "
              "visits (T1, least change; T3, most change), computed in the model feature space. This quantity describes the "
              "outcome and was not available to any model. Difference: mean over the tertile's patients of the paired "
              "difference in patient-level CLR mean squared error, first forecast minus second; negative values indicate "
              "lower error for the first forecast. Relative difference: for contrasts between neural arms and with Scratch, "
              "percentage of the Scratch error in the tertile; for contrasts with a reference forecast, percentage of that "
              "reference's error in the tertile. T3 − T1: difference of the tertile means of the paired difference. "
              "Intervals were resampled within each tertile. With history and single visit: masked-reconstruction "
              "pretraining (comparison A) with or without each person's earlier visits as context. P2 and P1: forecasting and "
              "masked-reconstruction pretraining with the same history (comparison B). LME: linear mixed-effects model. "
              + COMMON]
    return write("table_s6_strata_observed_change.md", lines)


def s7(st):
    lines = ["# Supplementary Table S7. Paired differences by characteristics available before the target visits", "",
             "| Cohort | Architecture | Labeled patients | Characteristic | Contrast | Stratum | Difference (95% CI) "
             "| % of Scratch (95% CI) | Patients with lower error for the first arm, % |",
             "|---|---|---:|---|---|---|---|---|---:|"]
    for c in COHORTS:
        chars = [k for k in STRAT if k != "bc_last_history_to_target" and k in st["cohorts"][c]["models"]["M2"]["8"]["Ah15 - As15"]]
        for m in MODELS:
            for lv in ("8", "64"):
                for k in chars:
                    for con in st["contrasts"]:
                        rec = st["cohorts"][c]["models"][m][lv][con][k]
                        a, b = con.split(" - ")
                        for i, g in enumerate(rec["strata"]):
                            label = DIAG[g["label"]] if k == "diagnosis" else f"T{i + 1}: {value_range(k, g)}"
                            lines.append(f"| {c} | {MODEL[m]} | {lv} | {STRAT[k]} | {SHORT[a]} − {SHORT[b]} "
                                         f"| {label} (n = {g['patients']}) | {ci(g['mean_difference'], *g['ci95'])} "
                                         f"| {ci(g['relative_pct_of_scratch'], *g['relative_pct_ci95'], nd=1)} "
                                         f"| {round(100 * g['share_first_lower'])} |")
                        if rec.get("last_minus_first_stratum"):
                            d = rec["last_minus_first_stratum"]
                            lines.append(f"| {c} | {MODEL[m]} | {lv} | {STRAT[k]} | {SHORT[a]} − {SHORT[b]} "
                                         f"| T{len(rec['strata'])} − T1 "
                                         f"| {ci(d['last_minus_first'], *d['ci95'])} | | |")
    lines += ["", "Strata are within-cohort tertiles of each characteristic (T1, lowest values; ranges in native units or "
              "Bray–Curtis dissimilarity) or, for HMP2, the diagnosis (CD, Crohn's disease; UC, ulcerative colitis; Non-IBD, "
              "participants without inflammatory bowel disease). Tertiles are value cuts, so tied values share a stratum; "
              "empty strata were dropped, and a stratum with fewer than 15 patients was merged with the adjacent stratum "
              "with the closer median, so some characteristics have two strata. Difference: mean over the stratum's patients "
              "of the paired difference in patient-level CLR mean squared error, first arm minus second; negative values "
              "indicate lower error for the first arm. The percentage is relative to the Scratch error in the stratum. "
              "T3 − T1 or T2 − T1: difference between the last and the first stratum means (ordered characteristics only). "
              "Intervals were resampled within each stratum. With history and single visit: masked-reconstruction "
              "pretraining (comparison A). P2 and P1: forecasting and masked-reconstruction pretraining with the same "
              "history (comparison B). " + COMMON]
    return write("table_s7_strata_before_target.md", lines)


def s10(masks):
    lines = ["# Supplementary Table S10. Masking rate of masked-reconstruction pretraining (comparison B)", "",
             "| Cohort | Architecture | Labeled patients | Contrast | Difference | % of Scratch (95% CI) "
             "| Patients with lower error for the first arm, % |",
             "|---|---|---:|---|---:|---|---:|"]
    n = 0
    for c in COHORTS:
        for m in MODELS:
            v = masks[c, m]
            for lv in ("8", "64"):
                for x in v["levels"][lv]["contrasts"]:
                    lines.append(f"| {c} | {MODEL[m]} | {lv} | {SHORT[x['first']]} − {SHORT[x['second']]} "
                                 f"| {s(x['mean_difference'])} | {ci(x['relative_pct'], *x['relative_ci95'], nd=1)} "
                                 f"| {round(100 * x['share_first_better'])} |")
                    n += 1
    if n != 40:
        raise SystemExit(f"S10: {n} rows")
    lines += ["", "P1 (5%), P1 and P1 (50%): masked-reconstruction pretraining with each person's history up to the cut-off and "
              "the target visit with 5%, 15% or 50% of its features masked; the masked sets are nested. P2: forecasting "
              "pretraining with the same history. Difference: mean over test patients (HMP2, n = 107; MSK, n = 210) of the "
              "paired difference in patient-level CLR mean squared error, first arm minus second; negative values indicate "
              "lower error for the first arm. The percentage is relative to the Scratch error at the same label size; its "
              "intervals come from a patient bootstrap drawn separately from that of the main analysis. " + COMMON]
    return write("table_s10_mask_rate.md", lines)


def main():
    data, digests = {}, {}
    for k, (p, want) in INPUTS.items():
        data[k], digests[str(p.relative_to(ROOT))] = load_checked(p, want, PREFIX.get(k))
    checked = {}
    for name, want in CHECKED.items():
        d, h = load_checked(FIG / f"{name}.json", want)
        checked[name[0], *name.split("_")[1:]] = d
        digests[f"checked_v2/{name}.json"] = h
    masks = {}
    for key, pre in MASK_PREFIX.items():
        d, h = load_checked(MASK / f"mask_{key}.json", prefix=pre)
        c, m = key.split("_")
        if (d["cohort"], d["model"], d["mode"]) != (c, m, "mask"):
            raise SystemExit("mask view identity")
        masks[c, m] = d
        digests[f"view_20261210/mask_{key}.json"] = h
    outs = [s3(data["paired6"]), s4(data["paired6"]), s5(data["paired6"], data["linear"], data["simple"], checked),
            s6(data["strata7"], data["strata7_v3"]), s7(data["strata7"]), s10(masks)]
    (HERE / "INPUTS_SHA256.txt").write_text("".join(f"{h}  {p}\n" for p, h in digests.items()), encoding="utf-8")
    for name, h in outs:
        print(name, h)


if __name__ == "__main__":
    sys.exit(main())
