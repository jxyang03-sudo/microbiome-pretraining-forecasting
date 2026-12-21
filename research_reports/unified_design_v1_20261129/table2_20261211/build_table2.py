"""Render Table 2 (English markdown): absolute patient-macro CLR MSE at 8 and 64 labeled patients per fold.

Every number is read from aggregate JSON files whose SHA-256 is checked first. Run from this folder or anywhere:
    python -B build_table2.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPORTS = HERE.parent
ROOT = REPORTS.parents[1]
OUT = HERE / "table_2_absolute_error_v2.md"          # v2: three decimals; v1 kept
FIG = REPORTS / "figure_data_20261210" / "checked_v2"
INPUTS = {
    FIG / "a_HMP2_M2.json": "99f6941e89832f5c5f55c38877ead77cc00fc9652948ab5e27f6a886c699d36a",
    FIG / "a_HMP2_TPG.json": "bcbfdba86ec4966acbc6004c3a36633f0ebb5656ee3bca5d76350c5bcbfed2db",
    FIG / "a_MSK_M2.json": "24d4a2a4bcfec2aef4785423658bb45180529f50285287e370bcb178a973adf5",
    FIG / "a_MSK_TPG.json": "387113d8f845406d9b44c873dd740928383c7c27f963055cbcf90fe4b453f7f9",
    FIG / "b_HMP2_M2.json": "cf6f0a0b720d4935a03dd00e13cadd69eb47c64905080c86f23192dbb9b3f9fb",
    FIG / "b_HMP2_TPG.json": "c5527f1e6cc23f1cbb13641feb126d211bba1ee52303cd6daa87301c8d58532c",
    FIG / "b_MSK_M2.json": "e49fe7511be6f3ff43edcb3504222f0bd177b3fa4ee4fd6cf661abe09b76151c",
    FIG / "b_MSK_TPG.json": "540d6931f9c7215f0937f76ea4d85b04f4f14a251a9b0dc28484a2b52afd71c0",
    ROOT / "benchmarks/unified_abc_v1_posthoc6/paired6.json": "046759db4479f59c6a1f0f68291e26304bf0c8605889480ff9a10eb9aaac6fc9",
    REPORTS / "simple_baselines_20261201/aggregate.json": "9e9f60d133eec1bab7b6d16254a433da61bac1b3dfca8b9b5bf433f1e3164f02",
}
COHORTS, MODELS, LEVELS = ("HMP2", "MSK"), ("M2", "TPG"), ("8", "64")
MODEL_NAMES = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
ARMS = (("Scratch", "a", "No pretraining (Scratch)"),
        ("Ah15", "a", "A: masked reconstruction, with history"),
        ("As15", "a", "A: masked reconstruction, single visit"),
        ("P2p", "b", "B: forecasting (P2)"),
        ("P1h15", "b", "B: masked reconstruction (P1)"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    for path, want in INPUTS.items():
        if sha(path) != want:
            raise ValueError(f"Input changed: {path}")
    paired, simple = load(ROOT / "benchmarks/unified_abc_v1_posthoc6/paired6.json"), \
        load(REPORTS / "simple_baselines_20261201/aggregate.json")
    cols = [(c, lv) for c in COHORTS for lv in LEVELS]
    value = {}
    for c in COHORTS:
        for m in MODELS:
            fig = {mode: load(FIG / f"{mode}_{c}_{m}.json") for mode in "ab"}
            for lv in LEVELS:
                sa, sb = (fig[x]["levels"][lv]["macro_mse"]["Scratch"][0] for x in "ab")
                if sa != sb:
                    raise ValueError("Scratch differs between the A and B figure data")
                for arm, mode, _ in ARMS:
                    value[m, arm, c, lv] = fig[mode]["levels"][lv]["macro_mse"][arm][0]
                    # the posthoc6 equivalence rows hold the same arm means (P2p, P1h15, Ah15 and Scratch)
                    eq = [r for r in paired["equivalence"][c][m] if r["arm_level"] == int(lv) and r["scratch_level"] == int(lv)]
                    if arm == "Scratch":
                        if any(abs(r["scratch_macro_mse"] - value[m, arm, c, lv]) > 1e-12 for r in eq):
                            raise ValueError("Scratch differs from paired6.json")
                    elif arm != "As15":
                        r, = [r for r in eq if r["arm"] == arm]
                        if abs(r["arm_macro_mse"] - value[m, arm, c, lv]) > 1e-12:
                            raise ValueError(f"{arm} differs from paired6.json")
        for lv in LEVELS:
            value["ref", "lme", c, lv] = paired["lme"][c]["lme"][lv]["patient_macro_mse"]
            value["ref", "ridge", c, lv] = paired["pooled_ridge"][c][lv]["patient_macro_mse"]
            value["ref", "hm", c, lv] = simple[c]["history_mean"]["patient_macro_mse"]
            value["ref", "lo", c, lv] = simple[c]["last_observation"]["patient_macro_mse"]
            if abs(value["ref", "hm", c, lv] - paired["gates"]["history_mean"][c]) > 1e-9:
                raise ValueError("History Mean differs between sources")
    rows = []
    for m in MODELS:
        rows.append((f"**{MODEL_NAMES[m]}**", None))
        rows += [(name, (m, arm)) for arm, _, name in ARMS]
    rows.append(("**References**", None))
    rows += [("Linear mixed-effects model", ("ref", "lme")), ("Pooled ridge regression", ("ref", "ridge")),
             ("History Mean", ("ref", "hm")), ("Last Observation", ("ref", "lo"))]
    best = {col: min(value[k[0], k[1], col[0], col[1]] for _, k in rows if k) for col in cols}
    lines = ["# Table 2. Forecast error with 8 and 64 labeled patients per fold", "",
             "| | " + " | ".join(f"{c}, {lv} labeled" for c, lv in cols) + " |",
             "|---|" + "---:|" * len(cols)]
    for name, k in rows:
        if k is None:
            lines.append(f"| {name} |" + " |" * len(cols))
            continue
        cells = []
        for c, lv in cols:
            v = value[k[0], k[1], c, lv]
            cells.append(f"**{v:.3f}**" if v == best[c, lv] else f"{v:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines += ["",
              "Values are patient-level CLR mean squared error averaged over test patients (HMP2, n = 107; MSK, n = 210); "
              "lower is better, and the lowest value in each column is in bold. For the neural models, each patient's error "
              "was averaged over three training seeds within each of three outer repetitions and then over repetitions. "
              "Reference forecasts do not depend on the architecture; History Mean and Last Observation also do not depend "
              "on the number of labeled patients. Paired differences with 95% intervals are shown in Figures 1 and 2, and "
              "all label sizes and the per-feature ridge regression are given in Supplementary Table S[x]. The cohorts use "
              "different feature panels, so values are not comparable between cohorts."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(OUT, sha(OUT))


if __name__ == "__main__":
    main()
