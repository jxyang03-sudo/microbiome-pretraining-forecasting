"""Render Table 1 (English markdown) from the aggregate cohort summaries; every number is read from the JSON files."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "table_1_cohorts_v3.md"          # v3: American spelling; v2: wording after review; inputs cohort_*_v2.json


def mq(s, digits=0):
    f = f"{{:.{digits}f}}"
    return f"{f.format(s['median'])} ({f.format(s['q1'])}–{f.format(s['q3'])})"


def rng(s, digits=0):
    f = f"{{:.{digits}f}}"
    return f"{f.format(s['min'])}–{f.format(s['max'])}"


def main():
    h, m = (json.loads((HERE / f"cohort_{c}_v2.json").read_text(encoding="utf-8")) for c in ("HMP2", "MSK"))
    hd, md = h["downstream"], m["downstream"]
    hp, mp = h["pretraining_pool"], m["pretraining_pool"]
    st = hd["strata"]

    def window(p, key):
        lo, hi = p["params"][key]
        neg = lambda v: str(v).replace("-", "\u2212")
        return f"{neg(lo)} to {neg(hi)}" if hi < 10**5 else f"{neg(lo)} onwards"

    rows = [
        ("Clinical setting", "Inflammatory bowel disease and non-IBD controls",
         "Allogeneic hematopoietic cell transplantation"),
        ("Sequencing assay", "Stool shotgun metagenomics", "Stool 16S rRNA gene amplicon sequencing"),
        ("Model features", f"{h['features']['model_features_including_other']}: species, genus-level aggregates of rare "
         "species, and a residual feature",
         f"{m['features']['model_features_including_other']}: genera and a residual feature"),
        ("**Forecasting cohort**", "", ""),
        ("Patients", f"{hd['eligible']} (CD {st['CD']}, UC {st['UC']}, non-IBD {st['nonIBD']})", str(md["eligible"])),
        ("Time origin (day 0)", "Study week 0\u00b3", "First transplant"),
        ("History window, days", window(h, "history_days"), window(m, "history_days")),
        ("Target window, days", window(h, "target_days"), window(m, "target_days")),
        ("History visits per patient", f"{mq(hd['history_visits'])}; {rng(hd['history_visits'])}",
         f"{mq(md['history_visits'])}; {rng(md['history_visits'])}"),
        ("Target visits per patient", f"{mq(hd['target_visits'])}; {rng(hd['target_visits'])}",
         f"{mq(md['target_visits'])}; {rng(md['target_visits'])}"),
        ("Days between consecutive history visits¹", mq(hd["history_interval_median"], 1),
         mq(md["history_interval_median"], 1)),
        ("Days from last history visit to targets¹", mq(hd["gap_last_history_to_target_median"], 1),
         mq(md["gap_last_history_to_target_median"], 1)),
        ("Bray–Curtis, consecutive history visits²", mq(hd["bc_consecutive_history"], 2),
         mq(md["bc_consecutive_history"], 2)),
        ("Bray–Curtis, last history visit to targets²", mq(hd["bc_last_history_to_target"], 2),
         mq(md["bc_last_history_to_target"], 2)),
        ("Labeled training patients per fold", ", ".join(map(str, h["params"]["levels"])),
         ", ".join(map(str, m["params"]["levels"]))),
        ("Validation patients per fold", str(h["params"]["validation_patients"]),
         str(m["params"]["validation_patients"])),
        ("**Pretraining corpus**", "", ""),
        ("Source", f"{hp['sources']} public studies in curatedMetagenomicData",
         "Other participants of the same publicly released MSK cohort"),
        ("People (training / validation)", f"{hp['people']} ({hp['training']} / {hp['validation']})",
         f"{mp['people']} ({mp['training']} / {mp['validation']})"),
        ("Flagged as newborn in source metadata\u2074", f"{hp['newborn']} ({100 * hp['newborn'] / hp['people']:.1f}%)",
         "Not assessed"),
        ("Sampling days", f"{hp['sampling_days_total']}", f"{mp['sampling_days_total']}"),
        ("Sampling days per person", f"{mq(hp['sampling_days_per_person'])}; {rng(hp['sampling_days_per_person'])}",
         f"{mq(mp['sampling_days_per_person'])}; {rng(mp['sampling_days_per_person'])}"),
    ]
    lines = ["# Table 1. Cohorts", "", "| | HMP2 | MSK |", "|---|---|---|"]
    lines += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    lines += [
        "",
        "Values are median (interquartile range); range after the semicolon where shown. Visits are sampling days after "
        "same-day samples were merged. Forecasting-cohort patients have at least two history visits and at least one "
        "target visit. Pretraining people have at least two sampling days and do not overlap the forecasting cohort.",
        "",
        "¹ Median within patient, then summarized across patients.",
        "",
        "² Bray–Curtis dissimilarity of relative abundances in the model feature space, averaged within patient, "
        "then summarized across patients.",
        "",
        "\u00b3 Sampling days were derived from the recorded study week; "
        f"{hd['first_sampling_day_after_day0']} patients have their first retained sample after day 0.",
        "",
        "\u2074 A person is flagged when any of their stool samples in curatedMetagenomicData carries the age category "
        "\u2018newborn\u2019.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(OUT)


if __name__ == "__main__":
    main()
