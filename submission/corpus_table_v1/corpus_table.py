"""Aggregate counts for Supplementary Table S14 (studies of the HMP2 pretraining corpus) and the feature panels.

Read-only on the frozen inputs (benchmarks.<U1_PACKAGE>.cohorts, default unified_abc_v1_frozen). Writes one aggregate
JSON file, never overwritten: per study of the HMP2 pretraining pool, the numbers of pretraining-training and
pretraining-validation participants, sampling days and newborn-flagged participants; and, for both cohorts, the composition of the feature panel (species, genus-level aggregates,
genera, residual). No person identifiers are written.
Gates (else stop): 25 studies, 1,709 participants (1,536 / 173), 823 newborn-flagged, 261 HMP2 and 153 MSK features.
Run from the project root: python -m submission.corpus_table_v1.corpus_table
"""
from collections import defaultdict
import json
from pathlib import Path

OUT = Path("benchmarks/corpus_table_v1/corpus_table.json")
EXPECT = {"studies": 25, "people": 1709, "training": 1536, "validation": 173, "newborn": 823, "HMP2": 261, "MSK": 153}


def study_rows(cohort):
    """{study: counts} from a Cohort-like object (pool of Person, val set)."""
    rows = defaultdict(lambda: {"training": 0, "validation": 0, "sampling_days": 0, "newborn": 0})
    for key, p in cohort.pool.items():
        r = rows[p.source]
        r["validation" if key in cohort.val else "training"] += 1
        r["sampling_days"] += sum(len(d) for d, _ in p.segments.values())
        r["newborn"] += int(bool(p.newborn))
    return dict(sorted(rows.items()))


def panel(names):
    kinds = {"species": 0, "genus_aggregate": 0, "genus": 0, "residual": 0}
    for n in names:
        if n == "other":
            kinds["residual"] += 1
        elif n.endswith("|aggregated_rare"):
            kinds["genus_aggregate"] += 1
        elif n.split("|")[-1].startswith("s__"):
            kinds["species"] += 1
        else:
            kinds["genus"] += 1
    return kinds


def check(rows, panels):
    got = {"studies": len(rows), "people": sum(r["training"] + r["validation"] for r in rows.values()),
           "training": sum(r["training"] for r in rows.values()), "validation": sum(r["validation"] for r in rows.values()),
           "newborn": sum(r["newborn"] for r in rows.values()), "HMP2": sum(panels["HMP2"].values()),
           "MSK": sum(panels["MSK"].values())}
    if got != EXPECT:
        raise SystemExit(f"counts differ from the manuscript: {got}")
    h, m = panels["HMP2"], panels["MSK"]
    if h["genus"] or h["residual"] != 1 or m["species"] or m["genus_aggregate"] or m["residual"] != 1:
        raise SystemExit(f"feature names were not classified as expected: {panels}")


def main():
    from submission.unified_abc_v1 import common as C
    K = C.module("cohorts")
    hmp2, msk = K.load("HMP2"), K.load("MSK")
    rows = study_rows(hmp2)
    panels = {name: panel(K.fit_space(c).names) for name, c in (("HMP2", hmp2), ("MSK", msk))}
    check(rows, panels)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x", encoding="utf-8") as f:
        json.dump({"note": "Aggregate counts for Supplementary Table S14 and the feature panels; no person identifiers.",
                   "package": C.PACKAGE, "studies": rows, "panels": panels}, f, indent=1)
    print(json.dumps(panels), len(rows), "studies written to", OUT)


if __name__ == "__main__":
    main()
