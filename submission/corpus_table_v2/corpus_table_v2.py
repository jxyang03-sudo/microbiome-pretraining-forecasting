"""Aggregate counts of the pretraining corpora: samples before same-day merging, and participant characteristics.

Read-only on the frozen inputs (benchmarks.<U1_PACKAGE>.cohorts, default unified_abc_v1_frozen) and on the raw cMD and
MSK tables that the frozen loaders read. Writes one aggregate JSON file, never overwritten. No person identifiers.

HMP2 pretraining corpus, per cMD study: the number of stool samples behind the sampling days of the corpus participants
(dated, non-zero, in the species tables), and the participants by cMD study_condition and by age_category (the distinct
values over the counted samples of a participant, joined by "; ").
The near-duplicate filter of the cache removed no sample (build report: dedup_removed 0, cache fc3174d1...), so every
dated stool sample on a sampling day of a corpus participant is counted.
MSK: the number of samples behind the sampling days of the pretraining-training, pretraining-validation and forecasting
participants.
Gates (else stop): for every person, the set of days of the counted samples equals the set of sampling days of the
frozen cohort; 1,709 HMP2 corpus participants (1,536 / 173) with 5,541 sampling days; MSK 792 / 140 / 210 participants.
Run from the project root: python -m submission.corpus_table_v2.corpus_table_v2
"""
from collections import Counter, defaultdict
import json
from pathlib import Path

OUT = Path("benchmarks/corpus_table_v2/corpus_table_v2.json")
EXPECT = {"HMP2 participants": 1709, "HMP2 training": 1536, "HMP2 validation": 173, "HMP2 sampling days": 5541,
          "MSK training": 792, "MSK validation": 140, "MSK forecasting": 210}
NOT_RECORDED = "not recorded"


def label(values):
    v = sorted({x.strip() for x in values if x and x.strip() and x.strip().upper() != "NA"})
    return "; ".join(v) if v else NOT_RECORDED


def person_days(person):
    return {int(d) for days, _ in person.segments.values() for d in days}


def cmd_samples(metadata, tables):
    """{study|subject: [(day, study_condition, age_category)]} for dated, non-zero stool samples in the species tables.

    metadata: rows with study_name, sample_id, subject_id, body_site, days_from_first_collection, study_condition,
    age_category. tables: {study: (sample ids, row sums)}.
    """
    mrow = {(r["study_name"], r["sample_id"]): r for r in metadata}
    out = defaultdict(list)
    for study, (ids, sums) in sorted(tables.items()):
        for sid, total in zip(ids, sums):
            r = mrow.get((study, sid))
            if r is None or r["body_site"] != "stool" or total <= 0 or not r["days_from_first_collection"]:
                continue
            d = float(r["days_from_first_collection"])
            out[f"{study}|{r['subject_id']}"].append((d, r["study_condition"], r["age_category"]))
    return out


def hmp2_rows(cohort, samples):
    rows = defaultdict(lambda: {"participants": 0, "sampling_days": 0, "samples": 0,
                                "study_condition": Counter(), "age_category": Counter()})
    for key, p in sorted(cohort.pool.items()):
        own = samples.get(key, [])
        days = person_days(p)
        if {int(d) for d, _, _ in own} != days or any(d != int(d) for d, _, _ in own):
            raise SystemExit("counted samples do not reproduce the sampling days of a corpus participant")
        r = rows[p.source]
        r["participants"] += 1
        r["sampling_days"] += len(days)
        r["samples"] += len(own)
        r["study_condition"][label(c for _, c, _ in own)] += 1
        r["age_category"][label(a for _, _, a in own)] += 1
    return {s: {**r, "study_condition": dict(sorted(r["study_condition"].items())),
                "age_category": dict(sorted(r["age_category"].items()))} for s, r in sorted(rows.items())}


def msk_counter(dates, counts):
    """make_cohort replacement for the MSK reader: {MSK|pid: [day of every sample with a non-zero count]}."""
    out = defaultdict(list)
    for sid, (pid, day) in dates.items():
        if sum(counts.get(sid, {}).values()) > 0:
            out["MSK|" + pid].append(int(day))
    return dict(out)


def msk_rows(cohort, samples):
    groups = {"training": [k for k in cohort.pool if k not in cohort.val],
              "validation": [k for k in cohort.pool if k in cohort.val], "forecasting": list(cohort.down)}
    out = {}
    for g, keys in groups.items():
        n_days = n_samples = 0
        for k in keys:
            p = cohort.pool.get(k) or cohort.down[k]
            days = person_days(p)
            if set(samples.get(k, [])) != days:
                raise SystemExit("counted samples do not reproduce the sampling days of an MSK participant")
            n_days += len(days)
            n_samples += len(samples[k])
        out[g] = {"participants": len(keys), "sampling_days": n_days, "samples": n_samples}
    return out


def check(h, m, n_training, n_validation):
    got = {"HMP2 participants": sum(r["participants"] for r in h.values()), "HMP2 training": n_training,
           "HMP2 validation": n_validation, "HMP2 sampling days": sum(r["sampling_days"] for r in h.values()),
           "MSK training": m["training"]["participants"], "MSK validation": m["validation"]["participants"],
           "MSK forecasting": m["forecasting"]["participants"]}
    if got != EXPECT:
        raise SystemExit(f"counts differ from the manuscript: {got}")
    return got


def main():
    from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
    from benchmarks.msk_validation_v1 import data as MD
    from benchmarks.hmp2_pretrain_v1_batch2.run import bind
    from submission.unified_abc_v1 import common as C

    K = C.module("cohorts")
    hmp2, msk = K.load("HMP2"), K.load("MSK")
    metadata = D.read_cmd_metadata(D.CMD / "metadata.tsv")
    tables = {}
    for p in sorted((D.CMD / "species").glob("*.tsv.gz")):
        study = p.name[:-7]
        if study in (D.HMP2_STUDY, D.HOLDOUT):
            continue
        _, ids, x = D.read_species(p)
        tables[study] = (ids, x.sum(1))
    h = hmp2_rows(hmp2, cmd_samples(metadata, tables))
    m = msk_rows(msk, bind(MD.read_msk, make_cohort=msk_counter)(Path("data/msk_allohct_16s_20261124"))[0])
    got = check(h, m, sum(1 for k in hmp2.pool if k not in hmp2.val), sum(1 for k in hmp2.pool if k in hmp2.val))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "x", encoding="utf-8") as f:
        json.dump({"note": "Aggregate counts of the pretraining corpora; no person identifiers.", "package": C.PACKAGE,
                   "gates": got, "HMP2 studies": h, "MSK groups": m}, f, indent=1)
    print("HMP2 samples", sum(r["samples"] for r in h.values()), "| MSK", json.dumps(m), "| written to", OUT)


if __name__ == "__main__":
    main()
