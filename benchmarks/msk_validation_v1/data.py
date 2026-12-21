"""Independent inputs, taxonomic mapping and participant-level preprocessing."""
import csv
import re
from collections import defaultdict

import numpy as np

from benchmarks.hmp2_extpretrain_v2 import data_v2 as V
from benchmarks.hmp2_pretrain_v1.data import Participant, Preprocessor

from .inputs import FILES, verify

BLOCKED = {V.HMP2_STUDY.casefold(), V.HOLDOUT.casefold(), "ibdmdb", "hmp2"}
BLOCKED_PROJECTS = {"PRJNA398089", "PRJNA389280", "PRJNA385949"}
ACCESSION = re.compile(r"\b(?:PRJ(?:NA|EB|DB)\d+|SAM(?:N|EA|D)\d+|[SED]RR\d+)\b", re.I)
UNKNOWN = "unclassified"


def rows(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream, delimiter=delimiter)


def genus(name):
    name = name.strip().removeprefix("g__").strip().casefold()
    return name if name not in {"", "na", "nan", "unknown", "unclassified", "unassigned", "other"} else UNKNOWN


def eligible_samples(samples, transplants):
    dates = defaultdict(set)
    for row in transplants:
        dates[row["PatientID"]].add(int(row["TimepointOfTransplant"]))
    result = {}
    seen = {}
    for row in samples:
        sample, pid, time = row["SampleID"], row["PatientID"], int(row["Timepoint"])
        if seen.setdefault(sample, (pid, time)) != (pid, time):
            raise ValueError("Conflicting MSK sample metadata")
        if pid not in dates:
            continue
        first, *later = sorted(dates[pid])
        day = time - first
        if -30 <= day <= 84 and (not later or time < later[0]):
            result[sample] = (pid, day)
    return result


def make_cohort(sample_dates, counts):
    days = defaultdict(lambda: defaultdict(list))
    for sample, (pid, day) in sample_dates.items():
        counts_for_sample = counts.get(sample, {})
        if not counts_for_sample:
            continue
        total = sum(counts_for_sample.values())
        if total > 0:
            days[pid][day].append({name: value / total for name, value in counts_for_sample.items()})
    cohort = {}
    for pid, part in sorted(days.items()):
        if sum(d <= 28 for d in part) < 2 or not any(d >= 29 for d in part):
            continue
        merged = []
        for day, samples in sorted(part.items()):
            composition = defaultdict(float)
            for sample in samples:
                for name, fraction in sample.items():
                    composition[name] += fraction / len(samples)
            merged.append((day, dict(composition)))
        cohort["MSK|" + pid] = merged
    return cohort


def read_msk(root):
    verify(root)
    samples = list(rows(root / FILES[33076496]))
    dates = eligible_samples(samples, rows(root / FILES[26770931]))
    taxonomy = {}
    for row in rows(root / FILES[26770997]):
        name = genus(row["Genus"])
        if taxonomy.setdefault(row["ASV"], name) != name:
            raise ValueError("Conflicting ASV taxonomy")
    counts = defaultdict(lambda: defaultdict(int))
    for row in rows(root / FILES[26393788]):
        if row["SampleID"] in dates:
            count = int(row["Count"])
            if count < 0:
                raise ValueError("Negative ASV count")
            counts[row["SampleID"]][taxonomy.get(row["ASV"], UNKNOWN)] += count
    return make_cohort(dates, counts), samples, taxonomy


def accessions(record):
    return {match.upper() for value in record.values() for match in ACCESSION.findall(value or "")}


def msk_identifiers(samples):
    """Every BioProject, BioSample and run accession recorded in the public MSK sample table."""
    ids = set().union(*(accessions(row) for row in samples))
    if not any(i.startswith("PRJ") for i in ids) or not any(re.fullmatch(r"[SED]RR\d+", i) for i in ids):
        raise ValueError("MSK sample table lacks project or run accessions")
    return ids


def check_pool_exclusion(pool_studies, accession_rows, msk_ids):
    """Study-level check, stricter than per sample: no identifier of any sample in any pool study may match MSK.

    The table holds cMD 3.21.8 `NCBI_accession` values (run accessions) by study, sample and subject.
    """
    blocked = {s for s in pool_studies if s.casefold() in BLOCKED}
    if blocked:
        raise ValueError("Held-out study in the external pool")
    seen, ids, samples, without = set(), set(), 0, 0
    for row in accession_rows:
        if row["study_name"] not in pool_studies:
            continue
        seen.add(row["study_name"])
        found = accessions({"NCBI_accession": row["NCBI_accession"]})
        samples += 1
        without += not found
        ids |= found
    if pool_studies - seen:
        raise ValueError("Pool study absent from the accession table")
    shared = ids & (msk_ids | BLOCKED_PROJECTS)
    if shared:
        raise ValueError(f"{len(shared)} external identifiers match MSK or held-out projects")
    return {"pool_studies": len(pool_studies), "pool_study_samples_checked": samples,
            "pool_study_samples_without_accession": without, "pool_identifiers": len(ids),
            "msk_identifiers": len(msk_ids), "shared_identifiers": 0}


def lineage_genus(lineage):
    return genus(next((part for part in lineage.split("|") if part.startswith("g__")), ""))


def read_external(cache, accession_rows, msk_ids):
    """The verified v2 external pool, summed from species to genus. Times, sequences, the adult flag and the
    pretraining validation split are those of the v2 cache; abundances are normalised species relative abundances."""
    built = V.load(cache)
    names = built["species"]
    external_taxonomy = {name: lineage_genus(name) for name in names}
    genera = sorted(set(external_taxonomy.values()))
    column = {g: j for j, g in enumerate(genera)}
    A = np.zeros((len(names), len(genera)))
    for j, name in enumerate(names):
        A[j, column[external_taxonomy[name]]] = 1.0
    studies = {subject.split("|", 1)[0] for subject in built["pool_subject"]}
    report = check_pool_exclusion(studies, accession_rows, msk_ids)
    sequences = []
    for part, subject, adult in zip(built["pool"], built["pool_subject"], built["pool_adult"], strict=True):
        Y = part.X @ A
        if not np.isfinite(Y).all() or (Y < 0).any() or not np.allclose(Y.sum(1), 1.0, atol=1e-5):
            raise ValueError("Malformed external composition")
        sequences.append({"pid": part.pid, "subject": subject, "weeks": part.weeks, "Y": Y,
                          "adult": adult, "val": built["pool_val"][part.pid]})
    if not sequences:
        raise ValueError("Empty external pool")
    report.update(pool_cache_sha256=built["report"]["built_npz_sha256"], pool_sequences=len(sequences),
                  pool_samples=int(sum(len(s["weeks"]) for s in sequences)))
    return {"genera": genera, "sequences": sequences}, external_taxonomy, report


class GenusSpace(Preprocessor):
    """v1 CLR and scaling with a fixed all-other column and external-only genus selection."""

    def fit_external(self, pool):
        genera, sequences = pool["genera"], pool["sequences"]
        self.genera = sorted(g for g in genera if g != UNKNOWN)
        detected = defaultdict(lambda: np.zeros(len(genera), bool))
        for item in sequences:
            detected[item["subject"]] |= (item["Y"] > 0).any(0)
        prevalence = np.stack(list(detected.values())).sum(0)
        n = len(detected)
        self.names = [g for j, g in enumerate(genera) if g != UNKNOWN and 10 * prevalence[j] >= n] + ["other"]
        self.index = {g: j for j, g in enumerate(self.names)}
        self.pool_map = np.zeros((len(genera), len(self.names)))
        for j, g in enumerate(genera):
            self.pool_map[j, self.index.get(g, len(self.names) - 1)] = 1.0
        self.M = np.eye(len(self.names))
        raw = np.concatenate([item["Y"] @ self.pool_map for item in sequences])
        self.eps = 0.5 * float(raw[raw > 0].min())
        clr = self._clr(raw)
        self.mean = clr.mean(0)
        sd = clr.std(0)
        self.sd = np.where(sd > 1e-6, sd, 1.0)
        self.n_fit_subjects = n
        return self

    def vector(self, composition):
        row = np.zeros(len(self.names))
        for g, value in composition.items():
            row[self.index.get(g, len(row) - 1)] += value
        return row

    def msk(self, cohort):
        mapped = set(self.genera)
        parts, masses = {}, []
        for pid, visits in cohort.items():
            masses.extend(sum(value for g, value in row.items() if g in mapped) for _, row in visits)
            parts[pid] = Participant(pid, "MSK", [day / 7 for day, _ in visits],
                                     np.stack([self.vector(row) for _, row in visits]))
        return parts, {"eligible_patients": len(parts), "eligible_patient_days": len(masses),
                       "mean_mappable_mass": float(np.mean(masses)) if masses else None,
                       "median_mappable_mass": float(np.median(masses)) if masses else None}

    def external(self, pool):
        parts, tr, va, adult = {}, [], [], set()
        for item in pool["sequences"]:
            parts[item["pid"]] = Participant(item["pid"], "external", item["weeks"], item["Y"] @ self.pool_map)
            (va if item["val"] else tr).append(item["pid"])
            if item["adult"]:
                adult.add(item["pid"])
        return parts, {"all": (tr, va), "adult": ([p for p in tr if p in adult], [p for p in va if p in adult]),
                       "shuf": (tr, va)}
