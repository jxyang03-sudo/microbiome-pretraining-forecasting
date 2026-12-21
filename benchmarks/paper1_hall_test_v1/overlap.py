"""Compare HallAB with the actual HMP2 and pretraining populations. No identity inference."""
import csv
import gzip
from collections import defaultdict

import numpy as np

from .panel import require, checked, frozen, compositions

META_SHA = "d3af5cc96de4270425731f36fd7b2b0cde410982cecc0ade7a45e74c3d93e56f"
ACC_SHA = "3b7677f0ed5b3277d4d3f29dadfd37948ea5effb77db56ce7275e3dd62ff5f1c"
HMP_SHA = "656b7bd97660ddb875548805e30bede31f2d1208293f7170d2d5755e33862ec9"


def near(a, b, threshold=.01):
    # Grouping features gives a lower bound by the triangle inequality.
    # Recheck all candidates on the complete input space, including dominated pairs.
    for x in (a, b):
        compositions(x)
    a, b = [x.astype(float) / x.astype(float).sum(1, keepdims=True) for x in (a, b)]
    require(a.shape[1] == b.shape[1] and len(a) and len(b), "Invalid comparison")
    bins = np.arange(0, a.shape[1], 32)
    ba, bb = (np.add.reduceat(x, bins, axis=1) for x in (a, b))
    count = exact = 0
    for x, z in zip(a, ba):
        cand = np.where(np.abs(bb-z).sum(1) < threshold + 1e-10)[0]
        for i in range(0, len(cand), 128):
            dist = np.abs(b[cand[i:i+128]] - x).sum(1)
            count += int((dist < threshold).sum())
            exact += int((dist == 0).sum())
    return {"near_pairs": count, "exact_pairs": exact}


def coverage(keys, ids, acc):
    require(len(keys) > 0, "Empty identity group")
    found = {x for k in keys for x in acc.get(k, ())}
    missing = sum(not acc.get(k) for k in keys)
    return dict(people=len(keys), sample_ids=len(ids), accessions=len(found),
                people_without_accession=missing, fraction_without_accession=missing/len(keys))


def screen(cohort, cache):
    from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
    C, F = frozen.module("cohorts"), frozen.module("freeze")
    checked(F.ACCESSIONS, ACC_SHA)
    acc = F.accessions()
    tables = D.CMD / "species"
    original = cache["hallab_pid"].tolist()
    require(len(original) == 31 and all(k.startswith("HallAB|") for k in original), "Malformed HallAB keys")
    hall = {D.HOLDOUT + "|" + k.removeprefix("HallAB|") for k in original}
    require(len(hall) == 31 and list(cohort.features) == cache["species"].tolist(), "Wrong HallAB identities")
    groups = dict(downstream=set(cohort.down), training=cohort.train, validation=cohort.val)
    require([len(x) for x in groups.values()] == [130, 1536, 173], "Unexpected HMP2 populations")
    samples = defaultdict(set)
    with checked(D.CMD / "metadata.tsv", META_SHA).open(encoding="utf-8", newline="") as f:
        for rec in csv.DictReader(f, delimiter="\t"):
            if rec["body_site"] == "stool":
                samples[rec["study_name"]+"|"+rec["subject_id"]].add(rec["sample_id"])
    def sample_set(keys):
        require(all(samples[k] and "" not in samples[k] for k in keys), "Unmapped sample identifiers")
        return {v for k in keys for v in samples[k]}

    # HMP2 cMD metadata is one sample short. Use the actual profile-table header.
    with gzip.open(tables / (D.HMP2_STUDY+".tsv.gz"), "rt", encoding="utf-8") as f:
        header = next(csv.reader(f, delimiter="\t"))[1:]
    down_ids = set(header)
    require(len(header) == len(down_ids) == 1628 and "" not in down_ids, "HMP2 sample header mismatch")
    # HMP2 patient IDs come from the official file, not the cMD subject column.
    with checked(D.HMP2_META, HMP_SHA).open(encoding="utf-8", errors="replace", newline="") as f:
        owners = {r["External ID"]: D.HMP2_STUDY+"|"+r["Participant ID"] for r in csv.DictReader(f)
                  if r["data_type"] == "metagenomics" and r["External ID"] in down_ids}
    require(set(cohort.down) == set(owners.values()) and set(owners) == down_ids, "Unlinked HMP2 participants")
    # Follow the sample crosswalk rather than assuming names coincide across exports.
    mapped = defaultdict(set)
    for k, ids in samples.items():
        if k.startswith(D.HMP2_STUDY+"|") and acc.get(k):
            people = {owners[v] for v in ids if v in owners}
            require(len(people) == 1, "Ambiguous HMP2 accession ownership")
            mapped[next(iter(people))].update(acc[k])
    require(not any(v and k not in samples for k,v in acc.items() if k.startswith(D.HMP2_STUDY+"|")),
            "Unlinked HMP2 accession")
    for k in cohort.down:
        acc[k] = mapped[k]
    hall_ids = sample_set(hall)
    hall_acc = {x for k in hall for x in acc.get(k, ())}
    # Use all retained HallAB visits, checking raw cache rows and day-merged rows.
    off, weeks, raw = cache["hallab_off"], cache["hallab_w"], cache["hallab_X"].astype(float)
    compositions(raw)
    K = frozen.module("core")
    merged = np.concatenate([C.merge_days([K.rnd(7*w) for w in weeks[a:b]], raw[a:b])[1]
                             for a,b in zip(off, off[1:])])
    rows = merged if len(merged) == len(raw) else np.concatenate((merged, raw))
    result = {"hall": coverage(hall, hall_ids, acc), "groups": {}, "pass": True,
              "scope": "All cached HallAB people. Sample IDs cover source stool records. "
                       "Missing accessions limit linkage. Nonmatches cannot rule out shared participants."}
    for name, keys in groups.items():
        ids = down_ids if name == "downstream" else sample_set(keys)
        other = {v for k in keys for v in acc.get(k, ())}
        bank = cohort.down if name == "downstream" else cohort.pool
        profiles = np.concatenate([x for k in sorted(keys) for _, x in bank[k].segments.values()])
        if name == "downstream" and len(cache["hmp2_X"]) != len(profiles):
            # Also check same-day visits that would otherwise be compared only after averaging.
            profiles = np.concatenate((profiles, cache["hmp2_X"]))
        hits = near(rows, profiles)
        hits.update(shared_accessions=len(hall_acc & other), shared_sample_ids=len(hall_ids & ids))
        result["groups"][name] = dict(**coverage(keys, ids, acc), **hits)
        if any(hits.values()):
            result["pass"] = False
    return result
