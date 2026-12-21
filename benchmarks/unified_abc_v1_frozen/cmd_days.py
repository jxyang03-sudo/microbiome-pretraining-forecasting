"""Original sampling days of every cached cMD visit (the v2 cache re-bases later segments to week 0).

Replays the pool construction of data_v2.build with the same functions, checks that every composition equals the cache
and writes {segment id: [days_from_first_collection]} once. Nothing in the cache is changed.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
from . import provenance as P


def segments(samples):
    """[(day or None, composition)] -> [(days or None, compositions)], mirroring data_v2.group_days."""
    timed = [(d, x) for d, x in samples if d is not None]
    out = [(None, x[None, :]) for d, x in samples if d is None]
    days = sorted({d for d, _ in timed})
    for s in range(0, len(days), D.MAX_VISITS):
        part = days[s:s + D.MAX_VISITS]
        out.append((part, D.normalise(np.stack([np.mean([x for d, x in timed if d == day], 0) for day in part]))))
    return out


def replay(built):
    meta = D.read_cmd_metadata(D.CMD / "metadata.tsv")
    mrow = {(r["study_name"], r["sample_id"]): r for r in meta}
    tables = {p.name[:-7]: D.read_species(p) for p in sorted((D.CMD / "species").glob("*.tsv.gz"))}
    species = sorted({s for sp, _, _ in tables.values() for s in sp})
    if species != built["species"]:
        raise ValueError("Species union differs from the cache")
    index = {s: j for j, s in enumerate(species)}
    refs = []
    for study in (D.HMP2_STUDY, D.HOLDOUT):
        sp, _, x = tables[study]
        full = D.normalise(D.to_union(sp, x, index))
        refs.append(full[x.sum(1) > 0])
    ref, samples = np.concatenate(refs), {}
    for study in sorted(tables):
        if study in (D.HMP2_STUDY, D.HOLDOUT):
            continue
        sp, ids, x = tables[study]
        xs = D.normalise(D.to_union(sp, x, index))
        for i, sid in enumerate(ids):
            r = mrow.get((study, sid))
            if r is None or r["body_site"] != "stool" or x[i].sum() <= 0:
                continue
            d = r["days_from_first_collection"]
            samples.setdefault((study, r["subject_id"]), []).append((float(d) if d else None, xs[i]))
    keys = sorted(samples)
    dup = D.min_l1(np.stack([x for k in keys for _, x in samples[k]]), ref) < D.DEDUP_L1
    pos, days, cache = 0, {}, {p.pid: p for p in built["pool"]}
    for k in keys:
        items = samples[k]
        mask = dup[pos:pos + len(items)]
        pos += len(items)
        items = [it for it, m in zip(items, mask) if not m]
        for c, (d, x) in enumerate(segments(items)):
            pid = f"{k[0]}|{k[1]}|{c}"
            part = cache.pop(pid)
            if not np.array_equal(part.X.astype(np.float32), x.astype(np.float32)):
                raise ValueError("Replayed compositions differ from the cache")
            if d is None:
                days[pid] = None                    # explicitly undated; a missing key is always an error
                continue
            if any(v != round(v) for v in d) or not np.allclose((np.array(d) - d[0]) / 7, part.weeks, atol=1e-9):
                raise ValueError("Replayed days differ from the cache")
            days[pid] = [int(v) for v in d]
    if cache:
        raise ValueError("Cached sequences were not replayed")
    return days


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    built = D.load(D.BUILT)
    days = replay(built)
    P.write_json(a.output, {"cache": built["report"]["built_npz_sha256"], "days": days})
    dated = [v for v in days.values() if v is not None]
    print(len(days), "sequences;", len(dated), "dated;", sum(len(v) >= 2 for v in dated), "with at least two days;",
          sum(v[0] != 0 for v in dated if len(v) >= 2), "of them starting after day 0; sha256", P.sha(a.output))


if __name__ == "__main__":
    main()
