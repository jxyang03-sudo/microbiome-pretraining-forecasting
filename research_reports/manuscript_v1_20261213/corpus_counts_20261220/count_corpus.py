"""Read-only counts of the Paper 1 pretraining corpora, using the frozen package. Writes nothing."""
import json
from collections import Counter, defaultdict

from benchmarks.hmp2_extpretrain_v2 import data_v2 as D
from benchmarks.unified_abc_v1_frozen import cohorts as C
from benchmarks.unified_abc_v1_frozen import core as K

out = {}

# cMD metadata as a whole (stool only)
meta = [m for m in D.read_cmd_metadata(D.CMD / "metadata.tsv") if m["body_site"] == "stool"]
subj = defaultdict(list)
for m in meta:
    subj[(m["study_name"], m["subject_id"])].append(m)
out["cmd_stool_all"] = {"studies": len({m["study_name"] for m in meta}), "samples": len(meta), "subjects": len(subj)}
held = (D.HMP2_STUDY, D.HOLDOUT)
cand = {k: v for k, v in subj.items() if k[0] not in held}
out["cmd_stool_candidates"] = {"studies": len({k[0] for k in cand}), "samples": sum(len(v) for v in cand.values()),
                               "subjects": len(cand),
                               "subjects_one_sample": sum(len(v) == 1 for v in cand.values())}

# the cache the corpus was built from
built = D.load(D.BUILT)
frozen = json.loads(C.DAYS_FILE.read_text(encoding="utf-8"))["days"]
per = defaultdict(lambda: {"dated": set(), "undated": 0})
for part, owner in zip(built["pool"], built["pool_subject"], strict=True):
    d = frozen[part.pid]
    if d is None:
        per[owner]["undated"] += len(part.weeks)
    else:
        per[owner]["dated"] |= set(int(x) for x in d)
cat = Counter()
for o, v in per.items():
    nd, nu = len(v["dated"]), v["undated"]
    cat["eligible >=2 dated days" if nd >= 2 else ("one visit in total" if nd + nu == 1 else
        ("several visits, all or all but one undated" if nd + nu >= 2 else "none"))] += 1
studies_all = {o.split("|", 1)[0] for o in per}
studies_elig = {o.split("|", 1)[0] for o, v in per.items() if len(v["dated"]) >= 2}
studies_any_dated = {o.split("|", 1)[0] for o, v in per.items() if len(v["dated"]) >= 1}
out["cache_pool"] = {"owners": len(per), "studies": len(studies_all), "categories": dict(cat),
                     "studies_with_eligible": len(studies_elig), "studies_with_any_dated_visit": len(studies_any_dated),
                     "studies_without_eligible": len(studies_all - studies_elig),
                     "studies_without_any_dated_visit": len(studies_all - studies_any_dated)}


def corpus(c):
    def describe(people):
        n = Counter()
        for k in people:
            segs = c.pool[k].segments
            longest = max(len(d) for d, _ in segs.values())
            has_pair = any(K.pairs([int(x) for x in d], c.params.b_window) for d, _ in segs.values())
            n["people"] += 1
            n["longest segment = 2 visits"] += longest == 2
            n["longest segment >= 3 visits"] += longest >= 3
            n[">= 3 visits but no admissible pair"] += (longest >= 3) and not has_pair
            n["comparison B (has admissible pair)"] += has_pair
        return dict(n)
    return {"b_window": list(c.params.b_window), "train": describe(sorted(c.train)), "val": describe(sorted(c.val)),
            "studies": len({p.source for p in c.pool.values()})}


out["HMP2"] = corpus(C.load_hmp2())
out["MSK"] = corpus(C.load_msk())
print(json.dumps(out, indent=1))
