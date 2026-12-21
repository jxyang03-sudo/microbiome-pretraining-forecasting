"""Mapping of input taxa to model features, with participant-level detection in the pretraining-training participants.

Revised after a static code review on 2026-12-18: input-count and completeness gates, threshold flags, cohort-specific reason wording, staged writing of the two
outputs. The algorithm is unchanged.

Read-only on the frozen run (benchmarks.<U1_PACKAGE>, default unified_abc_v1_frozen): each cohort is loaded with the
frozen loader, and the accepted feature space is read and checked with the frozen `freeze.verify` (cohort content, code,
environment and space file against the manifest; this reads the cohort data, downstream observations included, for the
integrity check only). Its digest must equal the `transform` recorded in the frozen Scratch audits of both models
(repeat 0, fold 0, seed 0), as for Table 1. The export uses the frozen space; a refit is only compared with it (feature
names and aggregation matrix must be equal, else stop). No prediction, loss or network is computed.

Output (internal, aggregates only, no person, sample or day), in benchmarks/feature_map_v1/result/: one CSV row per input
column of the frozen aggregation matrix M (HMP2: the species of the cMD union; MSK: the normalized genus labels,
including placeholders such as g__unclassified), with the model feature it is assigned to, and one JSON summary. A public
version without exact counts is to be derived later from the verified CSV. Nothing is overwritten: both files are written
to a fresh staging directory, read back and checked, and the directory is then renamed to result/.

Columns:
- cohort; input_index (1-based row of M within the cohort); input_name (frozen string);
- feature_index (1-based model column within the cohort), feature_name (frozen output name), feature_type (species,
  genus-level pool of rare species, genus, residual), n_members (input columns of that feature, not ASVs or people);
- n_train (pretraining-training participants, the people the space was fitted on);
- n_detected_input, prevalence_input, input_meets_threshold: participants with a value > 0 for the input at any retained
  visit (raw composition, before the pseudocount), that number divided by n_train, and whether it is >= 10%;
- n_detected_feature, prevalence_feature, feature_meets_threshold: the same for the feature, a participant counting once
  if any member was detected (union over members, not a sum);
- assignment_reason (see REASONS).
Gates (else stop, before any file is written): M is 0/1 with exactly one 1 per row; input columns 1,674 (HMP2) and 417
(MSK), every input and every feature represented, names unique; widths and feature types as in the manuscript (HMP2 261 =
231 species + 29 pools + residual; MSK 153 = 152 genera + residual); n_train = 1,536 and 792 = space.n_people; every
assignment follows the fitting rule (mean over people >= 0.10, as in Space.fit) applied to the counted detections.
Run from the project root: python -B -m submission.feature_map_v1.feature_map_v1
"""
import csv
import json
import os
from pathlib import Path

import numpy as np

OUT = Path("benchmarks/feature_map_v1")
RESULT, CSV_NAME, JSON_NAME = "result", "feature_map_v1.csv", "feature_map_v1_summary.json"
PREVALENCE = 0.10
EXPECT = {"HMP2": {"inputs": 1674, "width": 261, "n_train": 1536,
                   "types": {"species": 231, "genus-level pool of rare species": 29, "residual": 1}},
          "MSK": {"inputs": 417, "width": 153, "n_train": 792, "types": {"genus": 152, "residual": 1}}}
AGG, RESIDUAL = "|aggregated_rare", "other"
POOL_TYPE = "genus-level pool of rare species"
FIELDS = ["cohort", "input_index", "input_name", "feature_index", "feature_name", "feature_type", "n_members", "n_train",
          "n_detected_input", "prevalence_input", "input_meets_threshold", "n_detected_feature", "prevalence_feature",
          "feature_meets_threshold", "assignment_reason"]
REASONS = {"kept": "Retained as an individual feature",
           "pooled": "Pooled with other rare species sharing the same genus label",
           "rare_HMP2": "Residual: both the species and its rare-species pool fell below 10%",
           "rare_MSK": "Residual: genus prevalence below 10%",
           "forced": "Residual: missing or unusable genus assignment"}


def detection(people):
    """(people x inputs) bool: detected (> 0) at any retained visit of any segment; as in Space.fit."""
    return np.stack([np.any([np.any(np.asarray(x) > 0, axis=0) for _, x in p.segments.values()], axis=0)
                     for p in people])


def column_of(M):
    M = np.asarray(M)
    if M.ndim != 2 or not np.isin(M, (0.0, 1.0)).all() or not (M.sum(1) == 1).all():
        raise SystemExit("the aggregation matrix is not a 0/1 assignment with one feature per input")
    return M.argmax(1)


def feature_type(cohort, name):
    if name == RESIDUAL:
        return "residual"
    if name.endswith(AGG):
        return POOL_TYPE
    return "species" if cohort == "HMP2" else "genus"


def rows_for(cohort, features, names, M, det, force_other, genus_of):
    """CSV rows; stops if an assignment does not follow the fitting rule."""
    det = np.asarray(det)
    if det.ndim != 2 or det.dtype != bool or det.shape[0] == 0 or det.shape[1] != len(features):
        raise SystemExit(f"{cohort}: the detection table does not match the inputs")
    col = column_of(M)
    if len(features) != len(col) or len(names) != np.asarray(M).shape[1] or names[-1] != RESIDUAL:
        raise SystemExit(f"{cohort}: shapes or names of the aggregation do not match")
    n = det.shape[0]
    d_in = det.sum(0)
    hit = det.astype(float) @ np.asarray(M) > 0                     # (people x features): any member detected
    d_feat = hit.sum(0)
    # the threshold is applied exactly as in Space.fit: mean over people >= PREVALENCE
    common_in, common_feat = det.mean(0) >= PREVALENCE, hit.mean(0) >= PREVALENCE
    members = np.bincount(col, minlength=len(names))
    out = []
    for j, (f, c) in enumerate(zip(features, col)):
        name, kind = names[c], feature_type(cohort, names[c])
        forced, common = f in force_other, bool(common_in[j])
        if kind in ("species", "genus"):
            ok, reason = (not forced and common and name == f and members[c] == 1), "kept"
        elif kind == POOL_TYPE:
            ok, reason = (not forced and not common and name == genus_of(f) + AGG and common_feat[c]), "pooled"
        elif forced:
            ok, reason = True, "forced"
        else:
            # rare, allowed, and its genus pool (all rare allowed inputs of that genus) below the threshold
            pool = [k for k, g in enumerate(features) if g not in force_other and not common_in[k]
                    and genus_of(g) == genus_of(f)]
            ok, reason = (not common and det[:, pool].any(1).mean() < PREVALENCE), "rare_" + cohort
        if not ok:
            raise SystemExit(f"{cohort}: input {j + 1} is not assigned as the fitting rule gives")
        out.append({"cohort": cohort, "input_index": j + 1, "input_name": f, "feature_index": int(c) + 1,
                    "feature_name": name, "feature_type": kind, "n_members": int(members[c]), "n_train": n,
                    "n_detected_input": int(d_in[j]), "prevalence_input": f"{d_in[j] / n:.4f}",
                    "input_meets_threshold": "yes" if common else "no",
                    "n_detected_feature": int(d_feat[c]), "prevalence_feature": f"{d_feat[c] / n:.4f}",
                    "feature_meets_threshold": "yes" if common_feat[c] else "no",
                    "assignment_reason": REASONS[reason]})
    return out


def summarize(cohort, rows, names, expect=EXPECT):
    want = expect[cohort]
    if [r["input_index"] for r in rows] != list(range(1, want["inputs"] + 1)):
        raise SystemExit(f"{cohort}: incomplete or misordered input rows")
    if {r["feature_index"] for r in rows} != set(range(1, len(names) + 1)):
        raise SystemExit(f"{cohort}: some model features are not represented")
    if len(set(names)) != len(names) or len({r["input_name"] for r in rows}) != want["inputs"]:
        raise SystemExit(f"{cohort}: duplicate names")
    types = {}
    for name in names:
        k = feature_type(cohort, name)
        types[k] = types.get(k, 0) + 1
    if len(names) != want["width"] or types != want["types"] or {r["n_train"] for r in rows} != {want["n_train"]}:
        raise SystemExit(f"{cohort}: features {len(names)} {types} differ from the manuscript")
    reasons = {}
    for r in rows:
        reasons[r["assignment_reason"]] = reasons.get(r["assignment_reason"], 0) + 1
    return {"inputs": len(rows), "features": len(names), "feature_types": types, "inputs_by_reason": reasons,
            "n_train": want["n_train"]}


def export_cohort(name, cohort, space, audit_transforms, refit, genus_of, expect=EXPECT):
    """Rows and summary of one cohort from the frozen space; every gate runs before anything is written."""
    if set(audit_transforms) != {space.digest()}:
        raise SystemExit(f"{name}: the accepted feature space differs from the frozen audits")
    if refit.names != space.names or not np.array_equal(refit.M, space.M):
        raise SystemExit(f"{name}: a refit does not reproduce the frozen names and aggregation matrix")
    people = [cohort.pool[k] for k in sorted(cohort.train)]
    if len(people) != space.n_people:
        raise SystemExit(f"{name}: training participant count differs from space.n_people")
    rows = rows_for(name, list(cohort.features), list(space.names), space.M, detection(people),
                    set(cohort.force_other), genus_of)
    return rows, {**summarize(name, rows, list(space.names), expect), "transform_digest": space.digest()}


def write_outputs(out_dir, rows, meta):
    """Write both files to a fresh staging directory, read them back, then rename it to result/ (never overwritten)."""
    out_dir = Path(out_dir)
    final = out_dir / RESULT
    if final.exists():
        raise SystemExit("refusing to overwrite the outputs")
    stage = out_dir / f".staging_{os.getpid()}"
    stage.mkdir(mode=0o700)                                         # fails if it exists
    with open(stage / CSV_NAME, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    with open(stage / JSON_NAME, "x", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)
    with open(stage / CSV_NAME, encoding="utf-8", newline="") as f:
        back = list(csv.DictReader(f))
    total = json.loads((stage / JSON_NAME).read_text(encoding="utf-8"))
    if len(back) != len(rows) or sum(c["inputs"] for c in total["cohorts"].values()) != len(rows):
        raise SystemExit(f"the staged outputs are inconsistent; left in {stage}")
    if final.exists():
        raise SystemExit(f"result/ appeared during the run; staged outputs left in {stage}")
    os.rename(stage, final)
    return final


def main():
    from benchmarks.hmp2_pretrain_v1.data import genus_of
    from submission.unified_abc_v1 import common as C

    K, FZ = C.module("cohorts"), C.module("freeze")
    if (OUT / RESULT).exists():
        raise SystemExit("refusing to overwrite the outputs")
    all_rows, summary = [], {}
    for name in ("HMP2", "MSK"):
        cohort = K.load(name)
        manifest, space = FZ.verify(C.ROOT, name, cohort)
        audits = [json.loads((C.ROOT / "downstream" / f"{name}_{m}_r0_f0_scratch_0" / "audit.json")
                             .read_text(encoding="utf-8"))["transform"] for m in ("M2", "TPG")]
        rows, s = export_cohort(name, cohort, space, audits, K.fit_space(cohort), genus_of)
        summary[name] = {**s, "space_file_sha256": manifest["space"]}
        all_rows += rows
    meta = {"note": "Internal aggregates; no person, sample or day.", "package": C.PACKAGE,
            "prevalence_threshold": PREVALENCE, "reasons": REASONS, "cohorts": summary}
    final = write_outputs(OUT, all_rows, meta)
    print(json.dumps(summary), "| written to", final)


if __name__ == "__main__":
    main()
