"""Additional files for manuscript v32: the new mapping of input taxa to model features, and renumbering.

The mapping is cited first in the Methods (feature space), before the curatedMetagenomicData resource manifest, so it
becomes Additional file 4 and the manifest becomes Additional file 5 (byte-identical to additional_files_v2/
Additional_file_4.csv). Additional files 2 and 3 are byte-identical copies of additional_files_v2.

Additional file 4 (public) is derived from the verified internal export research_reports/feature_map_v1_20261218/
feature_map_v1.csv (cluster job 41858077, frozen feature spaces; SHA-256 checked). Exact detection counts and
prevalences are left out (many inputs were detected in 1-4 participants, and a prevalence times the known denominator
returns the count); the public file keeps the mapping, the member count, the denominator, whether the input and the
feature reached the 10% detection threshold, and the assignment reason. Checks: inputs hash-checked; 1,674 HMP2 and 417
MSK rows in the original order; every model feature (261 and 153) represented; the dropped columns are absent; every
public cell equals the internal cell. Outputs go to additional_files_v3/ and are never overwritten.
"""
import csv
import hashlib
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
INTERNAL = HERE.parent / "feature_map_v1_20261218" / "feature_map_v1.csv"
V2 = HERE / "additional_files_v2"
OUT = HERE / "additional_files_v3"
HASHES = {INTERNAL: "8b8ee251ff0f1f56beac88c301be276a2e852f85c7fd157cd5cf87c88dd6953c",
          V2 / "Additional_file_2.xlsx": "fcaf3ddbc7918ae688cdae731995033701b19e6ddced8517b97445e376e64aed",
          V2 / "Additional_file_3.xlsx": "8536cff63ccbbf6a08c6a5b778c5317734a02d43a9ddd036c0f4d3ea2b02cae9",
          V2 / "Additional_file_4.csv": "19d3b2d394b409cc29db2605916bcfc788f0e48abe6d7a8b926b1409e9a58474"}
PUBLIC = ["cohort", "input_index", "input_name", "feature_index", "feature_name", "feature_type", "n_members", "n_train",
          "input_meets_threshold", "feature_meets_threshold", "assignment_reason"]
DROPPED = ["n_detected_input", "prevalence_input", "n_detected_feature", "prevalence_feature"]
EXPECT = {"HMP2": (1674, 261), "MSK": (417, 153)}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    for p, h in HASHES.items():
        if sha(p) != h:
            sys.exit(f"input changed: {p}")
    if OUT.exists():
        sys.exit(f"{OUT} exists")
    with open(INTERNAL, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if any(c not in rows[0] for c in PUBLIC + DROPPED):
        sys.exit("unexpected internal columns")
    for c, (n_in, n_feat) in EXPECT.items():
        rs = [r for r in rows if r["cohort"] == c]
        if [int(r["input_index"]) for r in rs] != list(range(1, n_in + 1)) or \
                {int(r["feature_index"]) for r in rs} != set(range(1, n_feat + 1)):
            sys.exit(f"{c}: rows or features incomplete")
    OUT.mkdir()
    for name in ("Additional_file_2.xlsx", "Additional_file_3.xlsx"):
        shutil.copyfile(V2 / name, OUT / name)
    shutil.copyfile(V2 / "Additional_file_4.csv", OUT / "Additional_file_5.csv")
    target = OUT / "Additional_file_4.csv"
    with open(target, "x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, PUBLIC, lineterminator="\n")
        w.writeheader()
        w.writerows({k: r[k] for k in PUBLIC} for r in rows)
    with open(target, encoding="utf-8", newline="") as f:
        back = list(csv.DictReader(f))
    if list(back[0]) != PUBLIC or len(back) != len(rows) or any(b[k] != r[k] for b, r in zip(back, rows) for k in PUBLIC):
        sys.exit("the public file does not reproduce the internal cells")
    for name, src in (("Additional_file_2.xlsx", V2 / "Additional_file_2.xlsx"),
                      ("Additional_file_3.xlsx", V2 / "Additional_file_3.xlsx"),
                      ("Additional_file_5.csv", V2 / "Additional_file_4.csv")):
        if sha(OUT / name) != sha(src):
            sys.exit(f"{name} is not a byte copy")
    lines = [f"{sha(OUT / n)}  {n}" for n in sorted(p.name for p in OUT.iterdir())]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))
    print(f"Additional file 4: {len(back)} rows, columns {PUBLIC}")


if __name__ == "__main__":
    main()
