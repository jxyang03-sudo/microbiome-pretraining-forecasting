"""Additional files for manuscript v40: the shorter article title in the Notes worksheets of Additional files 2 and 3.

Additional files 4 and 5 are byte-identical copies of additional_files_v4. In Additional files 2 and 3, only the XML
part that holds the old title is rewritten; every other zip member is copied byte for byte. Checks: inputs hash-checked;
the old title occurs exactly once per workbook; the workbooks are read back with the reader of
make_additional_files_v1.py and every cell equals the v4 cell except the title cell. Outputs go to
additional_files_v5/ and are never overwritten.
"""
import hashlib
import importlib.util
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE / "additional_files_v4"
OUT = HERE / "additional_files_v5"
V1_PATH = HERE / "make_additional_files_v1.py"
OLD_TITLE = "Pretraining deep models to predict later visits improves gut microbiome forecasts in two small longitudinal cohorts"
NEW_TITLE = "Pretraining to predict other people's later visits improves deep learning forecasts of the gut microbiome in small cohorts"
HASHES = {V4 / "Additional_file_2.xlsx": "acb315220adc1d9c7a1543f4b3e31075f979e7887a29eb510225836699c6dc31",
          V4 / "Additional_file_3.xlsx": "f29ba9407728b9476ec0bddec6d2d5813ac0621b7af6a0e9558027877907c491",
          V4 / "Additional_file_4.csv": "dfce5b9aaf81c4b9511954813168c0c82fe44f02083e0c8f29976d1677cecb1c",
          V4 / "Additional_file_5.csv": "19d3b2d394b409cc29db2605916bcfc788f0e48abe6d7a8b926b1409e9a58474",
          V1_PATH: "e1a63376db3136c458d47bb5809e0f71d11d0f2a6ee9fcb0a8883266bf253e80"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def retitle(src, dst):
    old, new = OLD_TITLE.encode("utf-8"), NEW_TITLE.encode("utf-8")
    with zipfile.ZipFile(src) as zin:
        hits = [i.filename for i in zin.infolist() if old in zin.read(i.filename)]
        if len(hits) != 1 or zin.read(hits[0]).count(old) != 1:
            sys.exit(f"{src.name}: old title not found exactly once ({hits})")
        with zipfile.ZipFile(dst, "w") as zout:
            for info in zin.infolist():
                data = zin.read(info.filename)
                if info.filename == hits[0]:
                    data = data.replace(old, new)
                zout.writestr(info, data, compress_type=info.compress_type)
    return hits[0]


def main():
    for p, h in HASHES.items():
        if sha(p) != h:
            sys.exit(f"input hash mismatch: {p.name}")
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT.name}")
    spec = importlib.util.spec_from_file_location("additional_v1", V1_PATH)
    v1 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v1)
    OUT.mkdir()
    for name in ("Additional_file_2.xlsx", "Additional_file_3.xlsx"):
        part = retitle(V4 / name, OUT / name)
        old, new = v1.read_xlsx(V4 / name), v1.read_xlsx(OUT / name)
        if list(old) != list(new):
            sys.exit(f"{name}: worksheet names differ")
        changed = [(s, a, b) for s in old for ra, rb in zip(old[s], new[s]) for a, b in zip(ra, rb) if a != b]
        shapes = all(len(old[s]) == len(new[s]) and all(len(a) == len(b) for a, b in zip(old[s], new[s])) for s in old)
        if not shapes or len(changed) != 1 or changed[0][1:] != (OLD_TITLE, NEW_TITLE):
            sys.exit(f"{name}: unexpected changes {changed[:3]}")
        print(f"{name}: title changed in {part} ({changed[0][0]}); all other cells equal")
    for name in ("Additional_file_4.csv", "Additional_file_5.csv"):
        shutil.copyfile(V4 / name, OUT / name)
        if sha(OUT / name) != sha(V4 / name):
            sys.exit(f"{name}: copy differs")
    lines = [f"{sha(OUT / n)}  {n}" for n in sorted(p.name for p in OUT.iterdir())]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
