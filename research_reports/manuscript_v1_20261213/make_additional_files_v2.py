"""Additional files 2-4 for manuscript v17 (new title; "training patients" instead of "labeled patients").

Same tables and the same code as make_additional_files_v1.py (imported, not modified). Changes:
- the Notes worksheets give the v17 article title;
- terminology_v17.retarget is applied to the Table S6/S7 blocks of supplement_v12.md before parsing, so the
  column "Labeled patients" becomes "Training patients" and the table note uses the v17 definition.
Checks: inputs hash-checked; no "label" remains in the blocks; each workbook is read back and every source cell is
rebuilt (v1 check); every data cell of the v2 workbooks equals the v1 workbooks except the renamed header, and the
Notes worksheets differ only in the article title and the table note; the CSV is byte-identical to v1.
Outputs go to additional_files_v2/ and are never overwritten.
"""
import hashlib
import importlib.util
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import terminology_v17 as term  # noqa: E402

V1_PATH = HERE / "make_additional_files_v1.py"
V1_OUT = HERE / "additional_files_v1"
OUT = HERE / "additional_files_v2"
NEW_TITLE = "Pretraining deep models for forecasting the gut microbiome in small longitudinal cohorts"
HASHES = {
    V1_PATH: "e1a63376db3136c458d47bb5809e0f71d11d0f2a6ee9fcb0a8883266bf253e80",
    HERE / "terminology_v17.py": "8af75d870ebef1feea6bac63e6d23265fa022582c33ef964d9316508826b4f44",
    V1_OUT / "Additional_file_2.xlsx": "50d6dcfb6f9ba15b4f0b9a1ba5cddb3ef90d07abffe87099f47ed052cd2c52ec",
    V1_OUT / "Additional_file_3.xlsx": "07da332d8f292ec0721d50a23f3b850b95c31b34e30a036feeb2962fb8b16414",
    V1_OUT / "Additional_file_4.csv": "19d3b2d394b409cc29db2605916bcfc788f0e48abe6d7a8b926b1409e9a58474",
}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_v1():
    spec = importlib.util.spec_from_file_location("additional_v1", V1_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def compare_books(v1, name, old_title):
    """Data sheets: identical except header 'Labeled patients' -> 'Training patients'.
    Notes: identical except the article title and the retargeted table note."""
    old = v1.read_xlsx(V1_OUT / name)
    new = v1.read_xlsx(OUT / name)
    if list(old) != list(new):
        sys.exit(f"{name}: worksheet names differ")
    for sheet in old:
        a, b = old[sheet], new[sheet]
        if len(a) != len(b):
            sys.exit(f"{name}/{sheet}: row count differs")
        n_diff = 0
        for ra, rb in zip(a, b):
            for ca, cb in zip(ra, rb):
                if ca == cb:
                    continue
                n_diff += 1
                ok = (
                    (ca, cb) == ("Labeled patients", "Training patients")
                    or (ca, cb) == (old_title, NEW_TITLE)
                    or (isinstance(ca, str) and isinstance(cb, str) and term.retarget(ca)[0] == cb)
                )
                if not ok:
                    sys.exit(f"{name}/{sheet}: unexpected change {str(ca)[:60]!r} -> {str(cb)[:60]!r}")
            if len(ra) != len(rb):
                sys.exit(f"{name}/{sheet}: row width differs")
        print(f"{name}/{sheet}: {n_diff} changed cell(s), all expected")
        for row in b:
            for c in row:
                if isinstance(c, str) and re.search(r"(?i)label", c):
                    sys.exit(f"{name}/{sheet}: 'label' remains: {c[:80]!r}")


def main():
    for p, h in HASHES.items():
        if sha(p) != h:
            sys.exit(f"input hash mismatch: {p.name}")
    v1 = load_v1()
    if sha(v1.SUPP) != v1.SHA_SUPP or sha(v1.TSV) != v1.SHA_TSV:
        sys.exit("v1 input hash mismatch")
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT.name}")
    old_title = v1.TITLE
    v1.TITLE = NEW_TITLE  # read by v1.notes_sheet

    text = v1.SUPP.read_text(encoding="utf-8")
    for h in (v1.S6_HEAD, v1.S7_HEAD, v1.S8_HEAD):
        if text.count(h) != 1:
            sys.exit(f"heading not found once: {h[:40]}")
    i6, i7, i8 = text.index(v1.S6_HEAD), text.index(v1.S7_HEAD), text.index(v1.S8_HEAD)
    b6, c6 = term.retarget(text[i6:i7])
    b7, c7 = term.retarget(text[i7:i8])
    print("S6 rules:", [(p, n) for p, n in c6 if n])
    print("S7 rules:", [(p, n) for p, n in c7 if n])
    for name, b in (("S6", b6), ("S7", b7)):
        if term.leftovers(b):
            sys.exit(f"{name}: 'label' remains: {term.leftovers(b)}")
        if b.count("Training patients") < 2:
            sys.exit(f"{name}: header and note not both retargeted")
    s6_paras, s6_tables = v1.parse_block(b6)
    s7_paras, s7_tables = v1.parse_block(b7)
    if len(s6_tables) != 2 or s6_paras[:2] != ["Part a. Absolute error by tertile", "Part b. Paired differences by tertile"] or len(s6_paras) != 3:
        sys.exit("S6 layout unexpected")
    if len(s7_tables) != 1 or len(s7_paras) != 1:
        sys.exit("S7 layout unexpected")
    for header, rows in (s6_tables[1], s7_tables[0]):
        col = header.index("Tertile") if "Tertile" in header else header.index("Stratum")
        for r in rows:
            if "" in r and not re.fullmatch(r"T\d − T1", r[col]):
                sys.exit(f"blank cell in a non-difference row: {r[:6]}")
    if any("" in r for r in s6_tables[0][1]):
        sys.exit("blank cell in S6 part a")

    OUT.mkdir()
    spec_a, sheet_a = v1.data_sheet("Table S6 part a", *s6_tables[0])
    spec_b, sheet_b = v1.data_sheet("Table S6 part b", *s6_tables[1])
    notes6 = v1.notes_sheet(2, "Table S6. Forecast error by observed compositional change",
                            ["Table S6 part a: absolute error by tertile", "Table S6 part b: paired differences by tertile"],
                            s6_paras[2],
                            "Relative differences and percentages of patients are not given for differences between tertiles (T3 − T1).")
    f2 = OUT / "Additional_file_2.xlsx"
    v1.write_xlsx(f2, [notes6, sheet_a, sheet_b])
    v1.check_back(f2, {"Table S6 part a": (spec_a, s6_tables[0][1], s6_tables[0][0], sheet_a[3]),
                       "Table S6 part b": (spec_b, s6_tables[1][1], s6_tables[1][0], sheet_b[3])})

    spec_7, sheet_7 = v1.data_sheet("Table S7", *s7_tables[0])
    notes7 = v1.notes_sheet(3, "Table S7. Paired differences by characteristics available before the target visits",
                            ["Table S7: paired differences by stratum"], s7_paras[0],
                            "Percentages of Scratch and percentages of patients are not given for differences between strata (T3 − T1 or T2 − T1).")
    f3 = OUT / "Additional_file_3.xlsx"
    v1.write_xlsx(f3, [notes7, sheet_7])
    v1.check_back(f3, {"Table S7": (spec_7, s7_tables[0][1], s7_tables[0][0], sheet_7[3])})

    f4 = OUT / "Additional_file_4.csv"
    f4.write_bytes((V1_OUT / "Additional_file_4.csv").read_bytes())  # content unchanged; file re-issued with the set

    compare_books(v1, "Additional_file_2.xlsx", old_title)
    compare_books(v1, "Additional_file_3.xlsx", old_title)
    if sha(f4) != HASHES[V1_OUT / "Additional_file_4.csv"]:
        sys.exit("CSV differs from v1")
    lines = [f"{sha(p)}  {p.name}" for p in (f2, f3, f4)]
    (OUT / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
