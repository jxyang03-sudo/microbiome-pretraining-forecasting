"""Make Additional files 2-4 for the Microbiome submission (supplementary format review).

- Additional_file_2.xlsx: Table S6 (parts a and b) from supplement_v12.md, with a Notes worksheet;
- Additional_file_3.xlsx: Table S7 from supplement_v12.md, with a Notes worksheet;
- Additional_file_4.csv: the cMD resource manifest (supplementary_data_1_cmd_resources.tsv).

Workbooks are written with the Python standard library (Office Open XML, inline strings, fixed
zip timestamps). Every "estimate (lower to upper)" cell becomes three numeric columns and every
plain number a numeric cell, with a number format that reproduces the printed precision and sign.
Checks: the workbooks are read back and every source cell is rebuilt from the stored values and
compared with the source text; the CSV is read back and compared with the TSV row by row.
Inputs are hash-checked; outputs are never overwritten.
"""
import csv
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SUPP = HERE / "supplement_v12.md"
TSV = HERE.parent / "paper_draft" / "supplementary_data_1_cmd_resources.tsv"
OUT = HERE / "additional_files_v1"
SHA_SUPP = "1d14f0b3b7a4803b35a6cc1d53c49b8b2ed9582d0e05c2d32af8e425e4d14678"
SHA_TSV = "eb783c28f0afbd09d5a15d4aa17a8d048448bab70ea8d848d3b9ffb9d93d6ed9"
TITLE = ("Self-supervised pretraining for forecasting the gut microbiome in small longitudinal cohorts: "
         "linked visits and a forecasting objective")
S6_HEAD = "### Supplementary Table S6. Forecast error by observed compositional change"
S7_HEAD = "### Supplementary Table S7. Paired differences by characteristics available before the target visits"
S8_HEAD = "### Supplementary Table S8."

NUM = r"[−+]?\d+(?:\.\d+)?"
CI = re.compile(rf"^({NUM}) \(({NUM}) to ({NUM})\)$")
PLAIN = re.compile(rf"^{NUM}$")
MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------- parsing the markdown tables ----------

def split_row(line):
    cells = line.strip().split("|")
    if cells[0] != "" or cells[-1] != "":
        sys.exit(f"bad table row: {line[:60]!r}")
    return [c.strip() for c in cells[1:-1]]


def parse_block(block):
    """Return (paragraphs, tables) in order; a table is (header, rows)."""
    paras, tables, cur = [], [], []
    for line in block.split("\n")[1:]:
        if line.startswith("|"):
            cur.append(line)
            continue
        if cur:
            tables.append(cur)
            cur = []
        if line.strip():
            paras.append(line.strip())
    if cur:
        tables.append(cur)
    out = []
    for t in tables:
        header = split_row(t[0])
        if not re.fullmatch(r"\|(-+:?\|)+", t[1].replace(" ", "")):
            sys.exit("table separator row expected")
        rows = [split_row(l) for l in t[2:]]
        if any(len(r) != len(header) for r in rows):
            sys.exit("ragged table")
        out.append((header, rows))
    return paras, out


def to_float(s):
    return float(s.replace("−", "-"))


def decimals(s):
    return len(s.split(".")[1]) if "." in s else 0


def column_spec(name, values):
    """Decide how a source column is stored: text, number or estimate with interval."""
    filled = [v for v in values if v != ""]
    if filled and all(CI.match(v) for v in filled):
        kind = "ci"
        parts = [p for v in filled for p in CI.match(v).groups()]
    elif filled and all(PLAIN.match(v) for v in filled):
        kind = "num"
        parts = filled
    else:
        return {"kind": "text", "name": name}
    decs = {decimals(p) for p in parts}
    if len(decs) != 1:
        sys.exit(f"column {name!r}: mixed decimals {decs}")
    plus = {p.startswith("+") for p in parts if to_float(p) > 0}
    if len(plus) > 1:
        sys.exit(f"column {name!r}: mixed sign style")
    if any(p.startswith("−") and to_float(p) == 0 for p in parts):
        sys.exit(f"column {name!r}: negative zero")
    return {"kind": kind, "name": name, "dec": decs.pop(), "plus": plus == {True}}


def fmt_value(x, dec, plus):
    s = f"{abs(x):.{dec}f}"
    if x < 0:
        return "−" + s
    if x > 0 and plus:
        return "+" + s
    return s


def excel_format(dec, plus):
    body = "0" + ("." + "0" * dec if dec else "")
    return f"+{body};-{body};{body}" if plus else body


def convert(header, rows):
    """Return output header, output rows and per-column number formats (None for text)."""
    specs = [column_spec(h, [r[i] for r in rows]) for i, h in enumerate(header)]
    out_header, fmts = [], []
    for s in specs:
        if s["kind"] == "ci":
            base = re.sub(r"\s*\(95% CI\)$", "", s["name"])
            if base == s["name"]:
                sys.exit(f"interval column without '(95% CI)': {s['name']!r}")
            out_header += [base, f"{base}, lower 95% CI", f"{base}, upper 95% CI"]
            fmts += [(s["dec"], s["plus"])] * 3
        elif s["kind"] == "num":
            out_header.append(s["name"])
            fmts.append((s["dec"], s["plus"]))
        else:
            out_header.append(s["name"])
            fmts.append(None)
    out_rows = []
    for r in rows:
        o = []
        for v, s in zip(r, specs):
            if s["kind"] == "ci":
                o += [to_float(x) for x in CI.match(v).groups()] if v else [None, None, None]
            elif s["kind"] == "num":
                o.append(to_float(v) if v else None)
            else:
                o.append(v if v else None)
        out_rows.append(o)
    return specs, out_header, out_rows, fmts


def rebuild(specs, row_values, fmts):
    """Rebuild the source cells of one row from stored values (inverse of convert)."""
    cells, j = [], 0
    for s in specs:
        if s["kind"] == "ci":
            a, lo, hi = row_values[j:j + 3]
            dec, plus = fmts[j]
            cells.append("" if a is None else f"{fmt_value(a, dec, plus)} ({fmt_value(lo, dec, plus)} to {fmt_value(hi, dec, plus)})")
            j += 3
        elif s["kind"] == "num":
            v = row_values[j]
            cells.append("" if v is None else fmt_value(v, *fmts[j]))
            j += 1
        else:
            v = row_values[j]
            cells.append("" if v is None else v)
            j += 1
    return cells


# ---------- writing and reading xlsx ----------

def col_letter(i):
    s = ""
    i += 1
    while i:
        i, r = divmod(i - 1, 26)
        s = chr(65 + r) + s
    return s


def t_elem(text):
    sp = ' xml:space="preserve"' if text != text.strip() or "\n" in text else ""
    return f"<t{sp}>{escape(text)}</t>"


def sheet_xml(header, rows, fmts, style_of, widths, wrap=False, freeze=True):
    out = [f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<worksheet xmlns="{MAIN_NS}">']
    if freeze:
        out.append('<sheetViews><sheetView workbookViewId="0"><pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/></sheetView></sheetViews>')
    else:
        out.append('<sheetViews><sheetView workbookViewId="0"/></sheetViews>')
    out.append("<cols>" + "".join(f'<col min="{i + 1}" max="{i + 1}" width="{w}" customWidth="1"/>' for i, w in enumerate(widths)) + "</cols>")
    out.append("<sheetData>")
    all_rows = ([header] if header else []) + rows
    for ri, r in enumerate(all_rows, start=1):
        cells = []
        for ci, v in enumerate(r):
            if v is None:
                continue
            ref = f"{col_letter(ci)}{ri}"
            if header and ri == 1:
                cells.append(f'<c r="{ref}" t="inlineStr" s="1"><is>{t_elem(v)}</is></c>')
            elif isinstance(v, float):
                cells.append(f'<c r="{ref}" s="{style_of[fmts[ci]]}"><v>{repr(v)}</v></c>')
            else:
                s = ' s="2"' if wrap else ""
                cells.append(f'<c r="{ref}" t="inlineStr"{s}><is>{t_elem(v)}</is></c>')
        out.append(f'<row r="{ri}">' + "".join(cells) + "</row>")
    out.append("</sheetData></worksheet>")
    return "".join(out)


def write_xlsx(path, sheets):
    """sheets: list of (name, header, rows, fmts, widths, wrap, freeze)."""
    all_fmts = sorted({f for s in sheets for f in s[3] if f is not None})
    numfmts = {f: 164 + i for i, f in enumerate(all_fmts)}
    style_of = {f: 3 + i for i, f in enumerate(all_fmts)}
    styles = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<styleSheet xmlns="{MAIN_NS}">'
              f'<numFmts count="{len(all_fmts)}">'
              + "".join(f'<numFmt numFmtId="{numfmts[f]}" formatCode="{escape(excel_format(*f))}"/>' for f in all_fmts)
              + '</numFmts><fonts count="2"><font><sz val="11"/><name val="Calibri"/></font>'
              '<font><b/><sz val="11"/><name val="Calibri"/></font></fonts>'
              '<fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>'
              '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
              '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
              f'<cellXfs count="{3 + len(all_fmts)}">'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
              '<xf numFmtId="0" fontId="1" fillId="0" borderId="0" xfId="0" applyFont="1"><alignment wrapText="1" vertical="top"/></xf>'
              '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1"><alignment wrapText="1" vertical="top"/></xf>'
              + "".join(f'<xf numFmtId="{numfmts[f]}" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1"/>' for f in all_fmts)
              + '</cellXfs><cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles></styleSheet>')
    workbook = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<workbook xmlns="{MAIN_NS}" xmlns:r="{REL_NS}"><sheets>'
                + "".join(f'<sheet name="{escape(s[0])}" sheetId="{i + 1}" r:id="rId{i + 1}"/>' for i, s in enumerate(sheets))
                + "</sheets></workbook>")
    wb_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
               + "".join(f'<Relationship Id="rId{i + 1}" Type="{REL_NS}/worksheet" Target="worksheets/sheet{i + 1}.xml"/>' for i in range(len(sheets)))
               + f'<Relationship Id="rId{len(sheets) + 1}" Type="{REL_NS}/styles" Target="styles.xml"/></Relationships>')
    root_rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                 f'<Relationship Id="rId1" Type="{REL_NS}/officeDocument" Target="xl/workbook.xml"/></Relationships>')
    types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
             '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
             '<Default Extension="xml" ContentType="application/xml"/>'
             '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
             '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
             + "".join(f'<Override PartName="/xl/worksheets/sheet{i + 1}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(len(sheets)))
             + "</Types>")
    parts = [("[Content_Types].xml", types), ("_rels/.rels", root_rels), ("xl/workbook.xml", workbook),
             ("xl/_rels/workbook.xml.rels", wb_rels), ("xl/styles.xml", styles)]
    for i, (name, header, rows, fmts, widths, wrap, freeze) in enumerate(sheets):
        parts.append((f"xl/worksheets/sheet{i + 1}.xml", sheet_xml(header, rows, fmts, style_of, widths, wrap, freeze)))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in parts:
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data.encode("utf-8"))
    path.write_bytes(buf.getvalue())


def read_xlsx(path):
    """Return {sheet name: list of rows (lists of str/float/None)} by reading the package back."""
    ns = {"m": MAIN_NS, "r": REL_NS}
    with zipfile.ZipFile(path) as z:
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        out = {}
        for i, s in enumerate(wb.find("m:sheets", ns), start=1):
            root = ET.fromstring(z.read(f"xl/worksheets/sheet{i}.xml"))
            rows = []
            for r in root.find("m:sheetData", ns):
                cells = {}
                for c in r:
                    ref = re.match(r"([A-Z]+)", c.get("r")).group(1)
                    idx = 0
                    for ch in ref:
                        idx = idx * 26 + ord(ch) - 64
                    if c.get("t") == "inlineStr":
                        cells[idx - 1] = "".join(t.text or "" for t in c.iter(f"{{{MAIN_NS}}}t"))
                    else:
                        cells[idx - 1] = float(c.find("m:v", ns).text)
                width = max(cells) + 1 if cells else 0
                rows.append([cells.get(k) for k in range(width)])
            out[s.get("name")] = rows
    return out


# ---------- the three files ----------

def notes_sheet(file_no, table_title, sheet_lines, table_notes, blank_note):
    rows = [
        ["Additional file", f"Additional file {file_no}"],
        ["Table", table_title],
        ["Article", TITLE],
        ["Worksheets", "\n".join(sheet_lines)],
        ["Table notes", table_notes],
        ["Columns", "Each estimate with a 95% interval is given in three columns: the estimate and the lower and upper limits of its 95% interval. "
                    "Numbers are rounded to the precision shown by the cell format."],
        ["Blank cells", blank_note],
        ["Methods", "See the Methods of the main article and the Supplementary Methods in Additional file 1."],
    ]
    return ("Notes", None, rows, [None, None], [18, 120], True, False)


def data_sheet(name, header, rows):
    specs, oh, orows, fmts = convert(header, rows)
    widths = [max(10, min(48, max(len(str(h)) for h in [oh[i]]) + 2)) for i in range(len(oh))]
    return specs, (name, oh, orows, fmts, widths, False, True)


def check_back(path, expected):
    """expected: {sheet name: (specs, source rows, source header, fmts)}"""
    book = read_xlsx(path)
    for name, (specs, src_rows, src_header, fmts) in expected.items():
        rows = book[name]
        _, oh, _, _ = convert(src_header, src_rows)
        if rows[0] != oh:
            sys.exit(f"{path.name}/{name}: header mismatch")
        body = rows[1:]
        if len(body) != len(src_rows):
            sys.exit(f"{path.name}/{name}: {len(body)} rows, expected {len(src_rows)}")
        for k, (got, src) in enumerate(zip(body, src_rows)):
            got = got + [None] * (len(oh) - len(got))
            if rebuild(specs, got, fmts) != src:
                sys.exit(f"{path.name}/{name}: row {k + 1} does not rebuild the source")
    return book


def main():
    if sha(SUPP) != SHA_SUPP or sha(TSV) != SHA_TSV:
        sys.exit("input hash mismatch")
    if OUT.exists():
        sys.exit(f"refusing to overwrite {OUT.name}")
    text = SUPP.read_text(encoding="utf-8")
    for h in (S6_HEAD, S7_HEAD, S8_HEAD):
        if text.count(h) != 1:
            sys.exit(f"heading not found once: {h[:40]}")
    i6, i7, i8 = text.index(S6_HEAD), text.index(S7_HEAD), text.index(S8_HEAD)
    s6_paras, s6_tables = parse_block(text[i6:i7])
    s7_paras, s7_tables = parse_block(text[i7:i8])
    if len(s6_tables) != 2 or s6_paras[:2] != ["Part a. Absolute error by tertile", "Part b. Paired differences by tertile"] or len(s6_paras) != 3:
        sys.exit("S6 layout unexpected")
    if len(s7_tables) != 1 or len(s7_paras) != 1:
        sys.exit("S7 layout unexpected")

    # blank cells occur only in rows that compare strata
    for header, rows in (s6_tables[1], s7_tables[0]):
        col = header.index("Tertile") if "Tertile" in header else header.index("Stratum")
        for r in rows:
            if "" in r and not re.fullmatch(r"T\d − T1", r[col]):
                sys.exit(f"blank cell in a non-difference row: {r[:6]}")
    for header, rows in s6_tables[:1]:
        if any("" in r for r in rows):
            sys.exit("blank cell in S6 part a")

    OUT.mkdir()
    # Additional file 2: Table S6
    spec_a, sheet_a = data_sheet("Table S6 part a", *s6_tables[0])
    spec_b, sheet_b = data_sheet("Table S6 part b", *s6_tables[1])
    notes6 = notes_sheet(2, "Table S6. Forecast error by observed compositional change",
                         ["Table S6 part a: absolute error by tertile", "Table S6 part b: paired differences by tertile"],
                         s6_paras[2],
                         "Relative differences and percentages of patients are not given for differences between tertiles (T3 − T1).")
    f2 = OUT / "Additional_file_2.xlsx"
    write_xlsx(f2, [notes6, sheet_a, sheet_b])
    check_back(f2, {"Table S6 part a": (spec_a, s6_tables[0][1], s6_tables[0][0], sheet_a[3]),
                    "Table S6 part b": (spec_b, s6_tables[1][1], s6_tables[1][0], sheet_b[3])})

    # Additional file 3: Table S7
    spec_7, sheet_7 = data_sheet("Table S7", *s7_tables[0])
    notes7 = notes_sheet(3, "Table S7. Paired differences by characteristics available before the target visits",
                         ["Table S7: paired differences by stratum"], s7_paras[0],
                         "Percentages of Scratch and percentages of patients are not given for differences between strata (T3 − T1 or T2 − T1).")
    f3 = OUT / "Additional_file_3.xlsx"
    write_xlsx(f3, [notes7, sheet_7])
    check_back(f3, {"Table S7": (spec_7, s7_tables[0][1], s7_tables[0][0], sheet_7[3])})

    # Additional file 4: cMD manifest as CSV
    with TSV.open(encoding="utf-8", newline="") as fh:
        tsv_rows = list(csv.reader(fh, delimiter="\t"))
    if len(tsv_rows) != 87 or {len(r) for r in tsv_rows} != {6}:
        sys.exit("manifest shape unexpected")
    f4 = OUT / "Additional_file_4.csv"
    with f4.open("w", encoding="utf-8", newline="") as fh:
        csv.writer(fh, lineterminator="\r\n").writerows(tsv_rows)
    with f4.open(encoding="utf-8", newline="") as fh:
        if list(csv.reader(fh)) != tsv_rows:
            sys.exit("CSV does not reproduce the TSV")

    for name, (h, r) in (("S6 part a", s6_tables[0]), ("S6 part b", s6_tables[1]), ("S7", s7_tables[0])):
        print(f"{name}: {len(r)} rows, {len(h)} source columns")
    print(f"manifest: {len(tsv_rows) - 1} rows")
    for p in (f2, f3, f4):
        print(sha(p), p.name)


if __name__ == "__main__":
    main()
