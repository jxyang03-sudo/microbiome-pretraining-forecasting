"""Table rows for manuscript v35: the single-visit arm (As15) added to main Table 3b/3c and to Supplementary Tables
S3 and S4, from benchmarks/unified_abc_v1_posthoc6b/paired6b.json (hash-checked; aggregates only).

Format and classification are those of the v22 summary-table script and of the table builder of 2026-12-13 (both
hash-checked and loaded, not run). Every row already in manuscript_v34.md / supplement_v34.md is regenerated from
paired6b.json and must equal the printed row character for character; only then are the As15 rows written. The single-
visit arm is placed last in every block. Facts quoted in the v35 text are written to the log. Never overwrites.
Run from the project root: python -B research_reports/manuscript_v1_20261213/tables_v35/make_tables_v35.py
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MS = HERE.parent
ROOT = MS.parents[1]
FILES = {
    "paired6b": (ROOT / "benchmarks/unified_abc_v1_posthoc6b/paired6b.json",
                 "6a7d24bee5c15198fd27b9d16ce0e13de08123527bf6687ae2b87bb1b652e855"),
    "main": (MS / "manuscript_v34.md", "8d1526ec052b0b863b8c50acd3284d5d3e22803f4ce1643aaf7065743a7b233a"),
    "summary22": (MS / "tables_v22/make_summary_tables.py", None),
    "build13": (MS.parent / "unified_design_v1_20261129/table_s3_s7_s10_20261213/build_tables.py", None),
}
LOG = []


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    supp = MS / "supplement_v34.md"
    if not sha(supp).startswith("8ab95d8b"):
        raise SystemExit("supplement_v34.md changed")
    for k, (p, want) in FILES.items():
        if want and sha(p) != want:
            raise SystemExit(f"{p} changed")
        LOG.append(f"input {sha(p)}  {Path(p).relative_to(ROOT).as_posix()}")
    LOG.append(f"input {sha(supp)}  {supp.relative_to(ROOT).as_posix()}")
    outs = [HERE / n for n in ("table3_v35.md", "table_s3_rows_v35.md", "table_s4_rows_v35.md", "tables_v35_log.txt")]
    for o in outs:
        if o.exists():
            raise SystemExit(f"{o} exists")
    T = module("summary22", FILES["summary22"][0])
    B = module("build13", FILES["build13"][0])
    p6 = json.loads(FILES["paired6b"][0].read_text(encoding="utf-8"))
    if p6["arms"] != ["Scratch", "Ah15", "As15", "P1h15", "P2p"] or not all(
            p6["gates"][k] for k in ("paired6_rows_reproduced", "scratch_lme_rows_reproduced", "pooled_ridge_reproduced")):
        raise SystemExit("paired6b gates")
    main_text = FILES["main"][0].read_text(encoding="utf-8")
    supp_text = supp.read_text(encoding="utf-8")

    # ---------------- Table 3 parts b and c
    def row_b(label, arm):
        groups = []
        for c, m in T.SETTINGS:
            items = []
            for lv in T.LEVELS[c]:
                r, = [r for r in p6[T.STRONGER[c]] if (r["cohort"], r["model"], r["level"]) == (c, m, lv)
                      and r["comparison"].split(" - ")[0] == arm]
                T.check_pct(f"S4 {c} {m} {lv} {arm}", r["macro_difference_ci95"], r["relative_difference_ci95"])
                T.flag_rounding(f"S4 {c} {T.MODEL[m]} {lv} {label}", r["macro_difference_ci95"], 3)
                items.append((T.side(*r["macro_difference_ci95"]), 100 * r["relative_difference"]))
            groups.append(items)
        return f"| {label} | " + " | ".join(T.cell(g) for g in groups) + f" | {T.overall(groups)} |", groups

    def row_c(label, arm):
        groups = []
        for c, m in T.SETTINGS:
            items = []
            for lv, nxt in T.NEXT[c].items():
                r, = [r for r in p6["equivalence"][c][m] if (r["arm"], r["arm_level"], r["scratch_level"]) == (arm, lv, nxt)]
                T.check_pct(f"S3 {c} {m} {lv}->{nxt} {arm}", r["macro_difference_ci95"], r["relative_difference_ci95"])
                T.flag_rounding(f"S3 {c} {T.MODEL[m]} {lv}->{nxt} {label}", r["macro_difference_ci95"], 3)
                items.append((T.side(*r["macro_difference_ci95"]), 100 * r["relative_difference"]))
            groups.append(items)
        return f"| {label} | " + " | ".join(T.cell(g) for g in groups) + f" | {T.overall(groups)} |", groups

    t3 = []
    for label, arm in (("Scratch", "Scratch"), ("A: with history", "Ah15"), ("B: P2", "P2p"), ("B: P1", "P1h15")):
        line, _ = row_b(label, arm)
        if line not in main_text.splitlines():
            raise SystemExit(f"Table 3b row not reproduced: {line}")
    sb, gb = row_b("A: single visit", "As15")
    for label, arm in (("A: with history", "Ah15"), ("B: P2", "P2p"), ("B: P1", "P1h15")):
        line, _ = row_c(label, arm)
        if line not in main_text.splitlines():
            raise SystemExit(f"Table 3c row not reproduced: {line}")
    sc, gc = row_c("A: single visit", "As15")
    t3 += ["part b, new last row:", sb, "part c, new last row:", sc]
    LOG.extend(["Table 3b single visit: " + sb, "Table 3c single visit: " + sc])

    # ---------------- Supplementary Table S3 rows (format of build13.s3, header wording of v34)
    def s3_row(c, m, r):
        return (f"| {c} | {B.MODEL[m]} | {B.ARM[r['arm']]} | {r['arm_level']} | {r['scratch_level']} "
                f"| {B.ci(r['macro_difference'], *r['macro_difference_ci95'])} "
                f"| {B.ci(100 * r['relative_difference'], *(100 * x for x in r['relative_difference_ci95']), nd=1)} "
                f"| {round(100 * r['share_arm_lower'])} |")
    printed = [l for l in B_section(supp_text, "### Supplementary Table S3.") if l.startswith("| HMP2 ") or l.startswith("| MSK ")]
    old, new = [], []
    for c in B.COHORTS:
        for m in B.MODELS:
            rs = p6["equivalence"][c][m]
            for arm in ("P2p", "P1h15", "Ah15", "As15"):
                for r in sorted((r for r in rs if r["arm"] == arm), key=lambda r: (r["arm_level"], r["scratch_level"])):
                    (old if arm != "As15" else []).append(s3_row(c, m, r))
                    new.append(s3_row(c, m, r))
    if old != printed or len(old) != 180 or len(new) != 240:
        raise SystemExit(f"S3 rows not reproduced ({len(old)} vs {len(printed)} printed)")
    (HERE / "table_s3_rows_v35.md").write_text("\n".join(new) + "\n", encoding="utf-8", newline="\n")

    # ---------------- Supplementary Table S4 rows
    printed = [l for l in B_section(supp_text, "### Supplementary Table S4.") if l.startswith("| HMP2 ") or l.startswith("| MSK ")]
    old, new = [], []
    for key, ref in (("versus_lme", "lme"), ("versus_pooled_ridge", "pooled_ridge")):
        for c in B.COHORTS:
            for m in B.MODELS:
                for arm in ("Scratch", "Ah15", "P2p", "P1h15", "As15"):
                    for lv in B.LEVELS[c]:
                        r, = [r for r in p6[key] if (r["cohort"], r["model"], r["level"]) == (c, m, lv)
                              and r["comparison"].split(" - ")[0] == arm]
                        line = (f"| {c} | {B.MODEL[m]} | {B.ARM[arm]} | {B.ARM[ref]} | {lv} | {r['reference_macro_mse']:.3f} "
                                f"| {B.ci(r['macro_difference'], *r['macro_difference_ci95'])} "
                                f"| {B.ci(100 * r['relative_difference'], *(100 * x for x in r['relative_difference_ci95']), nd=1)} "
                                f"| {round(100 * r['share_neural_lower'])} |")
                        if arm != "As15":
                            old.append(line)
                        new.append(line)
    if old != printed or len(old) != 160 or len(new) != 200:
        raise SystemExit(f"S4 rows not reproduced ({len(old)} vs {len(printed)} printed)")
    (HERE / "table_s4_rows_v35.md").write_text("\n".join(new) + "\n", encoding="utf-8", newline="\n")

    # ---------------- facts for the text
    def rng(groups):
        v = [p for g in groups for _, p in g]
        return f"{T.signed(min(v))} to {T.signed(max(v))}"
    LOG.append(f"single visit next size: all {sum(len(g) for g in gc)} intervals: "
               + ", ".join(f"{s}" for g in gc for s, _ in g) + f"; range {rng(gc)}")
    LOG.append(f"single visit vs stronger reference by setting (HMP2 M2, HMP2 TPG, MSK M2, MSK TPG): "
               + "; ".join(T.cell(g) for g in gb))
    for key in ("versus_lme", "versus_pooled_ridge"):
        for c in ("HMP2", "MSK"):
            for m in ("M2", "TPG"):
                xs = [r for r in p6[key] if r["cohort"] == c and r["model"] == m and r["comparison"].startswith("As15")]
                LOG.append(f"As15 {key} {c} {m}: " + "; ".join(
                    f"{r['level']}: {100 * r['relative_difference']:+.1f} ({100 * r['relative_difference_ci95'][0]:+.1f} to "
                    f"{100 * r['relative_difference_ci95'][1]:+.1f}) {T.side(*r['macro_difference_ci95'])}" for r in xs))
    # MSK versus LME: which arms are below at every size
    for m in ("M2", "TPG"):
        for arm in ("Scratch", "Ah15", "P2p", "P1h15", "As15"):
            xs = [r for r in p6["versus_lme"] if r["cohort"] == "MSK" and r["model"] == m and r["comparison"].split(" - ")[0] == arm]
            LOG.append(f"MSK vs LME {m} {arm}: " + " ".join(T.side(*r["macro_difference_ci95"]) for r in xs))
    (HERE / "table3_v35.md").write_text("\n".join(t3) + "\n", encoding="utf-8", newline="\n")
    (HERE / "tables_v35_log.txt").write_text("\n".join(LOG + T.LOG) + "\n", encoding="utf-8", newline="\n")


def B_section(text, start):
    i = text.index(start)
    j = text.find("\n### ", i + len(start))
    return text[i: j if j > 0 else len(text)].splitlines()


if __name__ == "__main__":
    sys.exit(main())
