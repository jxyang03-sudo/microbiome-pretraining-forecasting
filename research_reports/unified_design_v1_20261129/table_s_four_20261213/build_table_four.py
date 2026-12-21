"""Supplementary table of the error by detection status (four classes), from posthoc13/four13.json.

Gates (any failure stops before writing): four13.json, bh8.json and c_frozen.json have their recorded SHA-256; every A and B
contrast of the table (first arm minus second, and each arm minus Scratch) equals the bh8.json row (difference, interval, %
of Scratch, share of patients; relative 1e-12); every C contrast and the C macro MSE equal c_frozen.json; the four class
components add up to the total difference and to its % of Scratch; the Scratch error is the same in the three lines; the
cell shares are the same in every setting of a cohort. Writes table_s_four.md next to this script (never overwritten) and
prints the rows for the text. Run from the project root:
python -B research_reports/unified_design_v1_20261129/table_s_four_20261213/build_table_four.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
FOUR = (ROOT / "benchmarks/unified_abc_v1_posthoc13/four13.json",
        "a14c10295fa56974be137350c4441819a4f47ab98d87272052c00d6c49548bc7")
BH8 = (ROOT / "benchmarks/unified_abc_v1_posthoc8/bh8.json", "315d3ad99ae0e69faab907f4f9b4c6887a80ecfab442021347b1633c81668a3a")
CF = (ROOT / "benchmarks/unified_abc_v1_posthoc11/c_frozen.json",
      "099e54fc9d0d4b2f0d3165114c8df8f63fdfb0b60c612b4fe76f4fca2607da85")
OUT = HERE / "table_s_four.md"
SETTINGS = ("HMP2_M2", "HMP2_TPG", "MSK_M2", "MSK_TPG")
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
LINE = {"A": "A", "B": "B", "C": "C"}
NAME = {"Ah15": "With history", "As15": "Single visit", "P2p": "P2", "P1h15": "P1", "linked": "Linked",
        "single": "Single visit", "Scratch": "Scratch"}
CLASS = ("Not detected → not detected", "Not detected → detected", "Detected → not detected", "Detected → detected")
TOL = 1e-12


def load(path, want):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise SystemExit(f"{path.name} changed")
    return json.loads(raw)


def signed(v, nd=2):
    t = f"{v:.{nd}f}"
    if t.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"
    return t.replace("-", "−") if t.startswith("-") else "+" + t


def ci(v, lo, hi, nd=2):
    return f"{signed(v, nd)} ({signed(lo, nd)} to {signed(hi, nd)})"


def plain(v, lo, hi, nd=2):
    return f"{v:.{nd}f} ({lo:.{nd}f} to {hi:.{nd}f})"


def close(a, b, tol=TOL):
    return abs(a - b) <= tol * max(1.0, abs(b))


def contrast_label(a, b):
    second = NAME[b] if b == "Scratch" else NAME[b][0].lower() + NAME[b][1:] if NAME[b] not in ("P1", "P2") else NAME[b]
    return f"{NAME[a]} − {second}"


def same_contrast(x, ref, what):
    pairs = [(x["mean_difference"], ref["mean_difference"]), *zip(x["ci95"], ref["ci95"], strict=True),
             (x["relative_pct_of_scratch"], ref["relative_pct_of_scratch"]), (x["share_first_better"], ref["share_first_better"])]
    if not all(close(a, b) for a, b in pairs):
        raise SystemExit(f"{what}: differs from its reference")


def main():
    four, bh8, cf = load(*FOUR), load(*BH8), load(*CF)
    if list(four["classes"]) != ["not_detected->not_detected", "not_detected->detected", "detected->not_detected",
                                 "detected->detected"]:
        raise SystemExit("class order")
    bh = {(r["cohort"], r["line"], r["level"], r["model"], r["first"], r["second"]): r for r in bh8["rows"]}
    if len(bh) != 120:
        raise SystemExit("bh8.json rows")
    part_a, part_b, part_c, part_d, printed, shares, checked = [], [], [], [], [], {}, 0
    for key in SETTINGS:
        st = four["settings"][key]
        c, m = st["cohort"], st["model"]
        lines = st["lines"]
        for lv in sorted(lines["A"], key=int):
            rows = {line: lines[line][lv] for line in "ABC"}
            n = {r["n_test_patients"] for r in rows.values()}
            sc = {tuple(r["macro_mse"]["Scratch"]) for r in rows.values()}
            sh = {json.dumps(r["cell_share"], sort_keys=True) for r in rows.values()}
            if len(n) != 1 or len(sc) != 1 or len(sh) != 1:
                raise SystemExit(f"{key} {lv}: lines disagree on patients, Scratch error or cell shares")
            share = rows["A"]["cell_share"]
            first = shares.setdefault(c, {"estimate": share["estimate"], "ci95": {}})
            if first["estimate"] != share["estimate"] or not close(sum(share["estimate"]), 1.0):
                raise SystemExit(f"{c}: cell shares differ between settings or levels")
            if first["ci95"].setdefault(int(lv), share["ci95"]) != share["ci95"]:
                raise SystemExit(f"{c} {lv}: share intervals differ between architectures (same draws)")
            ref_c = cf["settings"][key]["levels"][lv]
            for arm in ("linked", "single", "Scratch"):
                if not all(close(a, b) for a, b in zip(rows["C"]["macro_mse"][arm], ref_c["macro_mse"][arm], strict=True)):
                    raise SystemExit(f"{key} {lv} {arm}: C macro MSE differs from c_frozen.json")
            cf_by = {(x["first"], x["second"]): x for x in ref_c["contrasts"]}
            # part b: Scratch within-class error
            s = rows["A"]["classes"]["Scratch"]
            total = rows["A"]["macro_mse"]["Scratch"]
            if not close(sum(x[0] for x in s["contribution"]), total[0], 1e-9):
                raise SystemExit(f"{key} {lv}: Scratch classes do not add up")
            w = s["within_class_mse"]
            if any(x is None or x["ci95"] is None for x in w):
                raise SystemExit(f"{key} {lv}: a within-class interval is missing")
            part_b.append(f"| {c} | {MODEL[m]} | {lv} | {plain(*total)} | " + " | ".join(plain(x["estimate"], *x["ci95"]) for x in w) + " |")
            for line in "ABC":
                row = rows[line]
                by = {(x["first"], x["second"]): x for x in row["contrasts"]}
                for comp in row["components"]:
                    a, b = comp["first"], comp["second"]
                    tot = by[a, b]
                    ref = cf_by[a, b] if line == "C" else bh[c, line, int(lv), m, a, b]
                    same_contrast(tot, ref, f"{key} {lv} {a} - {b}")
                    checked += 1
                    parts = comp["by_class"]
                    if not close(sum(x["mean_difference"] for x in parts), tot["mean_difference"], 1e-9) or \
                            not close(sum(x["relative_pct_of_scratch"] for x in parts), tot["relative_pct_of_scratch"], 1e-9):
                        raise SystemExit(f"{key} {lv} {a} - {b}: components do not add up")
                    cells = [ci(tot["relative_pct_of_scratch"], *tot["relative_pct_ci95"])] + \
                            [ci(x["relative_pct_of_scratch"], *x["relative_pct_ci95"]) for x in parts]
                    text = f"| {c} | {LINE[line]} | {MODEL[m]} | {lv} | {contrast_label(a, b)} | " + " | ".join(cells) + " |"
                    (part_d if b == "Scratch" else part_c).append(text)
                    side = lambda x: "below" if x[1] < 0 else "above" if x[0] > 0 else "crosses"
                    printed.append((key, line, lv, f"{a}-{b}", round(tot["relative_pct_of_scratch"], 2), side(tot["relative_pct_ci95"]),
                                    *[f"{x['relative_pct_of_scratch']:+.2f}:{side(x['relative_pct_ci95'])}" for x in parts]))
    if (len(part_b), len(part_c), len(part_d), checked) != (20, 60, 120, 180):
        raise SystemExit(f"rows {len(part_b)}, {len(part_c)}, {len(part_d)}, checked {checked}")
    if checked - 60 != 120:
        raise SystemExit("A and B rows of bh8.json not all used")
    for c in ("HMP2", "MSK"):
        x = shares[c]
        part_a.append(f"| {c} | " + " | ".join(f"{100 * e:.1f} ({100 * lo:.1f} to {100 * hi:.1f})"
                                               for e, (lo, hi) in zip(x["estimate"], x["ci95"][min(x["ci95"])])) + " |")
    cls = " | ".join(CLASS)
    lines = [
        "# Supplementary Table S13. Forecast error by detection status of the target feature", "",
        "Part a. Share of target cells in each class, % (95% CI; patients weighted equally)", "",
        f"| Cohort | {cls} |", "|---|---:|---:|---:|---:|", *part_a, "",
        "Part b. Scratch error within each class (95% CI)", "",
        f"| Cohort | Architecture | Labeled patients | All cells | {cls} |", "|---|---|---:|---:|---:|---:|---:|---:|", *part_b, "",
        "Part c. Pretrained arms compared with each other: difference by class, % of the Scratch error (95% CI)", "",
        f"| Cohort | Comparison | Architecture | Labeled patients | Contrast | All cells | {cls} |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|", *part_c, "",
        "Part d. Each pretrained arm compared with Scratch: difference by class, % of the Scratch error (95% CI)", "",
        f"| Cohort | Comparison | Architecture | Labeled patients | Contrast | All cells | {cls} |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|", *part_d, "",
        "A target cell is one feature at one target visit. Its class compares detection at the patient's last history "
        "visit with detection at the target visit; a feature is detected when its relative abundance is above zero before "
        "the pseudocount is added. Error: patient-level CLR mean squared error. The squared errors of the cells in a class, "
        "divided by the number of all target cells of the patient, give the contribution of that class; the four "
        "contributions add up to the patient error, and the four class components of a difference add up to the "
        "difference in the All cells column. Shares (part a) do not depend on the arm or the label size; their intervals use the resamples of the smallest label size. Within-class error (part b): mean contribution divided by the mean share of "
        "the class, that is, the error per target cell of that class. Differences (parts c and d): mean over test patients "
        "(HMP2, n = 107; MSK, n = 210) of the paired patient-level difference, first arm minus second arm, as a percentage "
        "of the Scratch error at the same cohort, architecture and label size; negative values indicate lower error for "
        "the first arm. Each patient's error was averaged over three training seeds within each of three outer "
        "repetitions and then over repetitions. Intervals: percentiles of 2,000 patient-bootstrap resamples, the same "
        "resamples as in the main analysis, recomputed for every class, share and ratio. Comparison A: masked-"
        "reconstruction pretraining (15% of features masked) with (with history) or without (single visit) the patient's "
        "earlier visits as context. Comparison B: forecasting pretraining (P2) and masked-reconstruction pretraining with "
        "the same earlier visits (P1). Comparison C: masked-reconstruction pretraining on a fixed number of visits from "
        "people sampled four times (linked) or once (single visit), both at the common best checkpoint (Supplementary "
        "Table S11). Scratch: no pretraining. Labeled patients: labeled training patients per fold. The All cells values "
        "of comparisons A and B are those of Supplementary Table S2 and those of comparison C are those of Supplementary "
        "Table S11. Exploratory analysis, not adjusted for multiplicity and not tested. The cohorts use different feature "
        "panels, so values are not comparable between cohorts."]
    if OUT.exists():
        raise SystemExit(f"{OUT} exists")
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(OUT.name, hashlib.sha256(text.encode("utf-8")).hexdigest(), len(part_a) + len(part_b) + len(part_c) + len(part_d), "rows")
    for p in printed:
        print(*p, sep="\t")


if __name__ == "__main__":
    sys.exit(main())
