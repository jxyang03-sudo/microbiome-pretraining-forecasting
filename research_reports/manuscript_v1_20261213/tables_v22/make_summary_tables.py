"""Summary tables for manuscript v22: Table 3 (direction counts of the main contrasts), Table 4 (direction counts
by detection class, comparisons A and B) and Supplementary Table S13 part e (the same counts including comparison C).

Every interval is classified from the unrounded bounds of the archived summaries (below zero: upper bound < 0;
above zero: lower bound > 0; otherwise the interval includes zero). Inputs are hash-checked and read only:
  benchmarks/unified_abc_v1_posthoc8/bh8.json      (Supplementary Table S2)
  benchmarks/unified_abc_v1_posthoc6/paired6.json  (Supplementary Tables S3 and S4)
  benchmarks/unified_abc_v1_posthoc13/four13.json  (Supplementary Table S13)
Checks: the direction from the absolute interval equals the direction from the percentage interval wherever both
exist; counts quoted in the manuscript text are asserted; every case where the printed (rounded) supplement value
would give a different class is listed in the log. Outputs are written next to this script and never overwritten.
Run from the project root: python -B research_reports/manuscript_v1_20261213/tables_v22/make_summary_tables.py
"""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
INPUTS = {
    "bh8": (ROOT / "benchmarks/unified_abc_v1_posthoc8/bh8.json",
            "315d3ad99ae0e69faab907f4f9b4c6887a80ecfab442021347b1633c81668a3a"),
    "paired6": (ROOT / "benchmarks/unified_abc_v1_posthoc6/paired6.json",
                "046759db4479f59c6a1f0f68291e26304bf0c8605889480ff9a10eb9aaac6fc9"),
    "four13": (ROOT / "benchmarks/unified_abc_v1_posthoc13/four13.json",
               "a14c10295fa56974be137350c4441819a4f47ab98d87272052c00d6c49548bc7"),
}
OUT = {k: HERE / k for k in ("table3.md", "table4.md", "table_s13_part_e.md", "summary_tables_log.txt")}
SETTINGS = (("HMP2", "M2"), ("HMP2", "TPG"), ("MSK", "M2"), ("MSK", "TPG"))
MODEL = {"M2": "HyperIMTS", "TPG": "t-PatchGNN"}
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}
NEXT = {c: dict(zip(lv[:-1], lv[1:])) for c, lv in LEVELS.items()}
STRONGER = {"HMP2": "versus_lme", "MSK": "versus_pooled_ridge"}
LOG = []


def load(path, want):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise SystemExit(f"{path.name} changed")
    return json.loads(raw)


def side(lo, hi):
    return "below" if hi < 0 else "above" if lo > 0 else "includes"


def rounded_side(lo, hi, nd):
    return side(round(lo, nd), round(hi, nd))


def signed(v, nd=1):
    t = f"{v:.{nd}f}"
    if t.lstrip("-").strip("0.") == "":
        return f"{0:.{nd}f}"
    return t.replace("-", "−") if t.startswith("-") else "+" + t


def counts(items):
    """items: [(side, pct)] -> ('b/i/a', (min pct, max pct))."""
    n = {s: sum(x == s for x, _ in items) for s in ("below", "includes", "above")}
    return n, min(p for _, p in items), max(p for _, p in items)


def cell(items, with_range=True):
    n, lo, hi = counts(items)
    text = f"{n['below']}/{n['includes']}/{n['above']}"
    return f"{text} ({signed(lo)} to {signed(hi)})" if with_range else text


def overall(groups):
    n = {s: sum(x == s for g in groups for x, _ in g) for s in ("below", "includes", "above")}
    return f"{n['below']}/{n['includes']}/{n['above']}"


def check_pct(what, abs_ci, pct_ci):
    if side(*abs_ci) != side(*pct_ci):
        LOG.append(f"DIRECTION DIFFERS between absolute and percentage interval: {what} {abs_ci} {pct_ci}")
        raise SystemExit(f"{what}: absolute and percentage intervals disagree in direction")


def flag_rounding(what, ci_, nd):
    if rounded_side(*ci_, nd) != side(*ci_):
        LOG.append(f"rounding at {nd} decimals would change the class: {what}: unrounded {ci_[0]:.6f} to {ci_[1]:.6f} "
                   f"-> {side(*ci_)}; rounded -> {rounded_side(*ci_, nd)}")


# ------------------------------------------------------------------ Table 3
def table3(bh8, p6):
    rows = bh8["rows"]
    if len(rows) != 120:
        raise SystemExit("bh8 rows")
    part_a = [("A: with history − single visit", "A", "Ah15", "As15"), ("A: with history − Scratch", "A", "Ah15", "Scratch"),
              ("A: single visit − Scratch", "A", "As15", "Scratch"), ("B: P2 − Scratch", "B", "P2p", "Scratch"),
              ("B: P1 − Scratch", "B", "P1h15", "Scratch"), ("B: P2 − P1", "B", "P2p", "P1h15")]
    out, facts = [], {}
    out.append("| Contrast | HMP2, HyperIMTS | HMP2, t-PatchGNN | MSK, HyperIMTS | MSK, t-PatchGNN | Overall |")
    out.append("|---|---|---|---|---|---|")
    out.append("| **a. Compared with each other and with Scratch** | | | | | |")
    for label, line, a, b in part_a:
        groups = []
        for c, m in SETTINGS:
            items = []
            for lv in LEVELS[c]:
                r, = [r for r in rows if (r["cohort"], r["line"], r["level"], r["model"], r["first"], r["second"])
                      == (c, line, lv, m, a, b)]
                flag_rounding(f"S2 {c} {MODEL[m]} {lv} {label}", r["ci95"], 3)
                items.append((side(*r["ci95"]), r["relative_pct_of_scratch"]))
            groups.append(items)
        facts[label] = groups
        out.append(f"| {label} | " + " | ".join(cell(g) for g in groups) + f" | {overall(groups)} |")
    out.append("| **b. Compared with the stronger linear reference** | | | | | |")
    for label, arm in (("Scratch", "Scratch"), ("A: with history", "Ah15"), ("B: P2", "P2p"), ("B: P1", "P1h15")):
        groups = []
        for c, m in SETTINGS:
            items = []
            for lv in LEVELS[c]:
                r, = [r for r in p6[STRONGER[c]] if (r["cohort"], r["model"], r["level"]) == (c, m, lv)
                      and r["comparison"].split(" - ")[0] == arm]
                check_pct(f"S4 {c} {m} {lv} {arm}", r["macro_difference_ci95"], r["relative_difference_ci95"])
                flag_rounding(f"S4 {c} {MODEL[m]} {lv} {label}", r["macro_difference_ci95"], 3)
                items.append((side(*r["macro_difference_ci95"]), 100 * r["relative_difference"]))
            groups.append(items)
        facts["ref " + label] = groups
        out.append(f"| {label} | " + " | ".join(cell(g) for g in groups) + f" | {overall(groups)} |")
    out.append("| **c. Compared with Scratch at the next larger training size** | | | | | |")
    for label, arm in (("A: with history", "Ah15"), ("B: P2", "P2p"), ("B: P1", "P1h15")):
        groups = []
        for c, m in SETTINGS:
            items = []
            for lv, nxt in NEXT[c].items():
                r, = [r for r in p6["equivalence"][c][m] if (r["arm"], r["arm_level"], r["scratch_level"]) == (arm, lv, nxt)]
                check_pct(f"S3 {c} {m} {lv}->{nxt} {arm}", r["macro_difference_ci95"], r["relative_difference_ci95"])
                flag_rounding(f"S3 {c} {MODEL[m]} {lv}->{nxt} {label}", r["macro_difference_ci95"], 3)
                items.append((side(*r["macro_difference_ci95"]), 100 * r["relative_difference"]))
                LOG.append(f"S3 next size {c} {MODEL[m]} {label} {lv}->{nxt}: {100 * r['relative_difference']:+.2f}% "
                           f"(abs CI {r['macro_difference_ci95'][0]:+.4f} to {r['macro_difference_ci95'][1]:+.4f}) {items[-1][0]}")
            groups.append(items)
        facts["next " + label] = groups
        out.append(f"| {label} | " + " | ".join(cell(g) for g in groups) + f" | {overall(groups)} |")
    return out, facts


# ------------------------------------------------------------------ Table 4 and S13 part e
CLASSES = ("not_detected->not_detected", "not_detected->detected", "detected->not_detected", "detected->detected")
ORDER = (0, 3, 1, 2)          # persistent classes together, then the classes whose status changed
HEAD = ("All cells", "Not detected → not detected", "Detected → detected", "Not detected → detected",
        "Detected → not detected")
WORDS = ("All cells", "Not detected at either visit", "Detected at both visits", "Newly detected",
         "No longer detected")     # column headers of main Table 4 (Table S13 part e keeps the arrows of parts a-d)


def detection(four, lines_used, head=HEAD):
    if list(four["classes"]) != list(CLASSES):
        raise SystemExit("class order")
    arms = [("A", "Ah15", "A: with history"), ("A", "As15", "A: single visit"), ("B", "P2p", "B: P2"),
            ("B", "P1h15", "B: P1"), ("C", "linked", "C: linked"), ("C", "single", "C: single visit")]
    arms = [x for x in arms if x[0] in lines_used]
    out = ["| Architecture and arm | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
    facts = {}
    for m in ("TPG", "M2"):
        out.append(f"| **{MODEL[m]}** |" + " |" * len(HEAD))
        for line, arm, label in arms:
            cols = [[] for _ in HEAD]
            for c, mm in SETTINGS:
                if mm != m:
                    continue
                st = four["settings"][f"{c}_{m}"]["lines"][line]
                for lv in LEVELS[c]:
                    comp, = [x for x in st[str(lv)]["components"] if (x["first"], x["second"]) == (arm, "Scratch")]
                    tot, = [x for x in st[str(lv)]["contrasts"] if (x["first"], x["second"]) == (arm, "Scratch")]
                    check_pct(f"S13 {c} {m} {lv} {arm} all", tot["ci95"], tot["relative_pct_ci95"])
                    flag_rounding(f"S13 {c} {MODEL[m]} {lv} {label} all cells (printed %)", tot["relative_pct_ci95"], 2)
                    cols[0].append((side(*tot["ci95"]), tot["relative_pct_of_scratch"]))
                    for j, k in enumerate(ORDER, start=1):
                        x = comp["by_class"][k]
                        check_pct(f"S13 {c} {m} {lv} {arm} {CLASSES[k]}", x["ci95"], x["relative_pct_ci95"])
                        flag_rounding(f"S13 {c} {MODEL[m]} {lv} {label} {CLASSES[k]} (printed %)", x["relative_pct_ci95"], 2)
                        cols[j].append((side(*x["ci95"]), x["relative_pct_of_scratch"]))
            if any(len(x) != 10 for x in cols):
                raise SystemExit("ten combinations per row expected")
            facts[m, label] = cols
            out.append(f"| {label} | " + " | ".join(cell(x, False) for x in cols) + " |")
    return out, facts


def n_of(groups, s):
    return sum(x == s for g in groups for x, _ in g)


def main():
    for f in OUT.values():
        if f.exists():
            raise SystemExit(f"refusing to overwrite {f.name}")
    bh8, p6, four = (load(*INPUTS[k]) for k in ("bh8", "paired6", "four13"))
    t3, f3 = table3(bh8, p6)
    t4, f4 = detection(four, "AB", WORDS)
    s13e, f13 = detection(four, "ABC")
    # ---- counts quoted in the text (raise if any differs)
    want = {"A: with history − single visit": (14, 6, 0), "A: with history − Scratch": (11, 8, 1),
            "A: single visit − Scratch": (0, 5, 15), "B: P2 − Scratch": (19, 1, 0), "B: P1 − Scratch": (16, 4, 0),
            "B: P2 − P1": (6, 14, 0)}
    for k, v in want.items():
        got = tuple(n_of(f3[k], s) for s in ("below", "includes", "above"))
        if got != v:
            raise SystemExit(f"{k}: {got} != {v}")
    below_pts = sum(p < 0 for g in f3["A: single visit − Scratch"] for _, p in g)
    if below_pts != 4:
        raise SystemExit(f"single visit - Scratch point estimates below zero: {below_pts}")
    for (c, m), g in zip(SETTINGS, f3["next B: P2"]):
        LOG.append(f"P2 next larger size {c} {MODEL[m]}: " + ", ".join(f"{s} {p:+.1f}%" for s, p in g))
    msk_m2, hmp2_tpg = f3["next B: P2"][2], f3["next B: P2"][1]
    if any(s != "below" for s, _ in msk_m2 + hmp2_tpg):
        raise SystemExit("P2 next-size pattern")
    # t-PatchGNN linked arms of A and B: persistent classes below, newly detected above, in all 30
    for col, s in ((1, "below"), (2, "below"), (3, "above")):
        got = sum(x == s for lab in ("A: with history", "B: P2", "B: P1") for x, _ in f4["TPG", lab][col])
        pts = sum((p < 0) == (s == "below") for lab in ("A: with history", "B: P2", "B: P1") for _, p in f4["TPG", lab][col])
        LOG.append(f"t-PatchGNN A+B linked arms, {HEAD[col]}: {got}/30 {s}; point estimates on that side {pts}/30")
    m2_new = sum(x == "includes" for lab in ("A: with history", "B: P2", "B: P1") for x, _ in f4["M2", lab][3])
    LOG.append(f"HyperIMTS A+B linked arms, newly detected: {m2_new}/30 intervals include zero")
    m2_new40 = sum(x == "includes" for lab in ("A: with history", "B: P2", "B: P1", "C: linked") for x, _ in f13["M2", lab][3])
    LOG.append(f"HyperIMTS A+B+C linked arms, newly detected: {m2_new40}/40 intervals include zero")
    for col, s in ((1, "below"), (2, "below"), (3, "above")):
        got = sum(x == s for lab in ("A: with history", "B: P2", "B: P1", "C: linked") for x, _ in f13["TPG", lab][col])
        LOG.append(f"t-PatchGNN A+B+C linked arms, {HEAD[col]}: {got}/40 {s}")
    LOG.append("HyperIMTS A single visit, detected -> detected: " + cell(f4["M2", "A: single visit"][2], False))
    for name, lines in (("table3.md", t3), ("table4.md", t4), ("table_s13_part_e.md", s13e)):
        OUT[name].write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    digests = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(ROOT).as_posix()}" for p, _ in INPUTS.values()]
    OUT["summary_tables_log.txt"].write_text("\n".join(["inputs:", *digests, "", *LOG]) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(t3), "\n")
    print("\n".join(t4), "\n")
    print("\n".join(s13e), "\n")
    print("\n".join(LOG))


if __name__ == "__main__":
    main()
