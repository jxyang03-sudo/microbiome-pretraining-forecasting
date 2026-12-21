"""Error by detection status (four classes) for comparisons A, B and C, with the main-analysis method (post hoc, exploratory).

Classes: the amendment-10 definition, reused unchanged from `submission/unified_abc_v1_detection/decompose.py`. A target cell
is detected when its closed composition is positive (before eps); the reference is the patient's last history visit. Each
target cell falls into one of four classes (reference -> target):
  0 not_detected->not_detected, 1 not_detected->detected, 2 detected->not_detected, 3 detected->detected.
The contribution of a class is its summed squared CLR error divided by all target cells of the patient (`decompose.split`),
so the four contributions add up to the patient MSE, and contributions of a difference add up to the paired difference.

Arms per setting (cohort x model), 45 tasks each, all paired with the frozen Scratch task of the same repeat, fold and seed:
  A  Ah15, As15 (A supplement runs; posthoc6.check_pair)
  B  P2p, P1h15 (B supplement runs; posthoc6.check_pair)
  C  linked, single (frozen task main_C_{s}, common best step; posthoc11.check_pair); own-step tags are not summarised.
Per patient: seed mean within repeat, then the mean over repeats (vectors). Bootstrap exactly as
figure_data_20261210/fig_data.py: one generator per setting with seed 2026121001, one draw matrix of 2,000 x n patients per
level in increasing level order, shared by every line, arm, class and contrast of that level.
Per line and level: the share of target cells in each class (patients weighted equally); per arm the contribution and the
within-class MSE (macro contribution / macro share, ratio recomputed on each draw) of each class; per main contrast the
component of each class (posthoc9.b_context.contrast: estimate, 95% interval, % of the Scratch macro MSE, share of patients
with a lower first arm).

Gates (any failure stops the run before writing):
  - every pairing check; complete patients and (repeat, seed) records; equal class shares of a patient in every task;
  - the rebuilt detection cells equal the frozen sheet; archive features and targets are the frozen ones (decompose);
    the archived target and history CLR values of every Scratch archive equal the frozen sheet (frozen stats.load
    tolerance, relative and absolute 1e-4), so the class code of each cell belongs to that cell;
  - per patient and task, the four contributions add up to the archive-recomputed patient MSE (relative 1e-9);
  - per patient, the four macro components add up to the scalar patient mean, and per contrast to its difference;
  - the macro MSE of the three arms and the three main contrasts of each line, with intervals, equal the checked_v2 files
    (A, B) and posthoc11/c_frozen.json (C), all SHA-256 checked.
Post hoc and exploratory; estimates and 95% intervals only, no p or q (multiplicity plan of 2026-12-12). Read-only on every
run folder; one aggregate JSON written exclusively; no per-patient value.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

from submission.unified_abc_v1_detection import decompose as D

OUT = Path("benchmarks/unified_abc_v1_posthoc13/four13.json")
COHORTS, MODELS = ("HMP2", "MSK"), ("M2", "TPG")
LEVELS = {"HMP2": (8, 16, 32, 48, 64), "MSK": (8, 16, 32, 64, 128)}      # frozen cohorts.Params.levels
LINES = {"A": {"arms": {"Ah15": "A.P1.Ah15", "As15": "A.P1.As15"},
               "main": (("Ah15", "As15"), ("Ah15", "Scratch"), ("As15", "Scratch"))},
         "B": {"arms": {"P2p": "B.P2.P2p", "P1h15": "B.P1.P1h15"},
               "main": (("P2p", "P1h15"), ("P2p", "Scratch"), ("P1h15", "Scratch"))},
         "C": {"arms": {"linked": "C.linked", "single": "C.single"},
               "main": (("linked", "single"), ("linked", "Scratch"), ("single", "Scratch"))}}
C_FILE = Path("benchmarks/unified_abc_v1_posthoc11/c_frozen.json")
C_SHA256 = "099e54fc9d0d4b2f0d3165114c8df8f63fdfb0b60c612b4fe76f4fca2607da85"
BOOT, SEED, MIN_VALID = 2000, 2026121001, 1900                           # fig_data.py; valid draws for a ratio interval
SUM_TOL, GATE_TOL = 1e-9, 1e-12
ABUNDANCE_RTOL = ABUNDANCE_ATOL = 1e-4                                    # frozen stats.load: archive CLR vs inputs
NOTE = ("Post hoc, exploratory. Squared CLR error split by detection status (amendment-10 classes: last history visit -> "
        "target, detected = positive closed composition). Contributions are class sums over all target cells of a patient "
        "and add up to the patient MSE; components of a contrast add up to the paired difference. Point estimates and 95% "
        "patient-bootstrap intervals (draws shared with the main analysis) only; no test, no p or q value.")


# ------------------------------------------------------------------ reading
def load(folder):
    """(errors by tag and level, audit, fixed arrays, predictions, raw bytes) of one task; the archive is read once."""
    from submission.unified_abc_v1_posthoc6 import paired6 as P6
    folder = Path(folder)
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    raw = (folder / "predictions.npz").read_bytes()
    if not audit.get("evaluated") or audit["archive_sha256"] != hashlib.sha256(raw).hexdigest():
        raise ValueError(f"Unevaluated task or changed archive: {folder}")
    res = P6.recompute(io.BytesIO(raw))
    a = np.load(io.BytesIO(raw))
    fixed = {k: a[k] for k in a.files if not k.startswith("pred|")}
    preds = {k: a[k] for k in a.files if k.startswith("pred|")}
    return res, audit, fixed, preds, raw


def folders(roots, cohort, model, r, f, s):
    """{line: folder}; A and B arms have one folder each, C one folder holding both arms."""
    key = f"{cohort}_{model}_r{r}_f{f}"
    return {"Scratch": Path(roots["frozen"]) / f"{key}_scratch_{s}",
            **{arm: Path(roots[line]) / f"{key}_{arm}_{s}" for line in "AB" for arm in LINES[line]["arms"]},
            "C": Path(roots["frozen"]) / f"{key}_main_C_{s}"}


class Store:
    def __init__(self, cohort):
        self.cohort, self.scalar, self.vector, self.shares = cohort, {}, {}, {}

    def put(self, arm, level, p, r, s, value, parts):
        if not np.isfinite(value) or value < 0 or not np.all(np.isfinite(parts)):
            raise ValueError("Invalid patient error")
        if not D.close(float(parts.sum()), value, value, SUM_TOL):
            raise ValueError("The four classes do not add up to the patient MSE")
        for store, v in ((self.scalar, value), (self.vector, parts)):
            cell = store.setdefault((arm, int(level)), {}).setdefault(p, {})
            if (r, s) in cell:
                raise ValueError("duplicate")
            cell[r, s] = v

    def share(self, p, r, value):
        """The class shares of a patient are a property of the data: equal in every task, fold position and repeat."""
        known = self.shares.setdefault(p, value)
        if known.tolist() != value.tolist():
            raise ValueError("The cells of a patient differ between tasks")


def account(store, arm, tag, res, preds, fixed, code, r, s, levels):
    truth, owner, people = fixed["truth_clr"].astype(float), fixed["row_person"], [str(p) for p in fixed["people"]]
    if code.shape != truth.shape:
        raise ValueError("The class codes do not cover the target cells")
    if sorted(res[tag], key=int) != levels or sorted(k.split("|")[2] for k in preds if k.split("|")[1] == tag) != sorted(levels):
        raise ValueError(f"{arm}: levels of the errors and predictions differ")
    for level in levels:
        err = (preds[f"pred|{tag}|{level}"].astype(float) - truth) ** 2
        for i, p in enumerate(people):
            rows = owner == i
            store.put(arm, level, p, r, s, res[tag][level][p], D.split(err[rows], code[rows]))


def read_setting(cohort, model, roots, read, code_of, same_audit, pair_ab, pair_c, c_levels):
    """Store of Scratch and the six arms of one setting; 45 Scratch tasks and 45 tasks per A/B arm and for C."""
    levels = [str(v) for v in LEVELS[cohort]]
    store, n = Store(cohort), 0
    for r in range(3):
        for f in range(5):
            for s in range(3):
                where = folders(roots, cohort, model, r, f, s)
                sc, s_audit, s_fixed, s_preds, s_raw = read(where["Scratch"])
                if (s_audit["cohort"], s_audit["model"], s_audit["r"], s_audit["f"]) != (cohort, model, r, f) \
                        or set(sc) != {"Scratch"} or sorted(sc["Scratch"], key=int) != levels:
                    raise ValueError("Scratch task identity or level set differs from the expected folder")
                code = code_of(cohort, r, f, s_fixed, s_raw)
                for i, p in enumerate(str(p) for p in s_fixed["people"]):
                    store.share(p, r, D.share(code[s_fixed["row_person"] == i]))
                account(store, "Scratch", "Scratch", sc, s_preds, s_fixed, code, r, s, levels)
                for line in "AB":
                    for arm, tag in LINES[line]["arms"].items():
                        res, audit, fixed, preds, _ = read(where[arm])
                        if set(res) != {tag}:
                            raise ValueError(f"unexpected tags {sorted(res)}")
                        pair_ab(arm, tag, res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), levels)
                        account(store, arm, tag, res, preds, fixed, code, r, s, levels)
                        n += 1
                res, audit, fixed, preds, _ = read(where["C"])
                pair_c(res, audit, fixed, s_audit, s_fixed, (cohort, model, r, f), s, c_levels(cohort), same_audit)
                for arm, tag in LINES["C"]["arms"].items():
                    account(store, arm, tag, res, preds, fixed, code, r, s, levels)
                n += 1
    if n != 45 * 5:
        raise ValueError(f"expected {45 * 5} arm tasks, read {n}")
    need = {(r, s) for r in range(3) for s in range(3)}
    ids = sorted(store.scalar["Scratch", LEVELS[cohort][0]])
    if sorted(store.shares) != ids:
        raise ValueError("Class shares do not cover the test patients")
    for arm in ("Scratch", *(a for x in LINES.values() for a in x["arms"])):
        for lv in LEVELS[cohort]:
            for got in (store.scalar.get((arm, lv), {}), store.vector.get((arm, lv), {})):
                if sorted(got) != ids or any(set(got[p]) != need for p in ids):
                    raise ValueError(f"{arm} {lv}: patients or (repeat, seed) records incomplete")
    return store


# ------------------------------------------------------------------ summaries
def ratio(num, den, idx):
    """Ratio of macro means and its interval over the draws with a positive denominator (None if fewer than MIN_VALID)."""
    if den.mean() <= 0:
        return None
    a, b = num[idx].mean(1), den[idx].mean(1)
    ok = b > 0
    ci = [float(np.quantile(a[ok] / b[ok], q)) for q in (.025, .975)] if ok.sum() >= MIN_VALID else None
    return {"estimate": float(num.mean() / den.mean()), "ci95": ci, "valid_draws": int(ok.sum())}


def summarise(store, levels, patient_mean, contrast, q, boot=BOOT, seed=SEED):
    """{line: {level: row}}; one draw matrix per level (increasing order), shared by all lines."""
    rng = np.random.default_rng(seed)
    out = {line: {} for line in LINES}
    for lv in sorted(levels):
        ids = sorted(store.scalar["Scratch", lv])
        idx = rng.integers(0, len(ids), size=(boot, len(ids)))
        share = np.array([store.shares[p] for p in ids])
        arms_all = ("Scratch", *(a for x in LINES.values() for a in x["arms"]))
        pm = {a: np.array([patient_mean(store.scalar[a, lv][p]) for p in ids]) for a in arms_all}
        vec = {a: D.patient_mean({p: store.vector[a, lv][p] for p in ids}) for a in arms_all}
        pm4 = {a: np.array([vec[a][p] for p in ids]) for a in arms_all}
        for a in arms_all:
            if not all(D.close(float(x), float(y), float(y), SUM_TOL) for x, y in zip(pm4[a].sum(1), pm[a])):
                raise ValueError(f"{a} {lv}: the classes do not add up to the patient mean")
        if not np.all(pm["Scratch"] > 0):
            raise ValueError("Scratch MSE must be positive")
        sc = (pm["Scratch"].mean(), pm["Scratch"][idx].mean(1))
        cells = {"estimate": share.mean(0).tolist(), "ci95": [q(share[idx, k].mean(1)) for k in range(4)]}
        for line, spec in LINES.items():
            arms = ("Scratch", *spec["arms"])
            row = {"n_test_patients": len(ids), "cell_share": cells, "macro_mse": {}, "contrasts": [], "classes": {},
                   "components": []}
            for a in arms:
                row["macro_mse"][a] = [float(pm[a].mean()), *q(pm[a][idx].mean(1))]
                row["classes"][a] = {"contribution": [[float(pm4[a][:, k].mean()), *q(pm4[a][idx, k].mean(1))] for k in range(4)],
                                     "within_class_mse": [ratio(pm4[a][:, k], share[:, k], idx) for k in range(4)]}
            for a, b in spec["main"]:
                total = contrast(a, b, pm[a] - pm[b], idx, sc)
                row["contrasts"].append(total)
                d4 = pm4[a] - pm4[b]
                parts = [contrast(a, b, d4[:, k], idx, sc) for k in range(4)]
                if not D.close(sum(x["mean_difference"] for x in parts), total["mean_difference"], sc[0], SUM_TOL):
                    raise ValueError(f"{line} {lv} {a} - {b}: the components do not add up to the difference")
                row["components"].append({"first": a, "second": b, "mean_difference": total["mean_difference"],
                                          "by_class": parts})
            out[line][str(lv)] = row
    return out


def close(x, y, tol=GATE_TOL):
    return abs(x - y) <= tol * max(1.0, abs(y))


def check_main(rows, ref, line):
    """Macro MSE of the line's three arms and its three main contrasts, with intervals, equal the reference levels.
    The checked_v2 files (A, B) hold no interval of the relative difference; it is compared where recorded (C)."""
    spec = LINES[line]
    if sorted(rows, key=int) != sorted(ref, key=int):
        raise ValueError(f"{line}: levels differ from the reference")
    for lv, row in rows.items():
        want = ref[lv]
        if row["n_test_patients"] != want["n_test_patients"]:
            raise ValueError(f"{line} {lv}: patient count differs from the reference")
        for a in ("Scratch", *spec["arms"]):
            if not all(close(x, y) for x, y in zip(row["macro_mse"][a], want["macro_mse"][a], strict=True)):
                raise ValueError(f"{line} {lv} {a}: macro MSE differs from the reference")
        ref_c = {(c["first"], c["second"]): c for c in want["contrasts"]}
        if [(c["first"], c["second"]) for c in row["contrasts"]] != list(spec["main"]) or not set(spec["main"]) <= set(ref_c):
            raise ValueError(f"{line} {lv}: main contrasts missing")
        for c in row["contrasts"]:
            w = ref_c[c["first"], c["second"]]
            pairs = [(c["mean_difference"], w["mean_difference"]), *zip(c["ci95"], w["ci95"], strict=True),
                     (c["relative_pct_of_scratch"], w["relative_pct_of_scratch"]),
                     (c["share_first_better"], w["share_first_better"])]
            if "relative_pct_ci95" in w:            # in c_frozen.json; the checked_v2 files (A, B) do not record it
                pairs += list(zip(c["relative_pct_ci95"], w["relative_pct_ci95"], strict=True))
            elif line == "C":
                raise ValueError(f"C {lv}: the reference lacks the relative interval")
            if not all(close(x, y) for x, y in pairs):
                raise ValueError(f"{line} {lv} {c['first']} - {c['second']}: differs from the reference")


def read_c_reference(path=C_FILE, want=C_SHA256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != want:
        raise ValueError("c_frozen.json changed")
    return json.loads(raw)


# ------------------------------------------------------------------ the run
class Codes:
    """Class code of every target cell of a fold, from the frozen inputs (decompose.collect), checked per archive."""

    def __init__(self, context, target_record):
        self.context, self.target_record, self.sheets = context, target_record, {}

    def __call__(self, cohort, r, f, fixed, raw):
        space = self.context.space[cohort]
        if (cohort, r, f) not in self.sheets:
            got, want = D.detection(self.context.cohort[cohort], space, r, f), self.context.sheet(cohort, r, f)
            if got[0] != want[0] or not np.array_equal(got[1], want[1]) or not np.array_equal(got[2], want[2]):
                raise ValueError("The rebuilt cells are not those of the frozen sheet")
            self.sheets[cohort, r, f] = got
        digest, true, past, seen, before = self.sheets[cohort, r, f]
        if [str(x) for x in fixed["features"]] != list(space.names) or self.target_record(io.BytesIO(raw))[0] != digest:
            raise ValueError("The archive features or targets are not the frozen ones")
        for got, want in ((fixed["truth_clr"], true), (fixed["history_clr"], past)):      # frozen stats.load, same tolerance
            if got.shape != want.shape or not np.allclose(got, want, rtol=ABUNDANCE_RTOL, atol=ABUNDANCE_ATOL):
                raise ValueError("The archived abundances are not those of the inputs")
        return D.classes(fixed, seen, before)


def run(out):
    from submission.unified_abc_v1 import common as C
    from submission.unified_abc_v1_posthoc6 import paired6 as P6
    from submission.unified_abc_v1_posthoc8 import bh8 as B8
    from submission.unified_abc_v1_posthoc9 import b_context as BC
    from submission.unified_abc_v1_posthoc11 import c_frozen as CF
    out = Path(out)
    for r in (C.ROOT, P6.FROZEN, P6.A_ROOT, P6.B_ROOT):
        if Path(r).resolve() in (out.resolve(), *out.resolve().parents):
            raise ValueError("The output must not lie in a run folder")
    if out.exists():
        raise FileExistsError(out)
    checked, c_ref = B8.read_checked(), read_c_reference()
    stats, DS = C.module("stats"), C.module("downstream")
    if tuple(stats.COHORTS) != COHORTS or any(tuple(stats.LEVELS[c]) != LEVELS[c] for c in COHORTS):
        raise ValueError("Cohorts or levels differ from the frozen package")
    codes = Codes(stats.Context(C.ROOT), DS.target_record)
    roots = {"frozen": P6.FROZEN, "A": P6.A_ROOT, "B": P6.B_ROOT}

    def store_of(c, m):
        return read_setting(c, m, roots, load, codes, P6.SAME_AUDIT, P6.check_pair, CF.check_pair, CF.tag_levels)

    def reference(line, c, m):
        return c_ref["settings"][f"{c}_{m}"]["levels"] if line == "C" else checked[line, c, m]["levels"]

    produce(out, lambda: build(store_of, reference, P6.patient_mean, BC.contrast, BC.q,
                               {**B8.CHECKED_SHA256, "c_frozen.json": C_SHA256}))


def build(store_of, reference, patient_mean, contrast, q, sums, boot=BOOT):
    """The complete result; every gate of every setting passes before anything is returned."""
    settings = {}
    for c in COHORTS:
        for m in MODELS:
            rows = summarise(store_of(c, m), LEVELS[c], patient_mean, contrast, q, boot=boot)
            for line in LINES:
                check_main(rows[line], reference(line, c, m), line)
            settings[f"{c}_{m}"] = {"cohort": c, "model": m, "tasks_read": 45 * 6, "lines": rows}
    return {"note": NOTE, "classes": list(D.CLASSES), "lines": {k: {"arms": v["arms"], "main": v["main"]} for k, v in LINES.items()},
            "bootstrap": {"draws": boot, "seed": SEED, "scheme": "fig_data.py", "minimum_valid_ratio_draws": MIN_VALID},
            "references_sha256": sums, "settings": settings}


def produce(out, make):
    """Build the whole result first; publish (exclusive) only if no gate failed."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    blob = json.dumps(json.loads(json.dumps(make(), allow_nan=False)), indent=1).encode("utf-8")
    D.publish(out, blob)
    print(out, hashlib.sha256(blob).hexdigest())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args(argv)
    run(OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
