"""Frozen statistical analysis (design v1.5, section 11): 210 primary rows, one BH pass; NB and sensitivities apart."""
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmarks.paper1_results_v1.build import bh
from benchmarks.paper1_results_v1.nb import nb_test as _nb_test
from . import accept, cohorts as CO, core as K, downstream as DS, models as M, pretrain as PT, provenance as P

PERMUTATIONS, BOOT, SEED = 20000, 2000, 2026112930
COHORTS = ("HMP2", "MSK")
LEVELS = {"HMP2": CO.HMP2.levels, "MSK": CO.MSK.levels}


def nb_test(values):
    """Nadeau-Bengio with explicit degenerate cases (the shared helper returns t = inf, p = 0 for constant zeros)."""
    v = np.asarray(values, float)
    out = {"folds": len(v), "mean_difference": float(v.mean()), "sd": float(v.std(ddof=1)), "favourable_folds": int(np.sum(v < 0)),
           "degenerate": False}
    if np.ptp(v) == 0:
        zero = bool(v[0] == 0)
        return {**out, "sd": 0.0, "degenerate": True, "t": 0.0 if zero else None, "p_nb": 1.0 if zero else None}
    raw = _nb_test(v)
    return {**out, "t": raw["t"], "p_nb": raw["p_nb"]}


def primary_list():
    """The 210 primary contrasts: (cohort, model, comparison, level, first, second)."""
    rows = []
    for cohort in COHORTS:
        for c, (one, two) in K.COMPARISONS.items():
            for level in LEVELS[cohort]:
                for model in M.MODELS:
                    for a, b in ((one, "Scratch"), (two, "Scratch"), (one, two)):
                        rows.append((cohort, model, c, level, a, b))
                rows.append((cohort, "M2 − TPG", c, level, one, two))
    if len(rows) != 210 or len(set(rows)) != 210:
        raise ValueError("The primary list must hold exactly 210 rows")
    return rows


# ------------------------------------------------------------------ loading
class Context:
    """What every archived task of this run must match: release, manifests, frozen inputs and pretraining files."""

    def __init__(self, root):
        from . import freeze as F
        self.root = Path(root)
        self.entry = {(c, m): F.formal_entry(self.root, c, m) for c in COHORTS for m in M.MODELS}
        self.manifest, self.cohort, self.space = {}, {}, {}
        for c in COHORTS:                       # inputs, code and environment of this very process: the same check as every training task
            self.cohort[c] = CO.load(c)
            self.manifest[c], self.space[c] = F.verify(self.root, c, self.cohort[c])
        self.pre, self.sheets = {}, {}

    def sheet(self, cohort, r, f):
        """Expected targets, true values and histories of one fold, rebuilt from the inputs and equal to the frozen record."""
        if (cohort, r, f) not in self.sheets:
            got = accept.sheet(self.cohort[cohort], self.space[cohort], r, f)
            if got[0] != self.manifest[cohort]["report"]["rosters"]["targets"][f"{r}{f}"]:
                raise ValueError("The target visits differ from the accepted manifest")
            self.sheets[cohort, r, f] = got
        return self.sheets[cohort, r, f]

    def initial(self, cohort, model, r, f, repeat):
        """Digests of the only admissible random (encoder, head) of one downstream task."""
        params = CO.HMP2_WIDE if self.entry[cohort, model].get("wide") else self.cohort[cohort].params
        net = M.make(model, self.space[cohort].width, M.downstream_seeds(model, r, f, repeat), CO.patch_width(params))
        return PT.state_digest(net.encoder.state_dict()), PT.state_digest(net.heads.state_dict())

    def pretraining(self, cohort, variant, model, comparison, repeat):
        key = cohort, variant, model, comparison, repeat
        if key not in self.pre:
            a = json.loads((PT.folder_for(self.root, *key) / "audit.json").read_text(encoding="utf-8"))
            want = {"variant": variant, "model": model, "comparison": comparison, "repeat": repeat, "entry": self.entry[cohort, model],
                    "transform": self.manifest[cohort]["report"]["transform"], "sampling_seed": K.SEEDS[repeat]}
            if any(a[k] != v for k, v in want.items()) or a["status"] not in ("stopped", "budget-truncated"):
                raise ValueError(f"Unfinished, misplaced or foreign pretraining: {key}")
            if not {"common", "own0", "own1"} <= set(a["encoders"]) <= {"common", "own0", "own1", "short"}:
                raise ValueError(f"The encoders of a pretraining run are incomplete: {key}")
            need = {(k.rstrip("01"), arm) for k in a["encoders"] for arm in ([int(k[-1])] if k.startswith("own") else (0, 1))}
            folder = PT.folder_for(self.root, *key)
            if {p.name for p in folder.glob("encoder_*.pt")} != {f"encoder_{n}_{arm}.pt" for n, arm in need}:
                raise ValueError(f"The encoder files of a pretraining run are not the published ones: {key}")
            for n, arm in sorted(need):
                PT.load_encoder(folder, n, arm)                             # content and step of the stored weights
            self.pre[key] = a
        return self.pre[key]

    def names(self):
        """(expected pretraining folders, expected downstream folders) of a complete run."""
        pre, down = set(), set()
        for c in COHORTS:
            for m in M.MODELS:
                for s in range(3):
                    runs = [("main", x) for x in K.COMPARISONS] + ([("nonewborn", x) for x in "AB"] if c == "HMP2" else [])
                    pre |= {PT.folder_for(self.root, c, v, m, x, s).name for v, x in runs}
                    for r in range(3):
                        for f in range(5):
                            down |= {DS.folder_for(self.root, c, m, r, f, k).name for k in
                                     [f"scratch_{s}"] + [f"{v}_{x}_{s}" for v, x in runs]}
        return pre, down

    def check_complete(self):
        pre, down = self.names()
        have = {p.name for p in (self.root / "pretrain").iterdir()}
        if have != pre:
            raise ValueError("Pretraining folders are missing or not part of this run")
        have = {p.name for p in (self.root / "downstream").iterdir() if not p.name.split("_", 4)[-1].startswith("dry_")}
        if have != down:
            raise ValueError("Downstream folders are missing or not part of this run")


def load(context, cohort, model, r, f, kind):
    folder = DS.folder_for(context.root, cohort, model, r, f, kind)
    audit = json.loads((folder / "audit.json").read_text(encoding="utf-8"))
    part = kind.split("_")
    repeat, report = int(part[-1]), context.manifest[cohort]["report"]
    want = {"cohort": cohort, "model": model, "r": r, "f": f, "kind": kind, "repeat": repeat, "evaluated": True,
            "entry": context.entry[cohort, model], "transform": report["transform"],
            "fingerprint": report["rosters"]["fingerprint"][f"{r}{f}"]}
    if any(audit[k] != v for k, v in want.items()):
        raise ValueError(f"Wrong, unevaluated or foreign task: {folder}")
    if audit["archive_sha256"] != P.sha(folder / "predictions.npz"):
        raise ValueError(f"Prediction archive changed: {folder}")
    source = (None, None) if part[0] == "scratch" else (part[0], part[1])
    need = DS.expected_fits(*source, LEVELS[cohort])
    mse = DS.recompute(folder / "predictions.npz")
    if set(audit["fits"]) != need or {f"{t}|{lv}" for t, rows in mse.items() for lv in rows} != need:
        raise ValueError(f"The fits or predictions of a task are not exactly the expected ones: {folder}")
    encoders = {}
    if source[0]:
        pre = context.pretraining(cohort, source[0], model, source[1], repeat)
        for tag, name, arm, _ in DS.arms_of(*source):
            step, digests = pre["encoders"][name + (str(arm) if name == "own" else "")]
            encoders[tag] = [name, arm, step, digests[0 if name == "own" else arm]]
    if audit["encoders"] != encoders or any(audit["fits"][k]["encoder_init_sha256"] != encoders[k.split("|")[0]][3]
                                            for k in need if k.split("|")[0] in encoders):
        raise ValueError(f"The encoders are not those of this run's pretraining: {folder}")
    scratch, head = context.initial(cohort, model, r, f, repeat)
    first = {} if repeat == 0 else {k: v["encoder_lr_ratio"] for k, v in json.loads((DS.folder_for(
        context.root, cohort, model, r, f, kind[:-1] + "0") / "audit.json").read_text(encoding="utf-8"))["fits"].items()}
    frozen = report["rosters"]["fits"][f"{r}{f}"]
    for k in sorted(need):
        t, level = k.split("|")
        done = DS.stored_fit(folder, f"{t}_{level}", int(level), repeat, encoders[t][3] if t in encoders else scratch, head, first.get(k))
        if done is None or done[0] != audit["fits"][k]:
            raise ValueError(f"The stored fits are not those of the audit: {folder}")
        if (done[0]["roster_sha256"], done[0]["validation_sha256"]) != (frozen[level], frozen["validation"]):
            raise ValueError(f"A fit did not use the frozen rosters: {folder}")
    fingerprint, truth = DS.target_record(folder / "predictions.npz")
    expected, true, past = context.sheet(cohort, r, f)
    if fingerprint != expected or audit["targets"] != expected:
        raise ValueError(f"The archived targets are not the frozen ones: {folder}")
    archive = np.load(folder / "predictions.npz")
    for got, want in ((truth, true), (archive["history_clr"], past)):
        if got.shape != want.shape or not np.allclose(got, want, rtol=1e-4, atol=1e-4):
            raise ValueError(f"The archived abundances are not those of the inputs: {folder}")
    for rows in (rows for levels in mse.values() for rows in levels.values()):
        if K.digest(sorted(rows)) != report["rosters"]["test"][f"{r}{f}"]:
            raise ValueError(f"The test patients are not the frozen ones: {folder}")
    return audit, mse, truth


class Results:
    """arm[cohort, model, tag, level][patient][(r, repeat)] and scratch[cohort, model, level][patient][(r, repeat)]."""

    def __init__(self):
        self.arm, self.scratch = defaultdict(lambda: defaultdict(dict)), defaultdict(lambda: defaultdict(dict))
        self.fold = defaultdict(dict)                                       # fold[cohort][patient, r] = f
        self.prints, self.truth, self.fits = {}, {}, []

    def same(self, key, value):
        if self.prints.setdefault(key, value) != value:
            raise ValueError(f"{key} differs between tasks")

    def add(self, audit, mse, truth, repeat):
        c, m, r, f = audit["cohort"], audit["model"], audit["r"], audit["f"]
        if audit["repeat"] != repeat or any(x["repeat"] != repeat for x in audit["fits"].values()):
            raise ValueError("A task belongs to another repeat")
        self.same(("fold", c, r, f), audit["fingerprint"])
        self.same(("transform", c), audit["transform"])
        self.same(("inputs", c, m), audit["entry"])
        self.same(("targets", c, r, f), audit["targets"])
        known = self.truth.setdefault((c, r, f), truth)
        if known.shape != truth.shape or not np.allclose(known, truth, rtol=1e-4, atol=1e-4):
            raise ValueError("True values differ between tasks")
        self.fits += [{"cohort": c, "model": m, "r": r, "f": f, "fit": k, **{x: v[x] for x in (
            "repeat", "best_update", "updates", "at_limit", "encoder_lr_ratio", "seconds")}} for k, v in audit["fits"].items()]
        for tag, levels in mse.items():
            for level, rows in levels.items():
                fit = audit["fits"][f"{tag}|{level}"]
                self.same(("roster", c, r, f, level), fit["roster_sha256"])
                self.same(("validation", c, r, f), fit["validation_sha256"])
                self.same(("head", c, m, r, f, repeat), fit["head_init_sha256"])
                self.same(("encoder lr", c, m, r, f, tag, level), fit["encoder_lr_ratio"])
                self.same(("test", c, r, f), sorted(rows))
                for pid, v in rows.items():
                    if not math.isfinite(v) or v < 0:
                        raise ValueError("Invalid patient error")
                    if self.fold[c].setdefault((pid, r), f) != f:
                        raise ValueError("A patient is tested in two folds of one repeat")
                    key = (r, repeat)
                    store = self.scratch[c, m, int(level)] if tag == "Scratch" else self.arm[c, m, tag, int(level)]
                    if key in store[pid]:
                        raise ValueError("Duplicate record")
                    store[pid][key] = v

    def check(self):
        need = {(r, s) for r in range(3) for s in range(3)}
        for (c, m, level), rows in self.scratch.items():
            if any(set(v) != need for v in rows.values()):
                raise ValueError("Scratch records are incomplete")
        for (c, m, tag, level), rows in self.arm.items():
            if set(rows) != set(self.scratch[c, m, level]) or any(set(v) != need for v in rows.values()):
                raise ValueError(f"Incomplete or mismatched records: {c} {m} {tag} {level}")


def load_all(context, models=M.MODELS, cohorts=COHORTS, sensitivity=True):
    out = Results()
    context.check_complete()
    for cohort in cohorts:
        for model in models:
            for r in range(3):
                for f in range(5):
                    for s in range(3):
                        out.add(*load(context, cohort, model, r, f, f"scratch_{s}"), s)
                        for c in K.COMPARISONS:
                            out.add(*load(context, cohort, model, r, f, f"main_{c}_{s}"), s)
                        if sensitivity and cohort == "HMP2":
                            for c in "AB":
                                out.add(*load(context, cohort, model, r, f, f"nonewborn_{c}_{s}"), s)
    out.check()
    return out


# ------------------------------------------------------------------ estimates
def paired(res, cohort, model, a, b, level):
    """{patient: {(r, repeat): difference}} of two tags, paired within the same fold and repeat."""
    s = res.scratch[cohort, model, level]
    x = res.arm[cohort, model, a, level]
    if b == "Scratch":
        return {p: {k: v - s[p][k] for k, v in rows.items()} for p, rows in x.items()}
    y = res.arm[cohort, model, b, level]
    if set(x) != set(y):
        raise ValueError("Arms cover different patients")
    return {p: {k: v - y[p][k] for k, v in rows.items()} for p, rows in x.items()}


def patient_mean(d):
    """Seeds within a repeat first, then repeats, with equal weights."""
    return {p: float(np.mean([np.mean([v for (r, _), v in rows.items() if r == q]) for q in sorted({r for r, _ in rows})]))
            for p, rows in d.items()}


def scratch_mean(res, cohort, model, level):
    return patient_mean(res.scratch[cohort, model, level])


def sign_flip(d, rng):
    d = np.asarray(d, float)
    observed, hits, left = abs(d.mean()), 0, PERMUTATIONS
    while left:
        n = min(left, 5000)
        hits += int(np.count_nonzero(np.abs((rng.choice((-1.0, 1.0), size=(n, len(d))) * d).mean(1)) >= observed - 1e-12))
        left -= n
    return (1 + hits) / (1 + PERMUTATIONS)


def estimate(d, scratch, rng):
    ids = sorted(d)
    if ids != sorted(scratch):
        raise ValueError("Scratch covers different patients")
    x, s = np.array([d[p] for p in ids]), np.array([scratch[p] for p in ids])
    p = sign_flip(x, rng)
    idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
    rel = x[idx].mean(1) / s[idx].mean(1)
    return {"n_patients": len(ids), "mean_difference": float(x.mean()), "ci95": [float(np.quantile(x[idx].mean(1), q)) for q in (.025, .975)],
            "scratch_mse": float(s.mean()),
            "relative": float(x.mean() / s.mean()), "relative_ci95": [float(np.quantile(rel, q)) for q in (.025, .975)],
            "share_first_better": float(np.mean(x < 0)), "p": p}


def fold_means(res, cohort, d):
    acc = defaultdict(lambda: defaultdict(list))
    for p, rows in d.items():
        for (r, s), v in rows.items():
            acc[r, res.fold[cohort][p, r]][s].append(v)
    if len(acc) != 15:
        raise ValueError("Expected 15 outer folds")
    return [float(np.mean([np.mean(v) for v in seeds.values()])) for _, seeds in sorted(acc.items())]


def tag(c, arm, suffix=""):
    return "Scratch" if arm == "Scratch" else f"{c}.{arm}{suffix}"


def row(res, cohort, model, c, level, a, b, number, suffix=""):
    rng = np.random.default_rng([SEED, number])
    head = {"cohort": cohort, "model": model, "comparison": c, "level": level, "first": a, "second": b}
    if model in M.MODELS:
        d = paired(res, cohort, model, tag(c, a, suffix), tag(c, b, suffix), level)
        e = estimate(patient_mean(d), scratch_mean(res, cohort, model, level), rng)
        return {**head, **e, "nb": nb_test(fold_means(res, cohort, d))}
    parts = {m: paired(res, cohort, m, tag(c, a, suffix), tag(c, b, suffix), level) for m in M.MODELS}
    m2, tpg = (parts[m] for m in M.MODELS)
    if set(m2) != set(tpg) or any(set(m2[p]) != set(tpg[p]) for p in m2):
        raise ValueError("Models were evaluated on different patients, folds or repeats")
    did = {p: {k: v - tpg[p][k] for k, v in rows.items()} for p, rows in m2.items()}
    mean = patient_mean(did)
    ids = sorted(mean)
    x = np.array([mean[p] for p in ids])
    p = sign_flip(x, rng)
    idx = rng.integers(0, len(ids), size=(BOOT, len(ids)))
    cols = {m: (np.array([patient_mean(parts[m])[q] for q in ids]),
                np.array([scratch_mean(res, cohort, m, level)[q] for q in ids])) for m in M.MODELS}
    rel = {m: d[idx].mean(1) / s[idx].mean(1) for m, (d, s) in cols.items()}
    diff = rel["M2"] - rel["TPG"]
    return {**head, "n_patients": len(ids), "mean_difference": float(x.mean()),
            "ci95": [float(np.quantile(x[idx].mean(1), v)) for v in (.025, .975)], "p": p,
            "share_first_better": float(np.mean(x < 0)),
            "relative_by_model": {m: float(d.mean() / s.mean()) for m, (d, s) in cols.items()},
            "relative_difference_ci95": [float(np.quantile(diff, v)) for v in (.025, .975)],
            "scratch_mse_by_model": {m: float(s.mean()) for m, (_, s) in cols.items()},
            "nb": nb_test(fold_means(res, cohort, did))}


def add_q(rows):
    for r, q in zip(rows, bh([r["p"] for r in rows]), strict=True):
        r["q_bh"] = float(q)
    return rows


def primary(res):
    return add_q([row(res, *key, number) for number, key in enumerate(primary_list())])


def newborn(res):
    keys = [("HMP2", m, c, level, a, b) for c in "AB" for level in DS.SENSITIVITY_LEVELS for m in M.MODELS
            for a, b in ((K.COMPARISONS[c][0], "Scratch"), (K.COMPARISONS[c][1], "Scratch"), K.COMPARISONS[c])]
    if len(keys) != 24:
        raise ValueError("The newborn sensitivity holds 24 rows")
    return add_q([row(res, *k, 1000 + n, ".nonewborn") for n, k in enumerate(keys)])


def own_step(res):
    keys = [(c, m, comp, level, a, b) for c in COHORTS for comp, (one, two) in K.COMPARISONS.items()
            for level in DS.SENSITIVITY_LEVELS for m in M.MODELS
            for a, b in ((one, "Scratch"), (two, "Scratch"), (one, two))]
    if len(keys) != 72:
        raise ValueError("The own-step sensitivity holds 72 rows")
    return add_q([row(res, *k, 2000 + n, ".own") for n, k in enumerate(keys)])
