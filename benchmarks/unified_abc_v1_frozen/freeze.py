"""Accepted inputs, one manifest per cohort, and the release record that training stages consume.

Every task recomputes the content digest of the cohort, the digest of all imported code and the environment and compares
them with the manifest; the manifest and release digests are part of every task's entry record.
"""
import csv
import json
import math
from pathlib import Path
import re

from . import accept, cohorts as C, core as K, models as M, pretrain as PT, provenance as P, stopping, tasks

ACCESSIONS = Path("data/curated_metagenomic_data_20261122/export_accessions_20261124/metadata_accessions.tsv")
PRIOR_FOLDS = Path("benchmarks/hmp2_strict_abc_v1/runs/formal_after_41595268/M2_A_2026112511")
HOURS, SEGMENT, GIB = 240.0, 120.0, 32.0        # 4-week exception of HMP2 TPG: hours at 300 S, per 150 S segment, peak memory


def accessions():
    rx, out = re.compile(r"\b(?:[SED]RR\d+|SAM(?:N|EA|D)\d+|[SED]RS\d+)\b"), {}
    with open(ACCESSIONS, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out.setdefault(f"{r['study_name']}|{r['subject_id']}", set()).update(rx.findall(r["NCBI_accession"] or ""))
    return out


def asv_profiles(root=Path("data/msk_allohct_16s_20261124")):
    """fine(person, day) for the MSK identity check: day-averaged ASV composition of one patient."""
    from benchmarks.msk_validation_v1 import data as D
    samples = list(D.rows(root / D.FILES[33076496]))
    dates = D.eligible_samples(samples, D.rows(root / D.FILES[26770931]))
    counts, by = {}, {}
    for r in D.rows(root / D.FILES[26393788]):
        if r["SampleID"] in dates:
            row = counts.setdefault(r["SampleID"], {})
            row[r["ASV"]] = row.get(r["ASV"], 0) + int(r["Count"])
    for sid, (pid, day) in dates.items():
        if sum(counts.get(sid, {}).values()) > 0:
            by.setdefault(("MSK|" + pid, int(day)), []).append(counts[sid])

    def fine(person, day):
        out = {}
        for s in by[person, day]:
            total = sum(s.values())
            for a, n in s.items():
                out[a] = out.get(a, 0.0) + n / total / len(by[person, day])
        return out
    return fine


def check_prior_folds():
    """The outer folds must be those of the archived runs (fold fingerprints of the previous HMP2 experiments)."""
    from benchmarks.hmp2_extpretrain_v2 import run_v2 as V
    shared, out = V.shared(), {}
    for r in range(3):
        for f in range(5):
            audit = json.loads((PRIOR_FOLDS / f"r{r}_f{f}" / "audit.json").read_text(encoding="utf-8"))
            if V.fold_context(shared, r, f)["fingerprint"] != audit["fold_fingerprint"]:
                raise ValueError("The outer folds differ from the archived runs")
            out[f"{r}{f}"] = audit["fold_fingerprint"]
    return out


def holdout_rule(cohort):
    """15% per source if C can be built for all seeds, otherwise 10%. Returns the fraction the rule gives."""
    sources = {k: p.source for k, p in cohort.pool.items()}
    for fraction in (.15, .10):
        try:
            tasks.c_lists(cohort, set(cohort.pool) - K.holdout(sources, fraction))
            return fraction
        except ValueError as e:
            reason = str(e)
    raise ValueError(f"C cannot be built with either holdout fraction: {reason}")


def encode_pool(cohort, space):
    return C.encode(cohort, space, [cohort.pool[k] for k in sorted(cohort.pool)])


def prepare(root, name, passes):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    cohort = C.load(name)
    if holdout_rule(cohort) != cohort.params.holdout:
        raise ValueError("The pretraining holdout does not follow the rule")
    space = C.fit_space(cohort)
    space.save(root / f"space_{name}.npz")
    space = C.Space.load(root / f"space_{name}.npz")
    report = accept.full(cohort, space, encode_pool(cohort, space), passes, accessions() if name == "HMP2" else None,
                         None if name == "HMP2" else asv_profiles())
    if name == "HMP2":
        report["prior folds"] = check_prior_folds()
    manifest = {"cohort": name, "content": cohort.content_digest(), "params": P.settings(cohort.params), "passes": passes,
                "space": P.sha(root / f"space_{name}.npz"), "report": report, "code": P.code_digest(), "environment": P.environment()}
    P.write_json_atomic(root / f"manifest_{name}.json", manifest)
    return manifest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify(root, name, cohort):
    m = read(root / f"manifest_{name}.json")
    for key, value in (("cohort", name), ("content", cohort.content_digest()), ("code", P.code_digest()),
                       ("environment", P.environment()), ("space", P.sha(root / f"space_{name}.npz"))):
        if m[key] != json.loads(json.dumps(value)):
            raise ValueError(f"The {key} differs from the accepted manifest")
    space = C.Space.load(root / f"space_{name}.npz")
    if space.digest() != m["report"]["transform"]:
        raise ValueError("The stored transformation is not the accepted one")
    return m, space


def width_record(root):
    path = Path(root) / "width.json"
    return read(path) if path.exists() else None


def is_wide(root, name, model):
    rec = width_record(root)
    return bool(rec and rec["wide"] and name == "HMP2" and model == "TPG")


def task(root, name, model, formal):
    """(cohort, space, entry) of one task. `formal` tasks need the release record."""
    cohort = C.load(name)
    _, space = verify(root, name, cohort)
    wide = is_wide(root, name, model)
    if wide:
        cohort.params = C.HMP2_WIDE
    entry = {"manifest": P.sha(root / f"manifest_{name}.json"), "wide": wide, "release": None}
    if formal:
        entry = formal_entry(root, name, model)
    return cohort, space, json.loads(json.dumps(entry))


def formal_entry(root, name, model):
    """The entry record every formal task of (cohort, model) must carry."""
    root = Path(root)
    rel = read(root / "release.json")
    for c in ("HMP2", "MSK"):
        if rel["manifests"][c] != P.sha(root / f"manifest_{c}.json"):
            raise ValueError("The release belongs to other manifests")
    if rel["width"] != P.sha(root / "width.json"):
        raise ValueError("The TPG width record changed after the release")
    return {"manifest": P.sha(root / f"manifest_{name}.json"), "wide": is_wide(root, name, model), "release": P.sha(root / "release.json")}


# ------------------------------------------------------------------ preflight
UPDATES = 24                        # timing, two-node comparison and real updates right before the 150 S boundary
LABELS = ("a", "b", "whole", "slices")
# What the continuous and the resumed run must share: sampling, parameters, optimisers, validation losses, selection, full state.
SAME = ("host", "S", "boundary", "updates", "trained", "extended", "status", "history", "base", "best_step", "arm_best", "stream",
        "networks", "optimisers", "selected", "state")


def preflight_path(root, name, model, comparison, label, wide=None):
    wide = is_wide(root, name, model) if wide is None else wide
    return Path(root) / "preflight" / f"{name}_{model}{'_wide' if wide else ''}_{comparison}_{label}.json"


def deep_digest(value):
    """Digest of a nested checkpoint: tensors by content, everything else by value."""
    import hashlib

    import torch
    h = hashlib.sha256()

    def walk(v):
        if torch.is_tensor(v):
            h.update(str((tuple(v.shape), str(v.dtype))).encode())
            h.update(v.contiguous().numpy().tobytes())
        elif isinstance(v, dict):
            for k in v:
                h.update(repr(k).encode())
                walk(v[k])
        elif isinstance(v, (list, tuple)):
            h.update(f"[{len(v)}".encode())
            for x in v:
                walk(x)
        else:
            h.update(repr(v).encode())
    walk(value)
    return h.hexdigest()


def fast_forward(run, step):
    """Bring a fresh run to `step` through its own production loop without computing updates.

    Sampling, coverage, supervision digests, validation points and stopping are the real ones; weights stay at their
    initial values and the validation losses are scripted (falling steadily from three times the baseline), so that the
    rule is still running at `step` and the real losses that follow take part in the selection.
    """
    from unittest import mock
    base, count = list(run.stop.base), lambda net, opt, batch, p2, seed: \
        int(batch["q_mask"].sum()) * batch["targets"].shape[-1] if p2 else int(batch["target_mask"].sum())
    with mock.patch.object(PT, "train_step", count), \
            mock.patch.object(PT, "panel_loss", lambda net, panel, arm, p2: base[arm] * (3 - .002 * len(run.stop.history))):
        while run.step < step:
            run.advance()
    return run


def boundary(root, name, model, comparison, label, make, entry, out):
    """Resume at the real 150 S boundary: real inputs, unchanged stopping constants, production executor.

    Both labels are fast-forwarded to 150 S - UPDATES and then train for real, across 150 S, up to the next validation
    point. whole: one process. slices: the executor must leave the process at 150 S; the next call continues from disk.
    """
    import socket

    import torch

    dest = out.with_suffix(".task")
    ck = dest / "checkpoint_0.pt"
    start = lambda run: fast_forward(run, stopping.FIRST * run.plan.S - UPDATES)  # noqa: E731
    if label == "slices":
        crossed = ck.exists() and torch.load(ck, weights_only=False)["stop"]["extended"]
        code = PT.execute(make if ck.exists() else lambda: start(make()), dest, entry, 0.0 if crossed else 1e9)
        if code != 75 or not crossed:
            return code
    else:
        dest.mkdir(mode=0o700, parents=True)
        run = start(make())
        while run.step <= stopping.FIRST * run.plan.S or not run.stop.is_point(run.step):
            run.advance()
        PT.write_atomic(ck, run.state())
    state = torch.load(ck, weights_only=False)
    stop = state["stop"]
    lines = (dest / "slices.txt").read_text(encoding="utf-8").splitlines() if label == "slices" else []
    P.write_json_atomic(out, {"cohort": name, "model": model, "comparison": comparison, "label": label, "entry": entry,
                              "host": socket.gethostname(), "state": deep_digest(state), "S": stop["S"],
                              "boundary": stopping.FIRST * stop["S"], "updates": state["step"], "trained": UPDATES,
                              "extended": stop["extended"], "status": stop["status"], "history": stop["history"][-2:],
                              "base": stop["base"], "best_step": stop["best_step"], "arm_best": stop["arm_best"],
                              "stream": state["stream"], "networks": deep_digest(state["nets"]), "optimisers": deep_digest(state["opts"]),
                              "selected": deep_digest(state["keep"]),
                              "slices": [[s.split()[0], int(s.split()[-1]), int(s.split()[2])] for s in lines]})
    return 0


def preflight(root, name, model, comparison, label):
    """a / b: timing and the same updates on two nodes. whole / slices: exact resume across the 150 S boundary."""
    import socket
    import time
    cohort, space, entry = task(root, name, model, False)
    enc = encode_pool(cohort, space)
    make = lambda: PT.Run(cohort, space, enc, comparison, model, 0)  # noqa: E731
    out = preflight_path(root, name, model, comparison, label)
    out.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if out.exists():
        raise FileExistsError(out)
    if label in ("whole", "slices"):
        return boundary(root, name, model, comparison, label, make, entry, out)
    run, t = make(), time.perf_counter()
    while run.step < UPDATES:
        run.advance()
    sec = (time.perf_counter() - t) / UPDATES
    t = time.perf_counter()
    losses = [PT.panel_loss(n, run.panel, a, run.p2[a]) for a, n in enumerate(run.nets)]
    val, s = time.perf_counter() - t, run.plan.S
    hours = lambda k: round((k * s * sec + (k * s // run.stop.interval + 1) * val) / 3600, 2)  # noqa: E731
    P.write_json_atomic(out, {"cohort": name, "model": model, "comparison": comparison, "label": label, "entry": entry,
                              "host": socket.gethostname(), "losses": losses, "base": run.stop.base, "stream": run.stream,
                              "S": s, "seconds_per_update": sec, "validation_seconds": val,
                              "hours": {str(k): hours(k) for k in (14, 150, 300)}, "peak_gib": P.peak_gib(),
                              "parameters": M.parameter_counts(run.nets[0])})
    return 0


def number(x, positive=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or (positive and x <= 0):
        raise ValueError("A preflight record holds an invalid number")
    return float(x)


def tpg_cost(root, wide):
    """Largest measured cost over all HMP2 TPG tasks and nodes of one width."""
    worst = {"hours_300S": 0.0, "hours_segment": 0.0, "peak_gib": 0.0}
    for c in K.COMPARISONS:
        for label in ("a", "b"):
            r = read(preflight_path(root, "HMP2", "TPG", c, label, wide))
            if r["entry"]["wide"] is not wide or r["entry"]["manifest"] != P.sha(root / "manifest_HMP2.json"):
                raise ValueError("A TPG cost record belongs to other inputs or another width")
            half, whole = number(r["hours"]["150"], True), number(r["hours"]["300"], True)
            worst["hours_300S"] = max(worst["hours_300S"], whole)
            worst["hours_segment"] = max(worst["hours_segment"], half, whole - half)
            worst["peak_gib"] = max(worst["peak_gib"], number(r["peak_gib"], True))
    return worst


def exceeds(cost):
    return cost["hours_300S"] > HOURS or cost["hours_segment"] > SEGMENT or cost["peak_gib"] > GIB


def check_width(root):
    """The registered width must follow from the measurements, and the configuration in use must fit the limits."""
    rec = width_record(root)
    if rec is None:
        raise ValueError("The TPG width has not been decided")
    narrow = tpg_cost(root, False)
    if rec != {"wide": exceeds(narrow), "narrow": narrow}:
        raise ValueError("The TPG width record does not follow from the measurements")
    used = tpg_cost(root, True) if rec["wide"] else narrow
    if exceeds(used):
        raise ValueError("The configuration in use exceeds the resource limits: stop and report")
    return rec, used


def decide_width(root):
    """4-week exception of HMP2 TPG, from the most expensive TPG task. Registered once."""
    narrow = tpg_cost(root, False)
    P.write_json_atomic(root / "width.json", {"wide": exceeds(narrow), "narrow": narrow})
    return exceeds(narrow)


def release(root):
    """All gates on one sheet. Refuses unless every piece of evidence exists, is consistent and fits the limits."""
    _, used = check_width(root)
    rows = []
    for name in ("HMP2", "MSK"):
        manifest = P.sha(root / f"manifest_{name}.json")
        if read(root / f"manifest_{name}.json")["passes"] != 300:
            raise ValueError("The acceptance did not cover the full budget")
        for model in M.MODELS:
            want = {"manifest": manifest, "wide": is_wide(root, name, model), "release": None}
            for c in K.COMPARISONS:
                rec = {x: read(preflight_path(root, name, model, c, x)) for x in LABELS}
                for x, r in rec.items():
                    if (r["cohort"], r["model"], r["comparison"], r["label"], r["entry"]) != (name, model, c, x, want):
                        raise ValueError("A preflight record belongs to another task or other inputs")
                a, b, w, s = (rec[x] for x in LABELS)
                if a["host"] == b["host"]:
                    raise ValueError("The two-node check ran on one node")
                if a["stream"] != b["stream"] or len({len(v) for r in (a, b) for v in (r["losses"], r["base"])} | {2}) != 1:
                    raise ValueError("The nodes saw different batches or reported other arms")
                worst = max(abs(number(x) - number(y)) / number(y, True) for k in ("losses", "base") for x, y in zip(a[k], b[k]))
                if worst > P.TOLERANCE:
                    raise ValueError(f"Nodes differ by {worst:.2e} for {name} {model} {c}")
                for k in SAME:
                    if w[k] != s[k]:
                        raise ValueError(f"Resuming from disk does not reproduce the continuous run ({k})")
                edge = stopping.FIRST * a["S"]
                if {a["S"], b["S"]} != {w["S"]} or w["boundary"] != edge or w["trained"] != UPDATES or not w["extended"] or \
                        w["status"] != "running" or w["updates"] <= edge or [h[0] for h in w["history"]] != [edge, w["updates"]]:
                    raise ValueError("The resume check did not cross the 150 S boundary of this task")
                if [x[1] for x in s["slices"]] != [edge - UPDATES, edge] or {x[0] for x in s["slices"]} != {w["host"]} or \
                        len({x[2] for x in s["slices"]}) != 2:
                    raise ValueError("The resume check did not continue from disk in a new process on the same node")
                rows.append([name, model, c, worst, a["hours"], a["peak_gib"], a["host"], b["host"]])
    P.write_json_atomic(root / "release.json", {"manifests": {n: P.sha(root / f"manifest_{n}.json") for n in ("HMP2", "MSK")},
                                                "width": P.sha(root / "width.json"), "tpg_cost": used, "preflight": rows})
    return rows
