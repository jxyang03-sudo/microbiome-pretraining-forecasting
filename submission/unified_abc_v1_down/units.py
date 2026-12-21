"""Downstream tasks, their grouping into jobs, completion checks and resources. Never reads or prints an error or a loss.

A formal unit is one task, and its number is the number of the task. Repeats 1 and 2 of a (cohort, model, outer fold, source)
reuse the learning rate chosen in repeat 0, so their units are released only once repeat 0 is complete; then both run at the same
time. A dry unit is one task of the first fold, validation patients only.
"""
import json
import math
from pathlib import Path

from submission.unified_abc_v1 import common as C

MODES = ("dry", "formal")
REPEATS, PER_REPEAT = 3, 300
MARGIN, MINIMUM = 0.25, 0.25                    # hours kept free at the end of a job; smallest budget worth a process
DRY_WALL, SHORT, LONGEST, LONG, OVERHEAD, SAFETY = 12, 11, 48, 150, 0.5, 1.2      # hours, except SAFETY
NUMERIC, ELSEWHERE, REFUSED = 76, 5, 4          # exit codes: nonfinite value; retry needs another node; not entitled
NUMERIC_RETRIES = 1                             # one unchanged repetition of a fit that ended with a nonfinite value


def jobs():
    every = C.module("run").downstream_jobs()
    if len(every) != REPEATS * PER_REPEAT:
        raise ValueError("Unexpected number of downstream tasks")
    for i, (c, m, r, f, s, source) in enumerate(every[:PER_REPEAT]):
        if s != 0 or any(every[i + k * PER_REPEAT] != (c, m, r, f, k, source) for k in range(REPEATS)):
            raise ValueError("Unexpected order of the downstream tasks")
    return every


def units(mode):
    """[task indices] per unit."""
    if mode == "formal":
        return [[i] for i in range(len(jobs()))]
    return [[i] for i, (c, m, r, f, s, source) in enumerate(jobs()) if (r, f, s) == (0, 0, 0)]


def first(unit):
    """Formal: the unit of repeat 0 whose learning rate this unit reuses; the unit itself for repeat 0. `jobs` guarantees that
    task i + k * PER_REPEAT is repeat k of task i."""
    if not 0 <= unit < REPEATS * PER_REPEAT:
        raise ValueError(f"No formal unit {unit}")
    return unit % PER_REPEAT


def label(index):
    c, m, r, f, s, source = jobs()[index]
    return [c, m, f"r{r}", f"f{f}", "scratch" if source is None else "_".join(source), f"s{s}"]


def kind_of(source, repeat, dry):
    return ("dry_" if dry else "") + (f"scratch_{repeat}" if source is None else f"{source[0]}_{source[1]}_{repeat}")


def folder(root, index, dry):
    c, m, r, f, s, source = jobs()[index]
    return C.module("downstream").folder_for(Path(root), c, m, r, f, kind_of(source, s, dry))


class Checker:
    """Completion of one task: identity, release, inputs, exact set of fits, stored files, archive digest."""

    def __init__(self, root):
        self.root, self.known = Path(root), {}

    def frozen(self, cohort, model):
        if (cohort, model) not in self.known:
            report = C.read(self.root / f"manifest_{cohort}.json")["report"]
            entry = json.loads(json.dumps(C.module("freeze").formal_entry(self.root, cohort, model)))
            self.known[cohort, model] = entry, report
        return self.known[cohort, model]

    def complete(self, index, dry):
        """True with a complete valid audit, False without an audit. Raises on an invalid one."""
        c, m, r, f, s, source = jobs()[index]
        ds, dest = C.module("downstream"), folder(self.root, index, dry)
        if not (dest / "audit.json").exists():
            return False
        entry, report = self.frozen(c, m)
        a = C.read(dest / "audit.json")
        want = {"cohort": c, "model": m, "r": r, "f": f, "repeat": s, "kind": kind_of(source, s, dry), "evaluated": not dry, "entry": entry,
                "transform": report["transform"], "fingerprint": report["rosters"]["fingerprint"][f"{r}{f}"]}
        bad = [k for k, v in want.items() if a.get(k) != v]
        if bad:
            raise ValueError(f"The audit of {dest.name} is foreign: {bad}")
        levels = ds.SENSITIVITY_LEVELS if dry else C.module("stats").LEVELS[c]
        need = ds.expected_fits(*(source or (None, None)), levels)
        if set(a["fits"]) != need:
            raise ValueError(f"The fits of {dest.name} are not exactly the expected ones")
        names = {k.replace("|", "_") for k in need}
        if {p.name for p in dest.glob("fit_*.json")} != {f"fit_{n}.json" for n in names} or \
                {p.name for p in dest.glob("weights_*.pt")} != {f"weights_{n}.pt" for n in names}:
            raise ValueError(f"The stored fits of {dest.name} are not exactly the expected ones")
        if any(C.read(dest / f"fit_{k.replace('|', '_')}.json") != v for k, v in a["fits"].items()):
            raise ValueError(f"The stored fits of {dest.name} differ from its audit")
        rosters = report["rosters"]["fits"][f"{r}{f}"]
        if any((v["roster_sha256"], v["validation_sha256"]) != (rosters[k.split("|")[1]], rosters["validation"]) for k, v in a["fits"].items()):
            raise ValueError(f"A fit of {dest.name} did not use the frozen rosters")
        archive = dest / "predictions.npz"
        if dry:
            if archive.exists() or "archive_sha256" in a:
                raise ValueError(f"The trial run {dest.name} holds test predictions")
        elif not archive.exists() or C.module("provenance").sha(archive) != a["archive_sha256"]:
            raise ValueError(f"The prediction archive of {dest.name} is missing or changed")
        return True


def cost(audit):
    """Cost figures of one finished task. `tried` holds both learning rates of repeat 0."""
    rows = []
    for key, v in audit["fits"].items():
        tried = [[t[3], t[4], t[5]] for t in v["tried"]] if "tried" in v else [[v["updates"], v["at_limit"], v["seconds"]]]
        rows.append((int(key.split("|")[1]), tried))
    trainings = [t for _, x in rows for t in x]
    fit_seconds = sum(t[2] for t in trainings)
    return {"seconds": fit_seconds, "overhead": max(0.0, audit["seconds"] - fit_seconds), "trainings": len(trainings),
            "at_limit": sum(t[1] for t in trainings), "rate": max(t[2] / t[0] for t in trainings)}


def budget(root, index):
    """(hours of one formal task, hours of its longest indivisible piece), extrapolated from its trial task: the slowest
    measured update times the update limits. Repeat 0 fits both learning rates, and a fit is stored only after both; repeats 1
    and 2 fit the chosen one."""
    c, m, _, _, s, source = jobs()[index]
    dry = next(i for (i,) in units("dry") if jobs()[i][:2] == (c, m) and jobs()[i][5] == source)
    x = cost(C.read(folder(root, dry, True) / "audit.json"))
    ds, batch = C.module("downstream"), C.module("downstream").T.BATCH
    levels = [int(k.split("|")[1]) for k in ds.expected_fits(*(source or (None, None)), C.module("stats").LEVELS[c])]
    epochs, updates = ds.LIMIT
    steps = [max(epochs * -(-n // batch), updates) for n in levels]
    trainings = len(ds.ENCODER_LR) if s == 0 else 1
    hours = lambda n: (n * x["rate"] + x["overhead"]) / 3600 * SAFETY + OVERHEAD  # noqa: E731
    return hours(sum(steps) * trainings), hours(max(steps) * trainings)


def resources(root, mode, unit, long=False):
    """(partition, wall hours, number of jobs) of one unit. A job must be able to hold the longest indivisible piece."""
    if long:
        return "long", LONG, 1
    if mode == "dry":
        return "medium", DRY_WALL, 1
    hours, piece = budget(root, units(mode)[unit][0])
    if piece > LONG - MARGIN - 1:
        raise ValueError(f"Unit {unit}: one fit does not fit into any allowed job ({piece:.0f} h); stop and report")
    hours += MARGIN
    if hours <= SHORT:
        return "short", max(1, math.ceil(hours)), 1
    if piece > LONGEST - MARGIN - 1:
        return "long", LONG, math.ceil(hours / (LONG - MARGIN - 1))
    if hours <= LONGEST - 1:
        return "medium", math.ceil(hours), 1
    # Every job may lose the unfinished part of one piece, therefore one more job than the hours alone would need.
    return "medium", LONGEST, math.ceil(hours / (LONGEST - MARGIN - 1)) + 1


# ---- files of the submission itself
def base(root, mode):
    return Path(root) / "submit_down" / mode


def marker(root, mode, kind, unit):
    return base(root, mode) / f"{kind}_{unit:03d}.json"


def numeric_path(root, mode, task):
    """Where the next nonfinite failure of a task is recorded."""
    return base(root, mode) / f"numeric_{task:03d}_{len(numeric(root, mode, task)) + 1}.json"


def numeric(root, mode, task):
    """Recorded nonfinite failures of a task, in order."""
    out = []
    while (path := base(root, mode) / f"numeric_{task:03d}_{len(out) + 1}.json").exists():
        out.append(C.read(path))
    return out


def persistent(root, mode, task):
    return len(numeric(root, mode, task)) > NUMERIC_RETRIES


# ---- permission of a stage
def credential(root, mode):
    """What the permission of a stage is bound to: release, frozen code and every audit the stage builds on."""
    root, sha = Path(root), C.module("provenance").sha
    out = {"mode": mode, "release": sha(root / "release.json"), "code": sha(root / "logs" / "code.sha256"),
           "pretraining": {C.folder(root, i).name: sha(C.folder(root, i) / "audit.json") for i in range(len(C.tasks()))}}
    if mode == "formal":
        out["trial"] = {folder(root, t, True).name: sha(folder(root, t, True) / "audit.json") for (t,) in units("dry")}
    return out


class NotYet(Exception):
    """The answer to a submission of this unit is still missing in the ledger; the job may be the one it belongs to."""


def entitled(root, mode, unit, job, book):
    """None if this job may work, else the reason why not. Unreadable files raise OSError: they prove nothing either way.

    Only a job id recorded for this unit counts. While a submission of the unit has no answer in the ledger, the caller waits."""
    path = base(root, mode) / "credential.json"
    if not path.exists():
        return "this stage was never opened by the submission"
    if C.read(path) != credential(root, mode):
        return "the release, the code or an audit changed since the stage was opened"
    rows = [r["job"] for (u, _), r in book.items() if u == unit]
    if job is not None and job in rows:
        return None
    if job is not None and None in rows:
        raise NotYet
    return "the job is not in the ledger of this unit"
