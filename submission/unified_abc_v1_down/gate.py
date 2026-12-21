"""State of the trial tasks or of all 900 downstream tasks. Exit code 0 only if every one is complete and valid.

Reports counts, run times, memory and the share of trainings that reached the update limit. No error, loss or prediction is
read for its value or printed. This is a check of completeness: before any result is released, the frozen report still has to
pass its own checks of weights, archives and targets.
"""
import argparse
from collections import Counter, defaultdict
import statistics
import sys

from submission.unified_abc_v1 import common as C
from . import engine, units as U

EXPECTED = {"dry": 20, "formal": 900}
SLOW = 3                # times the median of the same kind (design v1.5, section 12, item 9)
MEMORY = 16.0           # GiB requested per job
FAILED = ("INVALID", "PERSISTENT NONFINITE", "STOPPED")      # states of a task that need an operator


def scan(root, mode):
    """[(unit, task, state, detail, cost)]"""
    checker, rows, dry = U.Checker(root), [], mode == "dry"
    for u, tasks in enumerate(U.units(mode)):
        for t in tasks:
            try:
                done = checker.complete(t, dry)
            except Exception as e:
                rows.append((u, t, "INVALID", repr(e), None))
                continue
            past = U.numeric(root, mode, t)
            detail = "; ".join(f"{r['stage']} of {r.get('fit_name')} on {r['host']}" for r in past)
            if done:
                rows.append((u, t, "complete", detail, U.cost(C.read(U.folder(root, t, dry) / "audit.json"))))
            elif len(past) > U.NUMERIC_RETRIES:
                rows.append((u, t, "PERSISTENT NONFINITE", detail, None))
            elif U.marker(root, mode, "stop", u).exists():
                rows.append((u, t, "STOPPED", C.read(U.marker(root, mode, "stop", u))["reason"], None))
            elif past:
                rows.append((u, t, "NONFINITE, REPETITION OPEN", detail, None))
            else:
                rows.append((u, t, "open", "", None))
    return rows


def foreign(root, mode):
    """Folders under `downstream` that belong to no task of this stage (trial folders are not part of the formal stage)."""
    path = root / "downstream"
    want = {U.folder(root, t, mode == "dry").name for tasks in U.units(mode) for t in tasks}
    have = {p.name for p in path.iterdir()} if path.exists() else set()
    if mode == "formal":
        return {n for n in have if not n.split("_", 4)[-1].startswith("dry_")} - want
    return {n for n in have if n.split("_", 4)[-1].startswith("dry_")} - want


def outliers(groups):
    """[(key, ratio)] of values above SLOW times the median of their group."""
    out = []
    for g in groups.values():
        middle = statistics.median(v for _, v in g)
        out += [(k, v / middle) for k, v in g if middle > 0 and v > SLOW * middle]
    return sorted(out)


def slow_tasks(rows):
    """Fitting time of finished tasks within their kind (cohort, model, source, repeat)."""
    groups = defaultdict(list)
    for _, t, state, _, x in rows:
        if state == "complete":
            c, m, _, _, s, source = U.jobs()[t]
            groups[c, m, source, s].append((t, x["seconds"]))
    return outliers(groups)


def usage(queue, book):
    """({unit: elapsed seconds of all its jobs}, largest memory in GiB) from the accounting records."""
    owner = {r["job"]: u for (u, _), r in book.items() if r["job"]}
    elapsed, top = Counter(), 0.0
    ids = sorted(owner)
    for k in range(0, len(ids), 200):
        for row in queue.call(["sacct", "-n", "-P", "-j", ",".join(ids[k:k + 200]), "-o", "jobid,elapsedraw,maxrss"]).splitlines():
            job, seconds, rss = (x.strip() for x in row.split("|"))
            if job in owner:
                elapsed[owner[job]] += int(seconds or 0)
            elif job.split(".")[0] in owner and rss:
                top = max(top, float(rss[:-1]) * {"K": 1 / 2 ** 20, "M": 1 / 2 ** 10, "G": 1.0}[rss[-1]] if rss[-1] in "KMG" else float(rss) / 2 ** 30)
    return elapsed, top


def slow_units(mode, elapsed):
    """Wall time of all jobs of a unit within its kind (cohort, model, source)."""
    groups = defaultdict(list)
    for u, v in elapsed.items():
        c, m, _, _, _, source = U.jobs()[U.units(mode)[u][0]]
        groups[c, m, source].append((u, v))
    return outliers(groups)


def verdict(root, mode):
    rows, extra = scan(root, mode), foreign(root, mode)
    done = sum(r[2] == "complete" for r in rows)
    return rows, extra, done == len(rows) == EXPECTED[mode] and not extra


def main(argv=None, queue=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=U.MODES)
    mode = ap.parse_args(argv).mode
    rows, extra, ok = verdict(C.ROOT, mode)
    queue = queue or engine.Queue(mode)
    book = engine.ledger(C.ROOT, mode)
    live = {u for u, _, _ in queue.live().values()}
    print("states", dict(Counter(r[2] for r in rows)))
    for u, t, state, detail, _ in rows:
        if state not in ("complete", "open") or (state == "complete" and detail):
            print("task", t, *U.label(t), "|", state, "|", detail)
    state = {t: x for _, t, x, _, _ in rows}
    parent = {u: U.units(mode)[U.first(u)][0] for u, _, x, _, _ in rows if mode == "formal" and x == "open" and U.first(u) != u}
    parent = {u: t for u, t in parent.items() if state[t] != "complete"}
    blocked = sorted(u for u, t in parent.items() if state[t] in FAILED)
    waiting = sorted({u for u, _, x, _, _ in rows if x == "open" and u not in live} - set(parent))
    if waiting:
        print("units that are open without a job in the queue:", waiting)
    if len(parent) > len(blocked):
        print("units waiting for their repeat 0:", len(parent) - len(blocked))
    if blocked:
        print("units that cannot start because their repeat 0 failed:", blocked)
    if (U.base(C.ROOT, mode).parent / "submitting").exists():
        print("the submission lock is held: a submission is running, or one was killed (submit_down/submitting)")
    for u, part in sorted(k for k, r in book.items() if r["job"] is None):
        print("submission without an answer: unit", u, "part", part)
    for x in sorted(extra):
        print("unexpected folder", x)
    total = Counter()
    for r in rows:
        if r[4]:
            total.update({k: r[4][k] for k in ("seconds", "overhead", "trainings", "at_limit")})
    if total["trainings"]:
        print(f"fitting {total['seconds'] / 3600:.2f} h, trainings at the update limit {total['at_limit']} of {total['trainings']}")
        for t, ratio in slow_tasks(rows):
            print("slow task", t, *U.label(t), f"{ratio:.1f} times the median of its kind")
    elapsed, top = usage(queue, book)
    if elapsed:
        print(f"jobs {sum(elapsed.values()) / 3600:.2f} h, largest memory {top:.2f} of {MEMORY:.0f} GiB")
        for u, ratio in slow_units(mode, elapsed):
            print("slow unit", u, *U.label(U.units(mode)[u][0])[:6], f"{ratio:.1f} times the median of its kind")
    if mode == "dry" and ok:
        hours = [U.budget(C.ROOT, u[0]) for u in U.units("formal")]
        print(f"formal units, extrapolated from the trial: {max(h for h, _ in hours):.1f} h for the longest, "
              f"{sum(h for h, _ in hours):.0f} h together (2 CPUs each), longest single fit {max(p for _, p in hours):.1f} h")
    print("COMPLETE" if ok else "NOT COMPLETE", sum(r[2] == "complete" for r in rows), "of", EXPECTED[mode])
    if ok and mode == "formal":
        print("Completeness only. The frozen report must pass its own checks before any result is read.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
