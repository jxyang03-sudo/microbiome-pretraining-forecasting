"""State of all 48 pretraining tasks. Exit code 0 only if every task has a complete valid audit; downstream work requires that."""
import sys

from . import common as C, slurm

EXPECTED = 48


def state(root, index, live=()):
    """(label, detail) of one task. `live` holds the indices that have a job in the queue."""
    try:
        if C.finished(root, index):
            return "finished", C.read(C.folder(root, index) / "audit.json")["status"]
    except Exception as e:
        return "INVALID", repr(e)
    if C.marker(root, "stop", index).exists():
        return "STOPPED", C.read(C.marker(root, "stop", index))["reason"]
    dest = C.folder(root, index)
    fails = len(list(dest.glob("failure_*.json")))
    rows = C.slices(dest)
    detail = f"{len({j for _, j, _ in rows})} jobs, {len(rows)} processes, last start at step {rows[-1][2] if rows else '-'}, {fails} failures"
    if index in live:
        return "active" if rows else "queued", detail
    if C.marker(root, "unfinished", index).exists():
        return "UNFINISHED", detail
    return "NO JOB" if rows else "not started", detail


def gate(root, live=()):
    rows = [(i, t, *state(root, i, live)) for i, t in enumerate(C.tasks())]
    want = {C.folder(root, i).name for i, *_ in rows}
    extra = {p.name for p in (root / "pretrain").iterdir()} - want if (root / "pretrain").exists() else set()
    done = sum(r[2] == "finished" for r in rows)
    return rows, extra, done == len(rows) == EXPECTED and not extra


def main():
    rows, extra, ok = gate(C.ROOT, {i for i, _, _ in slurm.live().values()})
    for i, t, label, detail in rows:
        print(f"{i:02d}", *t, "|", label, "|", detail)
    for x in sorted(extra):
        print("unexpected folder", x)
    print("COMPLETE" if ok else "NOT COMPLETE", sum(r[2] == "finished" for r in rows), "of", len(rows))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
