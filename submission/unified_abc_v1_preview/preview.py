"""Internal view of finished blocks of the downstream stage (design amendment 9). Never writes below the run folder.

  status   tasks with a written audit per block and whether viewing is open; reads no prediction file and no error
  view     verifies every finished task, computes every block whose tasks are all complete and prints those not
           released before (--all: every one). The deep checks of the frozen `load` run only when a block is complete;
           with none, nothing is computed and nothing is released

A block is (kind, cohort, model, comparison). It is shown only if all of its tasks are complete and valid, and no block is shown
before every formal unit was submitted. There is no choice of blocks, and nothing is shown if any check of any finished task
fails, whatever block it belongs to. Every row comes from the frozen `stats.row` with its own row number and is therefore the
row of the final report. No q values: the adjustment needs the complete family.

A view is released in one step: one line of `released.jsonl` names every new block with the digest of its content, and is
written before any block file exists or anything is printed. Block files are derived from it and are restored if missing.
"""
import argparse
from collections import Counter, namedtuple
import hashlib
import json
import os
from pathlib import Path
import sys
import time

from submission.unified_abc_v1 import common as C
from submission.unified_abc_v1_down import engine, submit as S, units as U

OUT = Path("benchmarks/unified_abc_v1_preview")
NOTE = "PARTIAL RESULT, INTERNAL VIEW. Not for release. The multiplicity adjustment needs all rows and is not available here."
SIGN = ("Negative: the first arm has the lower patient-macro CLR MSE. Exploratory; patient-level inference conditional on the trained "
        "models. p is unadjusted.")
LIMIT = ("Selected fits at the update limit, of 45 (3 repetitions x 5 folds x 3 training seeds; for training seed 0 only the fit "
         "with the chosen encoder learning rate is counted)")
DID = "M2 − TPG"
SUFFIX = {"main": "", "did": "", "newborn": ".nonewborn", "own": ".own"}
ROWS = {"main": 15, "did": 5, "newborn": 6, "own": 6}
Block = namedtuple("Block", "kind cohort model comparison")


# ---- what a block is
def name(block):
    return "_".join("M2-TPG" if x == DID else x for x in block)


def blocks():
    """Every block in the fixed order of display; a sensitivity block follows the main block it belongs to."""
    out = []
    for cohort in C.module("stats").COHORTS:
        for c in C.module("core").COMPARISONS:
            for model in C.module("models").MODELS:
                out.append(Block("main", cohort, model, c))
                if cohort == "HMP2" and c in "AB":
                    out.append(Block("newborn", cohort, model, c))
                out.append(Block("own", cohort, model, c))
            out.append(Block("did", cohort, DID, c))
    return out


def needs(block):
    """Indices of the tasks of a block: 45 per model and source, Scratch included."""
    models = C.module("models").MODELS if block.kind == "did" else (block.model,)
    sources = [None, ("main", block.comparison)] + ([("nonewborn", block.comparison)] if block.kind == "newborn" else [])
    position = {j: i for i, j in enumerate(U.jobs())}
    return [position[block.cohort, m, r, f, s, x] for m in models for x in sources for s in range(U.REPEATS) for r in range(3) for f in range(5)]


def contrasts(block):
    """[(row number, key)] with the row numbers of the frozen analysis: 210 primary rows, newborn from 1000, own step from 2000."""
    stats, K, M, DS = (C.module(x) for x in ("stats", "core", "models", "downstream"))
    if block.kind in ("main", "did"):
        rows = list(enumerate(stats.primary_list()))
    else:
        cohorts, comparisons, first = (("HMP2",), "AB", 1000) if block.kind == "newborn" else (stats.COHORTS, tuple(K.COMPARISONS), 2000)
        order = [(c, m, x, level) for c in cohorts for x in comparisons for level in DS.SENSITIVITY_LEVELS for m in M.MODELS]
        keys = [(*k, a, b) for k in order for one, two in [K.COMPARISONS[k[2]]] for a, b in ((one, "Scratch"), (two, "Scratch"), (one, two))]
        rows = [(first + n, k) for n, k in enumerate(keys)]
    return [(n, k) for n, k in rows if k[:3] == block[1:]]


# ---- when viewing is open (nothing here opens a prediction file)
def audited(root, task):
    return (U.folder(root, task, False) / "audit.json").exists()


def outstanding(root):
    """[(unit, part, held)] of parts of formal units without a confirmed job, out of the plan of all 900 units (`S.plan`), never
    out of what the submission would send now: the units of repeats 1 and 2 are sent only after their repeat 0 is complete,
    and until then they are outstanding here. The first job of a unit is always required; a later part may be missing only
    after a stop marker or a persistent nonfinite value. The submission also skips a later part when the task of the unit is
    complete, but it checks that on the prediction archive, which is not read before viewing is open: such a part keeps
    viewing closed (`held`: the task of its unit has an audit and waits for a check by the researcher). Only metadata are read."""
    book = engine.ledger(root, "formal")
    jobs = [r["job"] for r in book.values() if r["job"] is not None]
    if len(jobs) != len(set(jobs)):
        raise ValueError("One job id answers several submissions in the ledger")

    def skip(u):
        return U.marker(root, "formal", "stop", u).exists() or any(U.persistent(root, "formal", t) for t in U.units("formal")[u])
    out = {(u, part, False) for (u, part), r in book.items() if r["job"] is None}
    for u, part, _ in S.plan(root, "formal"):
        if (u, part) not in book and (part == 1 or not skip(u)):
            out.add((u, part, part > 1 and all(audited(root, t) for t in U.units("formal")[u])))
    return sorted(out)


def check_open(root):
    """Inputs, code, 48 pretraining tasks, 20 trial tasks, permission of the stage, and the submission of all 900 tasks."""
    S.check_gates(root, "formal")
    path = U.base(root, "formal") / "credential.json"
    if not path.exists() or C.read(path) != U.credential(root, "formal"):
        raise ValueError("The formal stage was not opened, or the release, the code or an audit changed since")
    missing = outstanding(root)
    if missing:
        held = [f"{u}/{part}" for u, part, h in missing if h]
        raise ValueError(f"Not every formal unit was submitted: {len(missing)} parts are outstanding" + (
            f"; {len(held)} of them wait for a check (unit/part {', '.join(held)}): every task of the unit has an audit, but "
            "whether they are complete rests on the prediction archives, which are not read before viewing is open" if held else ""))


def snapshot(root):
    """Everything the permission rests on; compared again before anything is released."""
    return {**state(root), "stage": U.credential(root, "formal")}


def completed(root):
    """Indices of complete tasks (audit, fits and prediction digest). Only after `check_open`. Raises on any invalid task."""
    checker = U.Checker(root)
    return {i for i in range(len(U.jobs())) if checker.complete(i, False)}


def ready(done):
    return [b for b in blocks() if done.issuperset(needs(b))]


# ---- the numbers
def load(root, done, chosen):
    """Every complete task passes the frozen `load` and the cross-task checks of `Results.add`; the results of exactly the
    tasks of the chosen blocks are then assembled in the order of the frozen `load_all` and checked for completeness."""
    stats, jobs = C.module("stats"), U.jobs()
    context = stats.Context(root)
    pre, down = context.names()
    if {p.name for p in (Path(root) / "pretrain").iterdir()} != pre:
        raise ValueError("Pretraining folders are missing or not part of this run")
    have = {p.name for p in (Path(root) / "downstream").iterdir() if not p.name.split("_", 4)[-1].startswith("dry_")}
    if not have <= down:
        raise ValueError("A downstream folder is not part of this run")
    cohorts, models = list(stats.COHORTS), list(C.module("models").MODELS)
    sources = [None, *(("main", c) for c in C.module("core").COMPARISONS), *(("nonewborn", c) for c in "AB")]

    def order(i):
        c, m, r, f, s, source = jobs[i]
        return cohorts.index(c), models.index(m), r, f, s, sources.index(source)

    loaded, every = {}, stats.Results()
    for i in sorted(done, key=order):
        c, m, r, f, s, source = jobs[i]
        loaded[i] = stats.load(context, c, m, r, f, U.kind_of(source, s, False))
        every.add(*loaded[i], s)
    out = stats.Results()
    for i in sorted({i for b in chosen for i in needs(b)}, key=order):
        out.add(*loaded[i], jobs[i][4])
    out.check()
    return out


def at_limit(res, block):
    """[[fit, how many of its 45 selected fits ended at the update limit]] of Scratch and of the arms of the block."""
    if block.kind == "did":
        return []
    stats, K, DS = (C.module(x) for x in ("stats", "core", "downstream"))
    levels = stats.LEVELS[block.cohort] if block.kind == "main" else DS.SENSITIVITY_LEVELS
    tags = ["Scratch"] + [f"{block.comparison}.{a}{SUFFIX[block.kind]}" for a in K.COMPARISONS[block.comparison]]
    total, hits = Counter(), Counter()
    for r in res.fits:
        if (r["cohort"], r["model"]) == (block.cohort, block.model):
            total[r["fit"]] += 1
            hits[r["fit"]] += bool(r["at_limit"])
    fits = [f"{t}|{level}" for t in tags for level in levels]
    if any(total[x] != 45 for x in fits):
        raise ValueError("The fits of a block are incomplete")
    return [[x, hits[x]] for x in fits]


def compute(res, block):
    stats, rows = C.module("stats"), []
    for number, key in contrasts(block):
        r = stats.row(res, *key, number, SUFFIX[block.kind])
        rows.append({"row": number, **{k: v for k, v in r.items() if k != "nb"}})
    if len(rows) != ROWS[block.kind]:
        raise ValueError("Unexpected number of rows")
    return {"note": NOTE, "block": list(block), "rows": rows, "selected_fits_at_limit_of_45": at_limit(res, block)}


def table(value):
    kind, cohort, model, comparison = value["block"]
    title = {"main": "primary contrasts", "did": "difference in differences", "newborn": "pretraining without newborns",
             "own": "each arm at its own best step"}[kind]
    lines = [f"## {cohort}, {model}, {comparison}: {title}", "", NOTE, "", SIGN, "",
             "| Level | Contrast | n | Difference (95% CI) | Relative (95% CI) | First arm better | p |", "|---:|---|---:|---|---|---:|---:|"]
    for r in value["rows"]:
        if "relative" in r:
            rel = f"{r['relative']:+.2%} [{r['relative_ci95'][0]:+.2%}, {r['relative_ci95'][1]:+.2%}]"
        else:
            m, d = r["relative_by_model"], r["relative_difference_ci95"]
            rel = f"M2 {m['M2']:+.2%}, TPG {m['TPG']:+.2%}; difference [{d[0]:+.2%}, {d[1]:+.2%}]"
        lines.append(f"| {r['level']} | {r['first']} − {r['second']} | {r['n_patients']} | {r['mean_difference']:+.4f} "
                     f"[{r['ci95'][0]:+.4f}, {r['ci95'][1]:+.4f}] | {rel} | {r['share_first_better']:.0%} | {r['p']:.4g} |")
    if value["selected_fits_at_limit_of_45"]:
        lines += ["", f"{LIMIT}: " + ", ".join(f"{k.replace('|', ' at ')}: {v}" for k, v in value["selected_fits_at_limit_of_45"]) + "."]
    return "\n".join(lines) + "\n"


# ---- what was released, and when
def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def state(root):
    sha = C.module("provenance").sha
    return {"release": sha(Path(root) / "release.json"), "code": sha(Path(root) / "logs" / "code.sha256"),
            "credential": sha(U.base(root, "formal") / "credential.json")}


def history(out):
    """{block name: (digest, record of its release)}. A block released twice is an error."""
    path, seen = Path(out) / "released.jsonl", {}
    for line in path.read_text(encoding="utf-8").splitlines() if path.exists() else []:
        r = json.loads(line)
        for n, sha in r["blocks"].items():
            if n in seen:
                raise ValueError("The record of released blocks is inconsistent")
            seen[n] = sha, r
    return seen


def check_gone(seen, names):
    gone = sorted(set(seen) - set(names))
    if gone:
        raise ValueError(f"Blocks that were released before are not complete any more: {gone}")


def replace(path, data):
    tmp = Path(f"{path}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def publish(out, results, entry):
    """Names of the blocks released now. Everything is compared before anything is written: a released block must still give
    the same numbers under the same state. The one record of this release replaces the log atomically; block files follow."""
    out, seen = Path(out), history(out)
    texts = {name(b): json.dumps(v, indent=1, allow_nan=False, ensure_ascii=False) for b, v in results}
    check_gone(seen, texts)
    stray = sorted({p.stem for p in out.glob("*.json")} - set(seen) - set(texts))
    if stray:
        raise ValueError(f"Stored blocks that were never released: {stray}")
    now = {k: entry[k] for k in ("release", "code", "credential")}
    for n, text in texts.items():
        path = out / f"{n}.json"
        if n in seen and (digest(text) != seen[n][0] or any(seen[n][1][k] != v for k, v in now.items())):
            raise ValueError(f"The block {n} differs from its release")
        if n not in seen and path.exists():
            raise ValueError(f"The stored block {n} was never released")
        if path.exists() and path.read_bytes() != text.encode("utf-8"):
            raise ValueError(f"The stored block {n} changed")
    new = [n for n in texts if n not in seen]
    if new:
        log = out / "released.jsonl"
        old = log.read_bytes() if log.exists() else b""
        line = json.dumps({"released": time.strftime("%Y-%m-%d %H:%M:%S"), "blocks": {n: digest(texts[n]) for n in new}, **now})
        replace(log, old + (line + "\n").encode("utf-8"))
    for n, text in texts.items():
        if not (out / f"{n}.json").exists():
            replace(out / f"{n}.json", text.encode("utf-8"))
    return new


def view(root, out, everything=False):
    root, out = Path(root), Path(out)
    if root.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("The output must not lie in the run folder")
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with C.module("provenance").exclusive(out):
        check_open(root)
        entry = snapshot(root)
        if entry["stage"] != C.read(U.base(root, "formal") / "credential.json"):
            raise ValueError("The release, the code, the permission or an audit changed during this view")
        done = completed(root)
        chosen = ready(done)
        check_gone(history(out), [name(b) for b in chosen])
        if not chosen:
            print("No block is complete.")
            return
        res = load(root, done, chosen)
        results = [(b, compute(res, b)) for b in chosen]
        if snapshot(root) != entry:
            raise ValueError("The release, the code, the permission or an audit changed during this view")
        new = publish(out, results, entry)
    for b, value in results:
        if everything or name(b) in new:
            print(table(value))
    print(f"{len(chosen)} of {len(blocks())} blocks complete, {len(new)} released now.")


def status(root):
    """Counts written audits only; whether they are valid is checked by `view` once viewing is open."""
    written = {i for i in range(len(U.jobs())) if audited(root, i)}
    for b in blocks():
        need = needs(b)
        print(*b, "|", len(written.intersection(need)), "of", len(need), "audits written, not verified")
    try:
        check_open(root)
        print("Viewing is open")
    except (ValueError, OSError) as e:
        print("Viewing is closed:", e)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("status", "view"))
    ap.add_argument("--all", action="store_true", help="with view: print blocks that were released before as well")
    a = ap.parse_args(argv)
    if a.all and a.action != "view":
        ap.error("--all belongs to view")
    if a.action == "status":
        status(C.ROOT)
    else:
        view(C.ROOT, OUT, a.all)
    return 0


if __name__ == "__main__":
    sys.exit(main())
