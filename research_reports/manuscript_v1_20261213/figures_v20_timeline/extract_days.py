"""Step 1 of the sampling-timeline figure (runs on the cluster only; its output stays on the cluster).

Reads both cohorts with the frozen loaders (benchmarks/unified_abc_v1_frozen), checks that the cohort content digest
equals the accepted formal manifest, and writes, for every eligible forecasting patient, the history and target
sampling days used by the downstream models. No patient identifiers, compositions or model outputs are written;
patients are listed in the loader's sorted order. The file is patient-level and is never copied off the cluster.

Run from the project root with the validated environment:
    .venvs/b-global-v1/bin/python -B <this file> <output folder>
"""
import json
from pathlib import Path
import sys

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from benchmarks.unified_abc_v1_frozen import cohorts as C  # noqa: E402

FORMAL = ROOT / "benchmarks" / "unified_abc_v1_frozen" / "runs" / "formal"
EXPECT = {"HMP2": 107, "MSK": 210}


def main():
    out = Path(sys.argv[1]) / "timeline_days.json"
    if out.exists():
        sys.exit(f"{out} exists")
    result = {}
    for name in ("HMP2", "MSK"):
        cohort = C.load(name)
        manifest = json.loads((FORMAL / f"manifest_{name}.json").read_text(encoding="utf-8"))
        if manifest["content"] != cohort.content_digest():
            sys.exit(f"{name}: cohort content differs from the formal manifest")
        elig = cohort.eligible()
        if len(elig) != EXPECT[name]:
            sys.exit(f"{name}: {len(elig)} eligible patients")
        rows, unused = [], 0
        for k in elig:
            days = next(iter(cohort.down[k].segments.values()))[0]
            h = days[cohort.history_index(days)]
            t = days[cohort.target_index(days)]
            unused += len(days) - len(h) - len(t)
            rows.append({"history": [int(x) for x in h], "target": [int(x) for x in t]})
        result[name] = {"history_window": list(cohort.params.history), "target_window": list(cohort.params.target),
                        "content_digest": manifest["content"], "unused_visits": unused, "rows": rows}
        print(name, len(rows), "patients; visits outside both windows:", unused)
    with open(out, "x", encoding="utf-8") as f:
        json.dump(result, f)


if __name__ == "__main__":
    main()
