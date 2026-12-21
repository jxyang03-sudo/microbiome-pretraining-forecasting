"""One authorized stage per process. Invoke by file path from the project root."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import sys
import traceback

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
if __name__ == "__main__":
    if __package__:
        raise SystemExit("Run by file path to keep the frozen module inventory unchanged")
    sys.path[:0] = [str(PROJECT), str(HERE.parent)]
PACKAGE = __package__ or "paper1_hall_test_v1"
p = import_module(".panel", PACKAGE)

ROOT = HERE / "runs" / "protocol_v2"
STAGES = ("dates", "identity", "preflight", "score")
# SHA-256 digests of the internal analysis plan and of its review, recorded in every stage receipt.
PROTOCOL = "bf6024f554117e92f6026547db70dfc46253a4a5032dd23339409061e2be8a41"
REVIEW = "7494e6cb8b640c9a0f8d5ccd3c39485dbc828ca40be352088ad7bbacedc897b7"
FILES = ("panel.py", "weights.py", "overlap.py", "references.py", "summary.py", "run.py")
DEPENDENCIES = ("unified_abc_v1/common.py", "unified_abc_v1_posthoc3/lme_paired.py",
                "unified_abc_v1_posthoc3/pairing.py", "unified_abc_v1_posthoc6/paired6.py",
                "unified_abc_v1_posthoc6/ridge.py")


def provenance():
    return dict(protocol=PROTOCOL, review=REVIEW, cache=p.CACHE_SHA, manifest=p.MANIFEST_SHA,
                package=p.frozen.PACKAGE, scripts={f: p.sha(HERE/f) for f in FILES},
                dependencies={f: p.sha(PROJECT/"submission"/f) for f in DEPENDENCIES})


def previous(root, stage, version):
    receipts = {}
    for prior in STAGES[:STAGES.index(stage)]:
        folder = root / prior
        done = p.read(folder/"done.json")
        p.require(done["stage"] == prior and done["version"] == version and done["previous"] == receipts
                  and not (folder/"failure.json").exists(), "Invalid prior stage or changed source")
        for name, digest in done["files"].items():
            p.checked(folder/name, digest)
        receipts[prior] = p.sha(folder/"done.json")
    if stage != "dates":
        p.require(p.read(root/"dates"/"flow.json")["eligible"] > 0, "No eligible participants. Report flow only")
    if stage in ("preflight", "score"):
        p.require(p.read(root/"identity"/"screen.json")["pass"] is True, "Identity screen blocked")
    return receipts


def perform(root, stage, dest, matrices):
    if stage == "dates":
        p.write(dest/"flow.json", p.dates())
        return ["flow.json"]
    import numpy as np
    import torch
    weights, overlap, summary = (import_module("."+name, PACKAGE) for name in ("weights","overlap","summary"))
    torch.set_num_threads(2)
    p.checked(p.BUILT, p.CACHE_SHA)
    if stage == "identity":
        cohort = weights.version("M2")[0]
        with np.load(p.BUILT, allow_pickle=False) as cache:
            report = overlap.screen(cohort, cache)
        p.write(dest/"screen.json", report)
        p.require(report["pass"], "Identity overlap requires review")
        return ["screen.json"]

    contexts = {m: weights.version(m) for m in p.MODELS}
    references = import_module(".references", PACKAGE)
    baseline = summary.internal()
    if stage == "preflight":
        index, scratch = weights.inventory(contexts)
        p.write(dest/"inventory.json", index)
        params = references.replay(*contexts["M2"][:2], scratch, dest/"parameters.npz", matrices)
        p.write(dest/"references.json", params)
        return ["inventory.json", "parameters.npz", "references.json"]

    p.require(stage == "score", "Unknown stage")
    pre = root/"preflight"
    index = p.read(pre/"inventory.json")
    info = p.read(pre/"references.json")
    p.require(set(info["methods"]) == set(references.METHODS) and len(index["hmp2_replays"]) == 10,
              "Missing replay checks")
    flow = p.read(root/"dates"/"flow.json")
    private = dest/"private"
    private.mkdir(mode=0o700)
    panel, scores = weights.evaluate(contexts, index["weights"], flow, private)
    refs = references.external(panel, contexts["M2"][1], pre/"parameters.npz", info["parameters_sha256"])
    out = summary.summarize(scores, refs, len(panel.people), baseline)
    out.update(flow=flow, identity=p.read(root/"identity"/"screen.json"), reference_verification=info["methods"],
               protocol_sha256=PROTOCOL, scope="External evaluation in HallAB_2017 using HMP2 models only")
    p.write(dest/"summary.json", out)
    return ["summary.json"]


def run(root, stage, matrices, action=perform):
    version = provenance()
    prior = previous(root, stage, version)
    dest = root/stage
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    meta = dict(stage=stage, version=version, previous=prior)
    p.write(dest/"start.json", meta)
    try:
        names = action(root, stage, dest, matrices)
        p.require(version == provenance() and prior == previous(root, stage, version), "Inputs changed during stage")
        files = {name: p.sha(dest/name) for name in ["start.json", *names]}
        p.write(dest/"done.json", dict(**meta, files=files))
    except BaseException as exc:
        # Local to the secure run only. No exception text or patient identifiers in aggregate output.
        frames = [[Path(v.filename).name, v.lineno, v.name] for v in traceback.extract_tb(exc.__traceback__)]
        p.write(dest/"failure.json", dict(stage=stage, error=type(exc).__name__, frames=frames))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=STAGES)
    ap.add_argument("--authorized-stage", required=True, choices=STAGES)
    ap.add_argument("--lme-archive")
    ap.add_argument("--ridge-archive")
    args = ap.parse_args()
    if args.stage != args.authorized_stage:
        ap.error("Authorization must match the one requested stage")
    matrices = {}
    for name, value in (("LME", args.lme_archive), ("pooled ridge", args.ridge_archive)):
        if args.stage == "preflight":
            if not value or (value != "absent" and not Path(value).is_dir()):
                ap.error("Preflight needs both archive directories or explicit 'absent' for verified absence")
            matrices[name] = None if value == "absent" else Path(value)
        elif value is not None:
            ap.error("Linear archives apply only to preflight")
    p.require(Path.cwd().resolve() == PROJECT == Path("/path/to/microbiome-pretraining-forecasting").resolve()
              and p.frozen.PACKAGE == "unified_abc_v1_frozen"
              and (PROJECT/"benchmarks"/p.frozen.PACKAGE/"core.py").is_file(),
              "Run only in the released project environment")
    os.umask(0o077)
    run(ROOT, args.stage, matrices)
    print(args.stage, "complete", p.sha(ROOT/args.stage/"done.json"))


if __name__ == "__main__":
    main()
