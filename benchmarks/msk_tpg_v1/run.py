"""MSK mechanism study (six arms, sizes 20/50/100/200) for the t-PatchGNN adapter.

Reuses benchmarks.msk_m7f_followup_20261126.run unchanged: the verified copy of the MSK mechanism code that ran
the M7F follow-up against the frozen M2 sampling reference. Only the model registry gains "TPG" (NetTPG from
benchmarks.tpatchgnn_pilot_v1.models, micro-batch 2, M2 seed formula as for every model in this study).

Additionally, each evaluated downstream job keeps its per-visit test forecasts (CLR, all query days and genera,
Scratch and the six arms) in downstream/forecast_predictions.json.gz. Every per-patient MSE recomputed from the
saved forecasts must equal the evaluator's value, otherwise the job fails. These files are patient-level and
stay on the cluster.
"""
import gzip
import json
from pathlib import Path

import numpy as np

from benchmarks.msk_m7f_followup_20261126 import run as M
from benchmarks.tpatchgnn_pilot_v1.models import NetTPG

MODEL = "TPG"
MICRO = 2
PREDICTIONS = "forecast_predictions.json.gz"
R = M.R


def net(kind, n_features, seeds):
    if kind != MODEL:
        raise ValueError(kind)
    return NetTPG(n_features, seeds)


def capturing_score(score, store):
    """Wrap R.score: return its result unchanged and append the CLR forecasts it scored."""
    def wrapped(predictions, examples, enc, pre):
        result = score(predictions, examples, enc, pre)
        rows = {}
        for predicted, example in zip(predictions, examples, strict=True):
            pid, query = example["pid"], example["query"]
            clr, truth = pre.to_clr(predicted), pre.to_clr(enc[pid].Z[query])
            if not np.isclose(float(((truth - clr) ** 2).mean()), result[pid]["mse"], rtol=0, atol=1e-9):
                raise ValueError("Recomputed MSE differs for a test participant")
            rows[pid] = {"days": np.rint(enc[pid].weeks[query] * 7).astype(int).tolist(),
                         "clr": np.asarray(clr).tolist()}
        store.append({"features": list(pre.names), "rows": rows,
                      "mse": {pid: float(result[pid]["mse"]) for pid in rows}})
        return result
    return wrapped


def check_group_names(store, groups, private):
    """Prove the order-based group names: each captured group must reproduce the archived scores of that name."""
    if len(store) != len(groups) or set(private) != set(groups):
        raise ValueError("Scored groups differ from the archived downstream scores")
    for group, captured in zip(groups, store, strict=True):
        archived = private[group]
        if set(archived) != set(captured["mse"]) or any(
                not np.isclose(captured["mse"][pid], float(archived[pid]["mse"]), rtol=0, atol=1e-12)
                for pid in archived):
            raise ValueError(f"Captured forecasts do not match the archived scores of {group}")


def with_predictions(downstream):
    def wrapped(dev, aux, job, model, root, epochs, evaluate, plan_record):
        store, original = [], R.score
        R.score = capturing_score(original, store)
        try:
            downstream(dev, aux, job, model, root, epochs, evaluate, plan_record)
        finally:
            R.score = original
        if not evaluate:
            return
        groups = ("Scratch", *M.ARMS)
        if len({json.dumps(s["features"]) for s in store}) != 1:
            raise ValueError("Scored groups use different feature spaces")
        folder = Path(root) / "downstream"
        check_group_names(store, groups, json.loads((folder / "private.json").read_text(encoding="utf-8")))
        payload = {"scale": "clr", "features": store[0]["features"], "groups": list(groups),
                   "forecast": {g: s["rows"] for g, s in zip(groups, store, strict=True)}}
        path = folder / PREDICTIONS
        with gzip.open(path, "xt", encoding="utf-8") as handle:   # exclusive creation
            json.dump(payload, handle)
        path.chmod(0o600)
    wrapped.keeps_predictions = True
    return wrapped


def install():
    M.MODELS[MODEL] = net
    M.MICRO[MODEL] = MICRO
    if not getattr(M.downstream, "keeps_predictions", False):
        M.downstream = with_predictions(M.downstream)
    return M


if __name__ == "__main__":
    install().main()
