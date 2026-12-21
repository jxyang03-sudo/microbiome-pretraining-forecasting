"""Run one external pretraining task or one complete outer fold."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

from benchmarks.hmp2_extpretrain_v2 import run_v2 as V
from benchmarks.hmp2_pretrain_v1 import training as T
from benchmarks.hmp2_pretrain_v1.data import encode
from benchmarks.hmp2_pretrain_v1_batch2.run import bind
from benchmarks.prediction_backfill_v1.predictions import softmax

from .data import GenusSpace, msk_identifiers, read_external, read_msk, rows
from .inputs import FILES, write_json

MODELS = ("M2", "M1")
SIZES = (20, 50, 100, 200)
GROUPS = V.FORECAST_INITS
OUTER_SEED, SIZE_SEED = 2026120500, 2026120501
REFERENCES = ("HistoryMean", "LastObservation")
HORIZONS = ((29, 42), (43, 56), (57, 84))


def split(cohort, repeat, fold):
    if repeat not in range(3) or fold not in range(5):
        raise ValueError("Expected one of three repeats and five folds")
    ids = sorted(cohort)
    folds = np.array_split(np.random.default_rng([OUTER_SEED, repeat]).permutation(ids), 5)
    return sorted(set(ids) - set(folds[fold])), sorted(folds[fold])


def forecast_examples(enc, ids):
    for pid in ids:
        days = np.rint(enc[pid].weeks * 7).astype(int)
        history = np.flatnonzero((days >= -30) & (days <= 28))
        targets = np.flatnonzero((days >= 29) & (days <= 84))
        if len(history) >= 2 and len(targets):
            yield {"pid": pid, "inp": history, "query": targets}


def nested(cohort, train, repeat, fold, sizes=SIZES):
    if max(sizes) > len(train):
        raise ValueError("Insufficient outer training patients for preregistered cohort sizes")
    outer = sorted(train)
    last = set()
    manifest = {}
    for n in sorted(sizes):
        for attempt in range(2):
            rng = np.random.default_rng([SIZE_SEED + attempt, repeat, fold])
            order = list(rng.permutation(outer))
            selected = last | set([pid for pid in order if pid not in last][:n - len(last)])
            cohort_order = [pid for pid in order if pid in selected]
            cut = 4 * n // 5
            inner, validation = cohort_order[:cut], cohort_order[cut:]
            if next(forecast_examples(cohort, inner), None) and next(forecast_examples(cohort, validation), None):
                manifest[n] = (inner, validation)
                last = selected
                break
        else:
            manifest[n] = None
    return manifest


def build(msk_root, pool_cache, accession_table, external_only=False):
    if external_only:
        samples = list(rows(msk_root / FILES[33076496]))
        raw, taxonomy = {}, {}
    else:
        raw, samples, taxonomy = read_msk(msk_root)
    datasets, external_taxonomy, report = read_external(pool_cache, rows(accession_table, "\t"),
                                                        msk_identifiers(samples))
    pre = GenusSpace().fit_external(datasets)
    cohort, coverage = pre.msk(raw)
    pool, pool_ids = pre.external(datasets)
    encoded = encode(pool, sorted(pool), pre)
    fingerprint = hashlib.sha256(V.pre_fingerprint(pre).encode())
    memberships = [set(group) for group in (*pool_ids["all"], *pool_ids["adult"])]
    for name, item in sorted(encoded.items()):
        fingerprint.update(name.encode())
        fingerprint.update(item.weeks.tobytes())
        fingerprint.update(item.Z.tobytes())
        fingerprint.update(bytes(name in group for group in memberships))
    mapping = {
        "msk": {asv: {"genus": name, "pool_match": name in pre.genera,
                      "feature": name if name in pre.index else "other"} for asv, name in sorted(taxonomy.items())},
        "external": {lineage: {"genus": name, "feature": name if name in pre.index else "other"}
                     for lineage, name in sorted(external_taxonomy.items())},
    }
    return {"pre": pre, "pre_fp": fingerprint.hexdigest(), "F": pre.n_features, "cohort": cohort, "enc_pool": encoded,
            "enc_shuf": V.shuffled(encoded, pre.n_features), "pool_ids": pool_ids,
            "report": {**report, **coverage, "external_subjects": pre.n_fit_subjects, "features": pre.names},
            "mapping": mapping}


def initialized(kind, width, seeds, state=None):
    net = V.Net(kind, width, seeds)
    head = V.digest(net.heads.state_dict())
    if state is not None:
        net.load_encoder_state(state)
    encoder = V.digest(net.encoder.state_dict())
    if state is not None and encoder != V.digest(state):
        raise ValueError("Encoder transfer digest mismatch")
    return net, {"head_init_sha256": head, "encoder_init_sha256": encoder}


def measured_fit(net, params, batches, loss, validation, seed, **kwargs):
    epoch_times = []
    start = 0.0

    def start_epoch(rng):
        nonlocal start
        start = time.perf_counter()
        return batches(rng)

    def finish_epoch(network):
        value = validation(network)
        epoch_times.append(time.perf_counter() - start)
        return value

    record = T.fit(net, params, start_epoch, loss, finish_epoch, seed, **kwargs)
    record["epoch_seconds"] = epoch_times
    return record


class TimedTraining:
    fit = staticmethod(measured_fit)

    def __getattr__(self, name):
        return getattr(T, name)


pretrain = bind(V.pretrain, T=TimedTraining())


def checked_pretrain(kind, task, width, seeds, enc, tr, va, max_epochs):
    if not tr or not va:
        raise ValueError("Empty pretraining training or validation partition")
    if task == "P2":
        rng = np.random.default_rng(0)
        if any(not T.window_examples(enc, part, rng) for part in (tr, va)):
            raise ValueError("No four-week P2 pairs in a pretraining partition; no fallback is registered")
    return pretrain(kind, task, width, seeds, enc, tr, va, max_epochs)


run_external = bind(V.run_external, pretrain=checked_pretrain)


def predict_padded(net, batch):
    """Match the frozen v2 one-patient evaluation, even for padded input batches."""
    width = batch["q_mask"].shape[1]
    rows = []
    for part, _ in T.chunks(batch, 1):
        prediction = net.forecast(part)
        rows.append(pad(prediction, (0, 0, 0, width - prediction.shape[1])))
    return torch.cat(rows, dim=0)


@torch.no_grad()
def predict(net, examples, enc):
    net.eval()
    predictions = []
    for start in range(0, len(examples), T.BATCH):
        part = examples[start:start + T.BATCH]
        output = predict_padded(net, T.collate(part, enc))
        predictions.extend(row[:len(item["query"])].numpy() for row, item in zip(output, part))
    return predictions


def fit_forecast(kind, group, shared, enc, train, validation, seeds, state, max_epochs):
    net, record = initialized(kind, shared["F"], seeds, state)
    examples = list(forecast_examples(enc, train))
    vb = T.collate(list(forecast_examples(enc, validation)), enc)

    def batches(rng):
        extra = T.window_examples(enc, train, rng) if group == "W" else []
        return T.batches(examples + extra, enc, rng)

    def loss(network, batch):
        return T.forecast_loss(network.forecast(batch), batch)

    micro = T.MICRO[kind]
    params = list(net.encoder.parameters()) + list(net.heads.parameters())
    record.update(measured_fit(net, params, batches, loss, lambda n: T.chunked_value(loss, n, vb, micro),
                               seeds["base"] + 102, max_epochs=max_epochs, micro=micro))
    return net, record


def score(predictions, examples, enc, pre):
    result = {}
    for predicted, example in zip(predictions, examples, strict=True):
        pid, query = example["pid"], example["query"]
        expected = pre.to_clr(enc[pid].Z[query])
        predicted = pre.to_clr(predicted)
        squared = (expected - predicted) ** 2
        p, y = softmax(predicted), softmax(expected)
        log_delta = np.log(p + 1e-6) - np.log(y + 1e-6)
        centered = log_delta - log_delta.mean(axis=1, keepdims=True)
        days = np.rint(enc[pid].weeks[query] * 7).astype(int)
        result[pid] = {"mse": float(squared.mean()), "relative_mae": float(np.abs(p - y).mean()),
                       "aitchison": float(np.linalg.norm(centered, axis=1).mean()),
                       "horizon": {f"{a}-{b}": float(squared[(days >= a) & (days <= b)].mean())
                                   for a, b in HORIZONS if ((days >= a) & (days <= b)).any()}}
    return result


def run_fold(shared, root, repeat, fold, max_epochs, evaluate=True):
    cohort = shared["cohort"]
    outer, test = split(cohort, repeat, fold)
    sizes = nested(cohort, outer, repeat, fold)
    tests = set(test)
    records, diagnostics, failures, nets = {}, {}, {}, {}
    for n, pair in sizes.items():
        if pair is None:
            failures[str(n)] = "No eligible forecast examples after one redraw"
            continue
        train, val = pair
        if tests & set(train + val) or set(train) & set(val):
            raise ValueError("Patient leakage across split partitions")
        enc = encode(cohort, train + val, shared["pre"])
        for kind in MODELS:
            seeds = V.seeds_for(repeat, fold, kind)
            local = {}
            for task in ("P1", "P2"):
                local["I-" + task], rec = checked_pretrain(kind, task, shared["F"], seeds, enc, train, val, max_epochs)
                diagnostics[f"{n}:{kind}:I-{task}"] = rec
            head = None
            for group in GROUPS:
                state = local.get(group)
                if group in V.EXT_INITS:
                    state = V.load_state(V.ext_dir(root), f"pretrain_{kind}_{group}", "encoder_sha256",
                                         shared["pre_fp"])[0]
                key = f"{n}:{kind}:{group}"
                net, rec = fit_forecast(kind, group, shared, enc, train, val, seeds, state, max_epochs)
                head = rec["head_init_sha256"] if head is None else head
                if head != rec["head_init_sha256"]:
                    raise ValueError("Downstream head initialization differs across groups")
                if evaluate:
                    nets[key] = net
                records[key] = rec
    result = {"repeat": repeat, "fold": fold, "n_test": len(test), "outer_training": len(outer),
              "n_fit": {str(n): len(pair[0]) for n, pair in sizes.items() if pair is not None},
              "excluded": failures, "fits": records, "pretraining": diagnostics, "pre_fingerprint": shared["pre_fp"]}
    if evaluate:
        enc_test = encode(cohort, test, shared["pre"])
        examples = list(forecast_examples(enc_test, test))
        if len(examples) != len(test):
            raise ValueError("Ineligible patient in the locked test population")
        result["scores"] = {key: score(predict(net, examples, enc_test), examples, enc_test, shared["pre"])
                            for key, net in nets.items()}
        for name, predictions in T.baseline_forecasts(examples, enc_test).items():
            result["scores"][name] = score(predictions, examples, enc_test, shared["pre"])
    return result


def peak_mib():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def per_epoch(records):
    return {key: {**rec, "seconds_per_epoch": rec["seconds"] / rec["epochs_run"]}
            for key, rec in records.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "external", "fold", "precheck"))
    for name in ("msk", "pool-cache", "accessions", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=0)
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--group", choices=V.EXT_INITS)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--authorized", action="store_true")
    args = parser.parse_args()
    if not args.authorized:
        parser.error("Real data execution requires authorization")
    if args.mode == "external" and (not args.model or not args.group):
        parser.error("External tasks require a model and group")
    torch.set_num_threads(args.threads)
    started = time.perf_counter()
    shared = build(args.msk, args.pool_cache, args.accessions, external_only=args.mode == "external")
    root = args.output
    if args.mode in ("prepare", "precheck"):
        root.mkdir(mode=0o700)
        write_json(root / "data_summary.json", {**shared["report"], "pre_fingerprint": shared["pre_fp"]})
        write_json(root / "genus_mapping.json", shared["mapping"])
    else:
        ready = json.loads((root / "data_summary.json").read_text(encoding="utf-8"))
        if ready["pre_fingerprint"] != shared["pre_fp"]:
            raise ValueError("External pool differs from the prepared run")
        if args.mode == "fold" and ready["eligible_patients"] != shared["report"]["eligible_patients"]:
            raise ValueError("MSK eligibility count differs from the prepared run")
    if args.mode == "external":
        destination = root / f"claim-{args.model}-{args.group}"
        destination.mkdir()
        _, setting, task = args.group.split("-")
        run_external(shared, root, args.model, setting, task, T.MAX_EPOCHS)
    elif args.mode == "fold":
        destination = root / f"r{args.repeat}_f{args.fold}"
        destination.mkdir(mode=0o700)
        result = run_fold(shared, root, args.repeat, args.fold, T.MAX_EPOCHS)
        write_json(destination / "private.json", result)
    elif args.mode == "precheck":
        external = {}
        for kind in MODELS:
            for setting, task in V.EXT:
                _, rec = run_external(shared, root, kind, setting, task, 2)
                external[f"{kind}:{setting}:{task}"] = rec
        result = run_fold(shared, root, 0, 0, 2, evaluate=False)
        report = {"data": shared["report"], "external": per_epoch(external),
                  "incohort": per_epoch(result["pretraining"]), "downstream": per_epoch(result["fits"]),
                  "excluded": result["excluded"], "elapsed_seconds": time.perf_counter() - started,
                  "peak_rss_mib": peak_mib()}
        write_json(root / "precheck.json", report)


if __name__ == "__main__":
    main()
