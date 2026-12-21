"""Schedule the two v1 encoder adaptations using the frozen v1 extension flow."""

import argparse
import json
import os
from pathlib import Path
from types import FunctionType

import torch

from benchmarks.hmp2_pretrain_v1_models import run_task_more as M
from benchmarks.prediction_backfill_v1.predictions import collect

from .models import KINDS, OPTIONAL_KINDS, Net


def bind(function, **bindings):
    return FunctionType(function.__code__, dict(function.__globals__, **bindings),
                        function.__name__, function.__defaults__, function.__closure__)


def seeds_for(repeat, fold, kind):
    base = 1000000 + 100000 * repeat + 1000 * fold + {'M7': 100, 'M8': 200, 'M7F': 300, 'M8F': 400}[kind]
    return {'base': base, 'encoder': base + 1, 'head': base + 2, 'pretext': base + 3}


def manifest(kinds=KINDS):
    return bind(M.manifest, KINDS=kinds)()


def evaluate(ctx, root, repeat, fold, kinds=KINDS):
    directory, private = M.fold_dirs(root, repeat, fold)
    prediction_path = private / 'test_predictions_batch2.json'
    results_path = private / 'test_results.json'
    audit_path = directory / 'audit.json'
    for path in (prediction_path, results_path, audit_path):
        if path.exists():
            raise FileExistsError(path)
    checks, records, missing = M.verify_fold(ctx, root, repeat, fold, kinds)
    isolation = {'test_in_train': len(set(ctx['test']) & set(ctx['train'])),
                 'test_encoded_before_eval': len(set(ctx['test']) & set(ctx['enc'])),
                 'val_in_inner_train': len(set(ctx['val']) & set(ctx['inner_tr']))}
    if missing or not all(checks.values()) or any(isolation.values()):
        raise ValueError(f'unverified fold: {checks}, missing={missing}')
    nets = bind(M.load_nets, NetX=Net, seeds_for=seeds_for)(ctx, root, repeat, fold, records, kinds)
    prediction, results, enc_test = collect(nets.items(), ctx['cohort'], ctx['test'], ctx['pre'])
    for task, baselines in M.baselines_cls(ctx['cohort'], ctx['train'], ctx['test'], ctx['enc'], enc_test).items():
        results[task].update(baselines)
        prediction[task].update(baselines)
    results['labels'] = prediction['labels']
    results['diagnosis'] = {pid: ctx['cohort'][pid].diagnosis for pid in ctx['test']}
    audit = {'repeat': repeat, 'fold': fold, 'models': list(kinds), 'n_test': len(ctx['test']),
             'n_features': ctx['pre'].n_features, 'fold_fingerprint': M.fingerprint(ctx),
             'checks': checks, 'missing_fits': [], 'isolation': isolation, 'test_evaluated': True,
             'parameters': {k: M.parameter_counts(Net(k, ctx['pre'].n_features, seeds_for(repeat, fold, k)))
                            for k in kinds}}
    M.write_json(prediction_path, prediction)
    M.write_json(results_path, results)
    M.write_json(audit_path, audit)
    return audit


def run_entry(entry, root, max_epochs=M.T.MAX_EPOCHS, context_fn=M.context, kinds=KINDS):
    shared = {'NetX': Net, 'seeds_for': seeds_for, 'MICRO': dict.fromkeys(kinds, 2)}
    fits = bind(M.run_fold_fits, **shared, pretrain=bind(M.pretrain, **shared),
                downstream=bind(M.downstream, **shared))
    entrypoint = bind(M.run_entry, run_fold_fits=fits, run_evaluate=evaluate)
    return entrypoint(entry, root, max_epochs, man=manifest(kinds), context_fn=context_fn, kinds=kinds)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('manifest', 'B', 'D', 'E'))
    p.add_argument('index', type=int, nargs='?')
    p.add_argument('--root', type=Path)
    p.add_argument('--models', nargs='+', choices=KINDS + OPTIONAL_KINDS, default=KINDS)
    args = p.parse_args()
    kinds = tuple(args.models)
    if len(kinds) != len(set(kinds)):
        p.error('duplicate model')
    stages = manifest(kinds)
    if args.stage == 'manifest':
        print(json.dumps(stages, indent=1))
        return
    if args.root is None or args.index is None or not 0 <= args.index < len(stages[args.stage]):
        p.error('a new run root and valid stage index are required')
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    run_entry(stages[args.stage][args.index], args.root, kinds=kinds)


if __name__ == '__main__':
    main()
