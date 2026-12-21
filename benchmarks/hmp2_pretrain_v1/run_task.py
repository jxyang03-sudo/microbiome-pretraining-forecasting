"""Full run, scheduled as independent Slurm array tasks. Scheduling only: every fit calls the same `pretrain` /
`downstream` / `evaluate` / `baselines_cls` functions as run_fold.py, with the same seeds, so a fit's result does not
depend on which task runs it or in what order.

Groups (one manifest entry per array task):
  A  M2 pretraining (P1, P2)                                            30 tasks
  B  M1 whole fold (2 pretrains + 30 downstream) + M2 Scratch/W fits    15 + 180 tasks
  C  M2 downstream fits initialised from P1/P2 (after A)                270 tasks
  D  per-fold test evaluation (after A, B, C; refuses unless all 64 fit records verify)   15 tasks
  E  status summary (after D; counts only, no metrics)                  1 task

Isolation: fit tasks encode outer-train participants only. Test participants are encoded only in group D.
Every output file is opened exclusively ('x'); nothing is overwritten.

  python -B -m benchmarks.hmp2_pretrain_v1.run_task GROUP INDEX [--root DIR] [--max-epochs N]
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import training as T
from .data import load_cohort, outer_split, inner_split, Preprocessor, encode
from .models import Net, parameter_counts
from .run_fold import MODELS, PRETEXTS, TASKS, FRACTIONS, seeds_for, digest, pretrain, downstream, evaluate, baselines_cls

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / 'runs' / 'full_v1'
REPEATS, FOLDS = 3, 5


def inits_for(task):
    return ('Scratch', 'P1', 'P2') + (('W',) if task == 'forecast' else ())


def manifest(repeats=REPEATS, folds=FOLDS):
    g = {'A': [], 'B': [], 'C': [], 'D': [], 'E': [{'kind': 'status'}]}
    for r in range(repeats):
        for f in range(folds):
            g['B'].append({'kind': 'M1_fold', 'repeat': r, 'fold': f})
            for p in PRETEXTS:
                g['A'].append({'kind': 'pretrain', 'model': 'M2', 'pretext': p, 'repeat': r, 'fold': f})
            for task in TASKS:
                for init in inits_for(task):
                    for frac in FRACTIONS:
                        t = {'kind': 'downstream', 'model': 'M2', 'task': task, 'init': init, 'frac': frac, 'repeat': r, 'fold': f}
                        g['C' if init in PRETEXTS else 'B'].append(t)
            g['D'].append({'kind': 'evaluate', 'repeat': r, 'fold': f})
    return g


def expected_fits(kind):
    keys = ['pretrain_%s_%s' % (kind, p) for p in PRETEXTS]
    keys += ['%s_%s_%s_%s' % (kind, task, init, frac) for task in TASKS for init in inits_for(task) for frac in FRACTIONS]
    return keys


# ---------------- fold context (deterministic; recomputed by every task) ----------------
def context(repeat, fold):
    species, cohort = load_cohort()
    train, test = outer_split(cohort, repeat, fold)
    inner_tr, val = inner_split(train, cohort, repeat, fold)
    pre = Preprocessor().fit([cohort[i] for i in train], species)
    enc = encode(cohort, train, pre)                                   # label-free; test not encoded
    labels = {i: cohort[i].label for i in train}
    return {'cohort': cohort, 'train': train, 'test': test, 'inner_tr': inner_tr, 'val': val, 'pre': pre, 'enc': enc,
            'labels': labels}


def fingerprint(ctx):
    h = hashlib.sha256()
    for part in (ctx['train'], ctx['test'], ctx['inner_tr'], ctx['val'], ctx['pre'].names):
        h.update(('\x1f'.join(part) + '\x1e').encode())
    h.update(repr(float(ctx['pre'].eps)).encode())
    return h.hexdigest()


def fold_dirs(root, repeat, fold):
    d = Path(root) / ('r%d_f%d' % (repeat, fold))
    (d / 'fits').mkdir(parents=True, exist_ok=True)
    priv = d / 'private'
    priv.mkdir(mode=0o700, exist_ok=True)
    return d, priv


def write_state(path, state):
    buf = io.BytesIO()
    torch.save(state, buf)
    with open(path, 'xb') as f:
        f.write(buf.getvalue())


def write_json(path, obj, indent=1):
    with open(path, 'x', encoding='utf-8') as f:
        json.dump(obj, f, indent=indent)


def load_pretrained(d, priv, kind, pretext):
    rec = json.loads((d / 'fits' / ('pretrain_%s_%s.json' % (kind, pretext))).read_text(encoding='utf-8'))
    state = torch.load(priv / ('pretrain_%s_%s.pt' % (kind, pretext)))
    if digest(state) != rec['encoder_sha256']:
        raise RuntimeError('pretrained encoder digest mismatch %s %s' % (kind, pretext))
    return state, rec


# ---------------- fit tasks ----------------
def run_pretrain(ctx, root, kind, pretext, repeat, fold, max_epochs):
    d, priv = fold_dirs(root, repeat, fold)
    F = ctx['pre'].n_features
    state, rec = pretrain(kind, pretext, F, seeds_for(repeat, fold, kind), ctx['enc'], ctx['inner_tr'], ctx['val'], max_epochs)
    write_state(priv / ('pretrain_%s_%s.pt' % (kind, pretext)), state)
    rec.update(encoder_sha256=digest(state), fold_fingerprint=fingerprint(ctx), max_epochs=max_epochs,
               threads=torch.get_num_threads())
    write_json(d / 'fits' / ('pretrain_%s_%s.json' % (kind, pretext)), rec)
    return state, rec


def run_downstream(ctx, root, kind, task, init, frac, repeat, fold, max_epochs, pretrained=None):
    d, priv = fold_dirs(root, repeat, fold)
    if pretrained is None:
        pretrained = {}
        if init in PRETEXTS:
            pretrained[(kind, init)] = load_pretrained(d, priv, kind, init)[0]
    F = ctx['pre'].n_features
    net, rec = downstream(kind, task, init, frac, F, seeds_for(repeat, fold, kind), ctx['enc'], ctx['labels'], ctx['cohort'],
                          ctx['inner_tr'], ctx['val'], pretrained, repeat, fold, max_epochs)
    key = '%s_%s_%s_%s' % (kind, task, init, frac)
    write_state(priv / (key + '.pt'), net.state_dict())
    rec.update(final_sha256=digest(net.state_dict()), fold_fingerprint=fingerprint(ctx), max_epochs=max_epochs,
               threads=torch.get_num_threads())
    write_json(d / 'fits' / (key + '.json'), rec)
    return net, rec


def run_m1_fold(ctx, root, repeat, fold, max_epochs):
    pretrained = {}
    for p in PRETEXTS:
        pretrained[('M1', p)] = run_pretrain(ctx, root, 'M1', p, repeat, fold, max_epochs)[0]
    for task in TASKS:
        for init in inits_for(task):
            for frac in FRACTIONS:
                run_downstream(ctx, root, 'M1', task, init, frac, repeat, fold, max_epochs, pretrained)


# ---------------- verification + evaluation ----------------
def verify_fold(ctx, root, repeat, fold):
    """All 64 fit records present, same fold fingerprint, shared head init across inits, exact encoder transfer."""
    d, priv = fold_dirs(root, repeat, fold)
    fp = fingerprint(ctx)
    recs, missing = {}, []
    for kind in MODELS:
        for key in expected_fits(kind):
            p = d / 'fits' / (key + '.json')
            if p.exists() and (priv / (key + '.pt')).exists():
                recs[key] = json.loads(p.read_text(encoding='utf-8'))
            else:
                missing.append(key)
    checks = {'all_fits_present': not missing}
    if missing:
        return checks, recs, missing
    checks['fingerprints_match'] = all(r['fold_fingerprint'] == fp for r in recs.values())
    heads_same, enc_ok = True, True
    for kind in MODELS:
        for task in TASKS:
            for frac in FRACTIONS:
                rs = {i: recs['%s_%s_%s_%s' % (kind, task, i, frac)] for i in inits_for(task)}
                heads_same &= len({r['head_init_sha256'] for r in rs.values()}) == 1
                enc_ok &= rs['Scratch']['encoder_init_sha256'] == rs.get('W', rs['Scratch'])['encoder_init_sha256']
                for p in PRETEXTS:
                    enc_ok &= rs[p]['encoder_init_sha256'] == recs['pretrain_%s_%s' % (kind, p)]['encoder_sha256']
                    enc_ok &= rs[p]['encoder_init_sha256'] != rs['Scratch']['encoder_init_sha256']
    checks['heads_identical_across_inits'] = bool(heads_same)
    checks['encoder_transfer_exact'] = bool(enc_ok)
    return checks, recs, missing


def load_nets(ctx, root, repeat, fold, recs):
    d, priv = fold_dirs(root, repeat, fold)
    F = ctx['pre'].n_features
    nets = {}
    for kind in MODELS:
        seeds = seeds_for(repeat, fold, kind)
        for task in TASKS:
            for init in inits_for(task):
                for frac in FRACTIONS:
                    key = '%s_%s_%s_%s' % (kind, task, init, frac)
                    net = Net(kind, F, seeds)
                    state = torch.load(priv / (key + '.pt'))
                    if digest(state) != recs[key]['final_sha256']:
                        raise RuntimeError('saved weights digest mismatch ' + key)
                    net.load_state_dict(state, strict=True)
                    nets[(kind, task, init, frac)] = net.eval()
    return nets


def run_evaluate(ctx, root, repeat, fold):
    d, priv = fold_dirs(root, repeat, fold)
    t0 = time.perf_counter()
    checks, recs, missing = verify_fold(ctx, root, repeat, fold)
    audit = {'repeat': repeat, 'fold': fold, 'n_train': len(ctx['train']), 'n_test': len(ctx['test']),
             'n_inner_train': len(ctx['inner_tr']), 'n_val': len(ctx['val']), 'n_features': ctx['pre'].n_features,
             'feature_names': ctx['pre'].names, 'eps': ctx['pre'].eps,
             'preprocessor_fit_participants': ctx['pre'].n_fit_participants, 'fold_fingerprint': fingerprint(ctx),
             'isolation': {'test_in_train': len(set(ctx['test']) & set(ctx['train'])),
                           'test_encoded_before_eval': len(set(ctx['test']) & set(ctx['enc'])),
                           'val_in_inner_train': len(set(ctx['val']) & set(ctx['inner_tr']))},
             'parameters': {k: parameter_counts(Net(k, ctx['pre'].n_features, seeds_for(repeat, fold, k))) for k in MODELS},
             'checks': checks, 'missing_fits': missing,
             'fits': {k: {a: b for a, b in r.items() if a != 'trace'} for k, r in recs.items()}}
    ok = all(checks.values()) and all(v == 0 for v in audit['isolation'].values())
    audit['test_evaluated'] = False
    if ok:
        nets = load_nets(ctx, root, repeat, fold, recs)
        res, enc_te = evaluate(nets, ctx['cohort'], ctx['test'], ctx['pre'], priv)
        for task, rows in baselines_cls(ctx['cohort'], ctx['train'], ctx['test'], ctx['enc'], enc_te).items():
            if set(rows) & set(res[task]):
                raise RuntimeError('baseline name collides with a model tag')
            res[task].update(rows)        # merge: run_fold's res.update(...) replaced the neural cls predictions (fixed r2)
        res['labels'] = {i: ctx['cohort'][i].label for i in ctx['test']}
        res['diagnosis'] = {i: ctx['cohort'][i].diagnosis for i in ctx['test']}
        write_json(priv / 'test_results.json', res, indent=None)
        audit['test_evaluated'] = True
    audit['seconds'] = time.perf_counter() - t0
    write_json(d / 'audit.json', audit)
    if not ok:
        raise SystemExit('fold r%d f%d not evaluated: %s' % (repeat, fold, missing or checks))
    return audit


def run_status(root, man):
    """Counts only (which files exist); reads no metrics."""
    root = Path(root)
    folds = {}
    for t in man['D']:
        d = root / ('r%d_f%d' % (t['repeat'], t['fold']))
        n_fits = len(list((d / 'fits').glob('*.json'))) if (d / 'fits').exists() else 0
        a = json.loads((d / 'audit.json').read_text(encoding='utf-8')) if (d / 'audit.json').exists() else None
        folds[d.name] = {'fit_records': n_fits, 'audit': a is not None,
                         'test_evaluated': bool(a and a.get('test_evaluated')),
                         'checks': a.get('checks') if a else None, 'missing_fits': a.get('missing_fits') if a else None}
    out = {'folds': folds, 'n_folds_evaluated': sum(v['test_evaluated'] for v in folds.values()),
           'status': 'complete' if all(v['test_evaluated'] for v in folds.values()) else 'incomplete'}
    write_json(root / 'status.json', out)
    return out


def run_entry(t, root, max_epochs, man=None, context_fn=context):
    if t['kind'] == 'status':
        return run_status(root, man or manifest())
    ctx = context_fn(t['repeat'], t['fold'])
    if t['kind'] == 'M1_fold':
        return run_m1_fold(ctx, root, t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'pretrain':
        return run_pretrain(ctx, root, t['model'], t['pretext'], t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'downstream':
        return run_downstream(ctx, root, t['model'], t['task'], t['init'], t['frac'], t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'evaluate':
        return run_evaluate(ctx, root, t['repeat'], t['fold'])
    raise ValueError(t['kind'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=list('ABCDE'))
    ap.add_argument('index', type=int)
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    ap.add_argument('--max-epochs', type=int, default=T.MAX_EPOCHS)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    man = manifest()
    t = man[a.group][a.index]
    print('task', a.group, a.index, json.dumps(t), flush=True)
    run_entry(t, a.root, a.max_epochs, man)
    print('done', flush=True)


if __name__ == '__main__':
    main()
