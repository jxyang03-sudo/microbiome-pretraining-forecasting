"""v2 fits and evaluation (preregistration v2).

Reuses the locked v1 machinery unchanged: examples, fit loop, losses, Net (M1/M2), seeds_for, pretrain(), evaluate(),
baselines_cls(). New here: the feature space / pseudocount / standardisation fitted once on the external pool (subjects
for prevalence, samples for eps/mean/sd); external pretraining (E-all, E-adult, E-shuf) once per model; downstream fits
with nine (forecast) / eight (classification) initialisations; verification of exact encoder transfer per init.

Groups (one manifest entry per Slurm array task):
  X  external pretraining, 2 models x 5 (all-P1, all-P2, adult-P1, adult-P2, shuf-P1)                  10
  A  M2 in-cohort pretraining (I-P1, I-P2) per fold                                                     30
  B  M1 whole fold (in-cohort pretraining + 75 downstream fits), after X                                15
  S  M2 Scratch/W downstream fits, no dependency                                                       180
  C  M2 downstream fits from I-*/E-* encoders, after X and A                                           945
  D  test evaluation per fold (refuses unless all fit records verify), after B, S, C                     15
  E  status counts                                                                                      1
The held-out HallAB_2017 cohort is never loaded here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from benchmarks.hmp2_pretrain_v1 import training as T
from benchmarks.hmp2_pretrain_v1.data import Preprocessor, Encoded, Participant, encode, outer_split, inner_split, label_subset
from benchmarks.hmp2_pretrain_v1.models import Net, parameter_counts
from benchmarks.hmp2_pretrain_v1.run_fold import (seeds_for, digest, one_batch, pretrain, evaluate, baselines_cls, TASKS,
                                                  FRACTIONS, PRETEXTS)
from benchmarks.hmp2_pretrain_v1.run_task import write_state, write_json
from . import data_v2 as D

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / 'runs' / 'full_v2'
MODELS, REPEATS, FOLDS = ('M1', 'M2'), 3, 5
EXT = (('all', 'P1'), ('all', 'P2'), ('adult', 'P1'), ('adult', 'P2'), ('shuf', 'P1'))
EXT_INITS = tuple('E-%s-%s' % s for s in EXT)
INCOHORT = ('I-P1', 'I-P2')
CLS_INITS = ('Scratch',) + INCOHORT + EXT_INITS
FORECAST_INITS = ('Scratch', 'W') + INCOHORT + EXT_INITS
SHUF_SEED = 2026112700


def inits_for(task):
    return FORECAST_INITS if task == 'forecast' else CLS_INITS


def ext_seeds(kind, setting):
    base = 900000 + (0 if kind == 'M1' else 500) + {'all': 10, 'adult': 20, 'shuf': 30}[setting]
    return {'encoder': base + 1, 'head': base + 2, 'pretext': base + 3, 'base': base}


# ---------------- shared data (deterministic; cached per process) ----------------
_SHARED = {}


def pre_fingerprint(pre):
    h = hashlib.sha256()
    h.update(('\x1f'.join(pre.names)).encode())
    for a in (np.array([pre.eps]), pre.mean, pre.sd, pre.M):
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()


def shuffled(enc_pool, F):
    """E-shuf: each pool sample (row, in sorted-pid order) has its F standardised values permuted by its own fixed
    permutation, seed [SHUF_SEED, row index]; times and masks unchanged."""
    out, g = {}, 0
    for pid in sorted(enc_pool):
        e = enc_pool[pid]
        Z = np.empty_like(e.Z)
        for r in range(len(e.Z)):
            Z[r] = e.Z[r][np.random.default_rng([SHUF_SEED, g]).permutation(F)]
            g += 1
        out[pid] = Encoded(pid, e.weeks.copy(), Z)
    return out


def shared(built=None, loader=None):
    key = str(built)
    if key in _SHARED:
        return _SHARED[key]
    b = loader() if loader else D.load(built or D.BUILT)
    groups = {}
    for p, s in zip(b['pool'], b['pool_subject']):
        groups.setdefault(s, []).append(p)
    fit_parts = [Participant(s, 'external', np.concatenate([q.weeks for q in g]), np.concatenate([q.X for q in g]))
                 for s, g in sorted(groups.items())]
    pre = Preprocessor().fit(fit_parts, b['species'])
    pool = {p.pid: p for p in b['pool']}
    enc_pool = encode(pool, sorted(pool), pre)
    adult = {p.pid: a for p, a in zip(b['pool'], b['pool_adult'])}
    val = b['pool_val']
    ids = {'all': ([i for i in sorted(pool) if not val[i]], [i for i in sorted(pool) if val[i]])}
    ids['adult'] = tuple([i for i in part if adult[i]] for part in ids['all'])
    ids['shuf'] = ids['all']
    s = {'pre': pre, 'pre_fp': pre_fingerprint(pre), 'F': pre.n_features, 'enc_pool': enc_pool,
         'enc_shuf': shuffled(enc_pool, pre.n_features), 'pool_ids': ids, 'hmp2': {p.pid: p for p in b['hmp2']},
         'pool_subjects': len(groups), 'report': b['report']}
    _SHARED[key] = s
    return s


def fold_context(S, repeat, fold):
    cohort = S['hmp2']
    train, test = outer_split(cohort, repeat, fold)
    inner_tr, val = inner_split(train, cohort, repeat, fold)
    enc = encode(cohort, train, S['pre'])                                     # label-free; test not encoded
    h = hashlib.sha256()
    for part in (train, test, inner_tr, val):
        h.update(('\x1f'.join(part) + '\x1e').encode())
    h.update(S['pre_fp'].encode())
    return {'cohort': cohort, 'train': train, 'test': test, 'inner_tr': inner_tr, 'val': val, 'enc': enc,
            'labels': {i: cohort[i].label for i in train}, 'fingerprint': h.hexdigest()}


# ---------------- files ----------------
def fold_dir(root, repeat, fold):
    d = Path(root) / ('r%d_f%d' % (repeat, fold))
    (d / 'fits').mkdir(parents=True, exist_ok=True)
    (d / 'private').mkdir(mode=0o700, exist_ok=True)
    return d


def ext_dir(root):
    d = Path(root) / 'external'
    (d / 'fits').mkdir(parents=True, exist_ok=True)
    (d / 'private').mkdir(mode=0o700, exist_ok=True)
    return d


def load_state(d, key, rec_field, expect=None):
    rec = json.loads((d / 'fits' / (key + '.json')).read_text(encoding='utf-8'))
    state = torch.load(d / 'private' / (key + '.pt'))
    if digest(state) != rec[rec_field]:
        raise RuntimeError('digest mismatch ' + key)
    if expect is not None and rec.get('pre_fingerprint') != expect:
        raise RuntimeError('preprocessing fingerprint mismatch ' + key)
    return state, rec


# ---------------- fits ----------------
def run_external(S, root, kind, setting, task, max_epochs):
    d = ext_dir(root)
    tr, va = S['pool_ids'][setting]
    enc = S['enc_shuf'] if setting == 'shuf' else S['enc_pool']
    state, rec = pretrain(kind, task, S['F'], ext_seeds(kind, setting), enc, tr, va, max_epochs)
    key = 'pretrain_%s_E-%s-%s' % (kind, setting, task)
    write_state(d / 'private' / (key + '.pt'), state)
    rec.update(encoder_sha256=digest(state), pre_fingerprint=S['pre_fp'], n_train=len(tr), n_val=len(va), max_epochs=max_epochs,
               threads=torch.get_num_threads())
    write_json(d / 'fits' / (key + '.json'), rec)
    return state, rec


def run_incohort(S, ctx, root, kind, task, repeat, fold, max_epochs):
    d = fold_dir(root, repeat, fold)
    state, rec = pretrain(kind, task, S['F'], seeds_for(repeat, fold, kind), ctx['enc'], ctx['inner_tr'], ctx['val'], max_epochs)
    key = 'pretrain_%s_I-%s' % (kind, task)
    write_state(d / 'private' / (key + '.pt'), state)
    rec.update(encoder_sha256=digest(state), fold_fingerprint=ctx['fingerprint'], pre_fingerprint=S['pre_fp'],
               max_epochs=max_epochs, threads=torch.get_num_threads())
    write_json(d / 'fits' / (key + '.json'), rec)
    return state, rec


def encoder_for(S, root, kind, init, repeat, fold):
    if init in ('Scratch', 'W'):
        return None
    if init.startswith('I-'):
        return load_state(fold_dir(root, repeat, fold), 'pretrain_%s_%s' % (kind, init), 'encoder_sha256', S['pre_fp'])[0]
    return load_state(ext_dir(root), 'pretrain_%s_%s' % (kind, init), 'encoder_sha256', S['pre_fp'])[0]


def downstream(kind, task, init, frac, F, seeds, enc, labels, cohort, inner_tr, val, encoder_state, repeat, fold, max_epochs):
    """v1 run_fold.downstream with the initialisation given as an encoder state (None = random, Scratch / W)."""
    ids = label_subset(inner_tr, cohort, frac, repeat, fold)
    net = Net(kind, F, seeds)
    head0 = digest(net.heads.state_dict())
    if encoder_state is not None:
        net.load_encoder_state(encoder_state)
    enc0 = digest(net.encoder.state_dict())
    params = list(net.encoder.parameters()) + list(net.heads.parameters())
    seed = seeds['base'] + 100 + 10 * TASKS.index(task) + FRACTIONS.index(frac)        # identical across inits
    vrng = np.random.default_rng([seeds['base'], 8, TASKS.index(task)])
    if task == 'forecast':
        train_ex = T.forecast_examples(enc, ids)
        vb = one_batch(T.forecast_examples(enc, val), enc)
        loss = lambda n, b: T.forecast_loss(n.forecast(b), b)                     # noqa: E731
        if init == 'W':
            build = lambda rng: train_ex + T.window_examples(enc, ids, rng)       # noqa: E731
        else:
            build = lambda rng: train_ex                                          # noqa: E731
    else:
        version = 'early' if task == 'cls_early' else 'all'
        eligible = [i for i in ids if T.cls_examples(enc, [i], version, np.random.default_rng(0))]
        y = np.array([labels[i] for i in eligible], float)
        pw = torch.tensor((1 - y).sum() / max(y.sum(), 1.0))
        if version == 'early':
            ex = T.cls_examples(enc, eligible, 'early')
            build = lambda rng: ex                                                # noqa: E731
            vex = T.cls_examples(enc, val, 'early')
        else:
            build = lambda rng: T.cls_examples(enc, eligible, 'all', rng)         # noqa: E731
            vex = T.cls_examples(enc, val, 'all', vrng, draws=T.VAL_DRAWS)
        vb = one_batch(vex, enc)

        def loss(n, b):
            lab = torch.tensor([labels[p] for p in b['pids']], dtype=torch.float32)
            return T.cls_loss(n.classify(b), lab, pw)
    micro = T.MICRO[kind]
    rec = T.fit(net, params, lambda rng: T.batches(build(rng), enc, rng), loss,
                lambda n: T.chunked_value(loss, n, vb, micro), seed, max_epochs=max_epochs, micro=micro)
    rec.update(n_train_participants=len(ids), head_init_sha256=head0, encoder_init_sha256=enc0)
    return net, rec


def run_downstream(S, ctx, root, kind, task, init, frac, repeat, fold, max_epochs, encoder_state=None, have_state=False):
    d = fold_dir(root, repeat, fold)
    if not have_state:
        encoder_state = encoder_for(S, root, kind, init, repeat, fold)
    net, rec = downstream(kind, task, init, frac, S['F'], seeds_for(repeat, fold, kind), ctx['enc'], ctx['labels'], ctx['cohort'],
                          ctx['inner_tr'], ctx['val'], encoder_state, repeat, fold, max_epochs)
    key = '%s_%s_%s_%s' % (kind, task, init, frac)
    write_state(d / 'private' / (key + '.pt'), net.state_dict())
    rec.update(final_sha256=digest(net.state_dict()), fold_fingerprint=ctx['fingerprint'], pre_fingerprint=S['pre_fp'],
               max_epochs=max_epochs, threads=torch.get_num_threads())
    write_json(d / 'fits' / (key + '.json'), rec)
    return net, rec


def run_m1_fold(S, ctx, root, repeat, fold, max_epochs):
    states = {}
    for p in PRETEXTS:
        states['I-' + p] = run_incohort(S, ctx, root, 'M1', p, repeat, fold, max_epochs)[0]
    for task in TASKS:
        for init in inits_for(task):
            st = states.get(init) if init.startswith('I-') else encoder_for(S, root, 'M1', init, repeat, fold)
            for frac in FRACTIONS:
                run_downstream(S, ctx, root, 'M1', task, init, frac, repeat, fold, max_epochs, st, have_state=True)


# ---------------- verification + evaluation ----------------
def expected_fits(kind):
    return ['pretrain_%s_%s' % (kind, i) for i in INCOHORT] + \
        ['%s_%s_%s_%s' % (kind, task, init, frac) for task in TASKS for init in inits_for(task) for frac in FRACTIONS]


def verify_fold(S, ctx, root, repeat, fold, kinds=MODELS):
    d, e = fold_dir(root, repeat, fold), ext_dir(root)
    recs, missing = {}, []
    for kind in kinds:
        for key in expected_fits(kind):
            if (d / 'fits' / (key + '.json')).exists() and (d / 'private' / (key + '.pt')).exists():
                recs[key] = json.loads((d / 'fits' / (key + '.json')).read_text(encoding='utf-8'))
            else:
                missing.append(key)
        for init in EXT_INITS:
            key = 'pretrain_%s_%s' % (kind, init)
            if (e / 'fits' / (key + '.json')).exists():
                recs[key] = json.loads((e / 'fits' / (key + '.json')).read_text(encoding='utf-8'))
            else:
                missing.append('external/' + key)
    checks = {'all_fits_present': not missing}
    if missing:
        return checks, recs, missing
    checks['fold_fingerprints_match'] = all(r.get('fold_fingerprint', ctx['fingerprint']) == ctx['fingerprint'] for r in recs.values())
    checks['pre_fingerprints_match'] = all(r['pre_fingerprint'] == S['pre_fp'] for r in recs.values())
    heads_same, enc_ok = True, True
    for kind in kinds:
        for task in TASKS:
            for frac in FRACTIONS:
                rs = {i: recs['%s_%s_%s_%s' % (kind, task, i, frac)] for i in inits_for(task)}
                heads_same &= len({r['head_init_sha256'] for r in rs.values()}) == 1
                scratch = rs['Scratch']['encoder_init_sha256']
                enc_ok &= rs.get('W', rs['Scratch'])['encoder_init_sha256'] == scratch
                for init in INCOHORT + EXT_INITS:
                    enc_ok &= rs[init]['encoder_init_sha256'] == recs['pretrain_%s_%s' % (kind, init)]['encoder_sha256']
                    enc_ok &= rs[init]['encoder_init_sha256'] != scratch
                enc_ok &= len({rs[i]['encoder_init_sha256'] for i in INCOHORT + EXT_INITS}) == len(INCOHORT + EXT_INITS)
    checks['heads_identical_across_inits'] = bool(heads_same)
    checks['encoder_transfer_exact'] = bool(enc_ok)
    return checks, recs, missing


def run_evaluate(S, ctx, root, repeat, fold, kinds=MODELS):
    d = fold_dir(root, repeat, fold)
    t0 = time.perf_counter()
    checks, recs, missing = verify_fold(S, ctx, root, repeat, fold, kinds)
    iso = {'test_in_train': len(set(ctx['test']) & set(ctx['train'])), 'test_encoded_before_eval': len(set(ctx['test']) & set(ctx['enc'])),
           'val_in_inner_train': len(set(ctx['val']) & set(ctx['inner_tr']))}
    audit = {'repeat': repeat, 'fold': fold, 'n_train': len(ctx['train']), 'n_test': len(ctx['test']), 'n_inner_train': len(ctx['inner_tr']),
             'n_val': len(ctx['val']), 'n_features': S['F'], 'fold_fingerprint': ctx['fingerprint'], 'pre_fingerprint': S['pre_fp'],
             'isolation': iso, 'checks': checks, 'missing_fits': missing, 'test_evaluated': False,
             'parameters': {k: parameter_counts(Net(k, S['F'], seeds_for(repeat, fold, k))) for k in kinds},
             'fits': {k: {a: b for a, b in r.items() if a != 'trace'} for k, r in recs.items()}}
    ok = all(checks.values()) and all(v == 0 for v in iso.values())
    if ok:
        nets = {}
        for kind in kinds:
            for task in TASKS:
                for init in inits_for(task):
                    for frac in FRACTIONS:
                        key = '%s_%s_%s_%s' % (kind, task, init, frac)
                        net = Net(kind, S['F'], seeds_for(repeat, fold, kind))
                        state = torch.load(d / 'private' / (key + '.pt'))
                        if digest(state) != recs[key]['final_sha256']:
                            raise RuntimeError('saved weights digest mismatch ' + key)
                        net.load_state_dict(state, strict=True)
                        nets[(kind, task, init, frac)] = net.eval()
        res, enc_te = evaluate(nets, ctx['cohort'], ctx['test'], S['pre'], d / 'private')
        for task, rows in baselines_cls(ctx['cohort'], ctx['train'], ctx['test'], ctx['enc'], enc_te).items():
            if set(rows) & set(res[task]):
                raise RuntimeError('baseline name collides with a model tag')
            res[task].update(rows)
        res['labels'] = {i: ctx['cohort'][i].label for i in ctx['test']}
        res['diagnosis'] = {i: ctx['cohort'][i].diagnosis for i in ctx['test']}
        write_json(d / 'private' / 'test_results.json', res, indent=None)
        audit['test_evaluated'] = True
    audit['seconds'] = time.perf_counter() - t0
    write_json(d / 'audit.json', audit)
    if not ok:
        raise SystemExit('fold r%d f%d not evaluated: %s' % (repeat, fold, missing or checks))
    return audit


# ---------------- manifest / entry ----------------
def manifest(repeats=REPEATS, folds=FOLDS):
    g = {k: [] for k in 'XABSCDE'}
    for kind in MODELS:
        for setting, task in EXT:
            g['X'].append({'kind': 'external', 'model': kind, 'setting': setting, 'task': task})
    for r in range(repeats):
        for f in range(folds):
            g['B'].append({'kind': 'M1_fold', 'repeat': r, 'fold': f})
            for p in PRETEXTS:
                g['A'].append({'kind': 'incohort', 'model': 'M2', 'task': p, 'repeat': r, 'fold': f})
            for task in TASKS:
                for init in inits_for(task):
                    for frac in FRACTIONS:
                        t = {'kind': 'downstream', 'model': 'M2', 'task': task, 'init': init, 'frac': frac, 'repeat': r, 'fold': f}
                        g['S' if init in ('Scratch', 'W') else 'C'].append(t)
            g['D'].append({'kind': 'evaluate', 'repeat': r, 'fold': f})
    g['E'].append({'kind': 'status'})
    return g


def run_status(root, man):
    root = Path(root)
    folds = {}
    for t in man['D']:
        d = root / ('r%d_f%d' % (t['repeat'], t['fold']))
        a = json.loads((d / 'audit.json').read_text(encoding='utf-8')) if (d / 'audit.json').exists() else None
        folds[d.name] = {'fit_records': len(list((d / 'fits').glob('*.json'))) if (d / 'fits').exists() else 0,
                         'test_evaluated': bool(a and a.get('test_evaluated')), 'missing_fits': a.get('missing_fits') if a else None}
    out = {'external_records': len(list((root / 'external' / 'fits').glob('*.json'))) if (root / 'external' / 'fits').exists() else 0,
           'folds': folds, 'n_folds_evaluated': sum(v['test_evaluated'] for v in folds.values()),
           'status': 'complete' if all(v['test_evaluated'] for v in folds.values()) else 'incomplete'}
    write_json(root / 'status.json', out)
    return out


def run_entry(t, root, max_epochs, man=None, shared_fn=shared):
    if t['kind'] == 'status':
        return run_status(root, man or manifest())
    S = shared_fn()
    if t['kind'] == 'external':
        return run_external(S, root, t['model'], t['setting'], t['task'], max_epochs)
    ctx = fold_context(S, t['repeat'], t['fold'])
    if t['kind'] == 'M1_fold':
        return run_m1_fold(S, ctx, root, t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'incohort':
        return run_incohort(S, ctx, root, t['model'], t['task'], t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'downstream':
        return run_downstream(S, ctx, root, t['model'], t['task'], t['init'], t['frac'], t['repeat'], t['fold'], max_epochs)
    if t['kind'] == 'evaluate':
        return run_evaluate(S, ctx, root, t['repeat'], t['fold'])
    raise ValueError(t['kind'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('group', choices=list('XABSCDE'))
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
