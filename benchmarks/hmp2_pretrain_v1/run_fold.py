"""One outer fold (repeat r, fold k): preprocessing, label-free pretraining (M1/M2 x P1/P2), downstream fits
(forecast / cls_early / cls_all x Scratch/P1/P2 [+W for forecast] x label fractions) and, in full mode, test evaluation.

Isolation: preprocessing, pretraining, early stopping and downstream fitting only see outer-train participants;
test participants are encoded and read only in `evaluate`, after every fit of the fold.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import training as T
from .data import load_cohort, outer_split, inner_split, label_subset, Preprocessor, encode, Encoded
from .models import Net, parameter_counts

MODELS, PRETEXTS, TASKS, FRACTIONS = ('M1', 'M2'), ('P1', 'P2'), ('forecast', 'cls_early', 'cls_all'), (0.25, 0.5, 1.0)


def seeds_for(repeat, fold, kind):
    base = 100000 * repeat + 1000 * fold + (0 if kind == 'M1' else 500)
    return {'encoder': base + 1, 'head': base + 2, 'pretext': base + 3, 'base': base}


def digest(state):
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode())
        h.update(state[k].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def one_batch(examples, enc):
    return T.collate(examples, enc)


def pretrain(kind, task, F, seeds, enc, inner_tr, val, max_epochs):
    net = Net(kind, F, seeds)
    params = list(net.encoder.parameters()) + list(net.pretext[task.lower()].parameters())
    vrng = np.random.default_rng([seeds['base'], 7, PRETEXTS.index(task)])
    if task == 'P1':
        build = lambda rng: T.p1_examples(enc, inner_tr, rng)                     # noqa: E731
        vb = one_batch(T.p1_examples(enc, val, vrng), enc)
        loss = lambda n, b: T.p1_loss(n.p1(b), b)                                 # noqa: E731
    else:
        build = lambda rng: T.window_examples(enc, inner_tr, rng)                 # noqa: E731
        vb = one_batch(T.window_examples(enc, val, vrng), enc)
        loss = lambda n, b: T.forecast_loss(n.p2(b), b)                           # noqa: E731
    micro = T.MICRO[kind]
    rec = T.fit(net, params, lambda rng: T.batches(build(rng), enc, rng), loss,
                lambda n: T.chunked_value(loss, n, vb, micro), seeds['base'] + 10 + PRETEXTS.index(task),
                max_epochs=max_epochs, micro=micro)
    return net.encoder_state(), rec


def downstream(kind, task, init, frac, F, seeds, enc, labels, cohort, inner_tr, val, pretrained, repeat, fold, max_epochs):
    ids = label_subset(inner_tr, cohort, frac, repeat, fold)
    net = Net(kind, F, seeds)
    head0 = digest(net.heads.state_dict())
    if init in PRETEXTS:
        net.load_encoder_state(pretrained[(kind, init)])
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


def evaluate(nets, cohort, test, pre, out_private):
    """Test participants are encoded only here, after all fits."""
    enc_te = encode(cohort, test, pre)
    res = {'forecast': {}, 'cls_early': {}, 'cls_all': {}}
    fex = T.forecast_examples(enc_te, test)
    for name, preds in T.baseline_forecasts(fex, enc_te).items():
        res['forecast'][name] = T.forecast_errors(preds, fex, enc_te, pre)
    for key, net in nets.items():
        kind, task, init, frac = key
        tag = '%s|%s|%s' % (kind, init, frac)
        if task == 'forecast':
            res['forecast'][tag] = T.forecast_errors(T.predict_forecast(net, fex, enc_te), fex, enc_te, pre)
        else:
            version = 'early' if task == 'cls_early' else 'all'
            rng = np.random.default_rng(424242)
            ex = T.cls_examples(enc_te, test, version, rng, draws=T.TEST_DRAWS) if version == 'all' else T.cls_examples(enc_te, test, 'early')
            res[task][tag] = T.predict_cls(net, ex, enc_te)
    return res, enc_te


def baselines_cls(cohort, train, test, enc_tr, enc_te):
    out = {}
    for version in ('early', 'all'):
        rng = np.random.default_rng(99)
        tr = [i for i in train if T.cls_examples(enc_tr, [i], version, np.random.default_rng(0))]
        te = [i for i in test if T.cls_examples(enc_te, [i], version, np.random.default_rng(0))]
        y = np.array([cohort[i].label for i in tr])

        def micro(e, i):
            w = e[i].weeks
            idx = np.flatnonzero(w <= 8.0) if version == 'early' else np.arange(len(w))
            return e[i].Z[idx].mean(0)
        xm_tr, xm_te = np.stack([micro(enc_tr, i) for i in tr]), np.stack([micro(enc_te, i) for i in te])
        xp_tr = np.stack([T.pattern_features(cohort[i].weeks, version) for i in tr])
        xp_te = np.stack([T.pattern_features(cohort[i].weeks, version) for i in te])
        out['cls_%s' % version] = {'LR_meanCLR': dict(zip(te, map(float, T.l2_logistic(xm_tr, y, xm_te)))),
                                   'LR_visit_pattern_control': dict(zip(te, map(float, T.l2_logistic(xp_tr, y, xp_te))))}
        del rng
    return out


def run_fold(repeat, fold, out_dir, max_epochs=T.MAX_EPOCHS, do_evaluate=True, log=print):
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '2')))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=False)
    private = out / 'private'
    private.mkdir(mode=0o700)
    t0 = time.perf_counter()
    species, cohort = load_cohort()
    train, test = outer_split(cohort, repeat, fold)
    inner_tr, val = inner_split(train, cohort, repeat, fold)
    pre = Preprocessor().fit([cohort[i] for i in train], species)
    enc = encode(cohort, train, pre)                                   # label-free; test not encoded
    labels = {i: cohort[i].label for i in train}
    F = pre.n_features
    audit = {'repeat': repeat, 'fold': fold, 'n_train': len(train), 'n_test': len(test), 'n_inner_train': len(inner_tr),
             'n_val': len(val), 'n_features': F, 'feature_names': pre.names, 'eps': pre.eps,
             'preprocessor_fit_participants': pre.n_fit_participants,
             'isolation': {'test_in_train': len(set(test) & set(train)), 'test_encoded_before_eval': len(set(test) & set(enc)),
                           'val_in_inner_train': len(set(val) & set(inner_tr))},
             'eligible': {'forecast_train': len(T.forecast_examples(enc, inner_tr)), 'forecast_val': len(T.forecast_examples(enc, val)),
                          'cls_all_inner_train': sum(1 for i in inner_tr if len(enc[i].weeks) >= T.K_ALL)},
             'pretrain': {}, 'downstream': {}, 'parameters': {}}
    pretrained = {}
    for kind in MODELS:
        seeds = seeds_for(repeat, fold, kind)
        audit['parameters'][kind] = parameter_counts(Net(kind, F, seeds))
        for task in PRETEXTS:
            state, rec = pretrain(kind, task, F, seeds, enc, inner_tr, val, max_epochs)
            pretrained[(kind, task)] = state
            audit['pretrain']['%s|%s' % (kind, task)] = {k: v for k, v in rec.items() if k != 'trace'}
            audit['pretrain']['%s|%s' % (kind, task)]['encoder_sha256'] = digest(state)
            log('pretrain %s %s epochs=%d %.1fs' % (kind, task, rec['epochs_run'], rec['seconds']))
    nets = {}
    for kind in MODELS:
        seeds = seeds_for(repeat, fold, kind)
        for task in TASKS:
            inits = ('Scratch', 'P1', 'P2') + (('W',) if task == 'forecast' else ())
            for init in inits:
                for frac in FRACTIONS:
                    net, rec = downstream(kind, task, init, frac, F, seeds, enc, labels, cohort, inner_tr, val, pretrained,
                                          repeat, fold, max_epochs)
                    key = (kind, task, init, frac)
                    nets[key] = net
                    audit['downstream']['%s|%s|%s|%s' % key] = {k: v for k, v in rec.items() if k != 'trace'}
                    buf = io.BytesIO()
                    torch.save(net.state_dict(), buf)
                    (private / ('%s_%s_%s_%s.pt' % key)).write_bytes(buf.getvalue())
                    log('downstream %s %s %s %s epochs=%d %.1fs' % (kind, task, init, frac, rec['epochs_run'], rec['seconds']))
    audit['fit_seconds'] = time.perf_counter() - t0
    if do_evaluate:
        res, enc_te = evaluate(nets, cohort, test, pre, private)
        res.update(baselines_cls(cohort, train, test, enc, enc_te))
        res['labels'] = {i: cohort[i].label for i in test}
        res['diagnosis'] = {i: cohort[i].diagnosis for i in test}
        with (private / 'test_results.json').open('x') as f:
            json.dump(res, f)
    with (out / 'audit.json').open('x') as f:
        json.dump(audit, f, indent=1)
    return audit, pretrained, nets, (cohort, train, test, inner_tr, val, pre, enc)
