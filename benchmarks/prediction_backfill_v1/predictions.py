"""Original v1 evaluation draws, with patient-level prediction retention."""

import numpy as np

from benchmarks.hmp2_pretrain_v1 import aggregate as A, training as T
from benchmarks.hmp2_pretrain_v1.data import encode


def softmax(clr):
    exponent = np.exp(clr - np.max(clr, axis=-1, keepdims=True))
    return exponent / exponent.sum(axis=-1, keepdims=True)


def metrics(prediction, target):
    err = prediction - target
    centered = err - err.mean(axis=-1, keepdims=True)
    return {'clr_mse': float((err ** 2).mean()), 'clr_mae': float(np.abs(err).mean()),
            'relative_mse': float(((softmax(prediction) - softmax(target)) ** 2).mean()),
            'aitchison': float(np.linalg.norm(centered, axis=-1).mean())}


def collect(nets, cohort, test, pre):
    enc = encode(cohort, test, pre)
    examples = T.forecast_examples(enc, test)
    subsets = {'cls_early': T.cls_examples(enc, test, 'early'),
               'cls_all': T.cls_examples(enc, test, 'all', np.random.default_rng(424242), T.TEST_DRAWS)}
    predictions = {'forecast': {}, 'cls_early': {}, 'cls_all': {},
                   'features': list(pre.names),
                   'labels': {pid: cohort[pid].label for pid in test}}
    errors = {task: {} for task in ('forecast', *subsets)}

    def forecast(tag, rows):
        by_pid, by_error = {}, {}
        for ex, row in zip(examples, rows, strict=True):
            pid, idx = ex['pid'], ex['query']
            clr = pre.to_clr(row)
            result = metrics(clr, pre.to_clr(enc[pid].Z[idx]))
            if not all(np.isfinite(v) for v in result.values()):
                raise ValueError('nonfinite forecast metrics')
            by_pid[pid] = {'weeks': enc[pid].weeks[idx].tolist(), 'clr': clr.tolist(),
                           'relative_mse': result['relative_mse'], 'aitchison': result['aitchison']}
            by_error[pid] = [result['clr_mse'], result['clr_mae']]
        predictions['forecast'][tag], errors['forecast'][tag] = by_pid, by_error

    for tag, rows in T.baseline_forecasts(examples, enc).items():
        forecast(tag, rows)
    for (model, task, init, fraction), net in nets:
        tag = A.tag(model, init, fraction)
        if task == 'forecast':
            forecast(tag, T.predict_forecast(net, examples, enc))
        else:
            scores = T.predict_cls(net, subsets[task], enc)
            if any(not 0 <= p <= 1 for p in scores.values()):
                raise ValueError('invalid classification probability')
            predictions[task][tag] = errors[task][tag] = scores
    return predictions, errors, enc


def verify(original, labels, replay, atol=1e-6):
    if original['labels'] != labels:
        raise ValueError('test labels mismatch')
    for task, tags in replay.items():
        for tag, actual in tags.items():
            expected = original[task][tag]
            if set(expected) != set(actual):
                raise ValueError(f'participant coverage mismatch: {task} {tag}')
            ids = sorted(actual)
            a, b = [actual[pid] for pid in ids], [expected[pid] for pid in ids]
            if np.shape(a) != np.shape(b) or not np.allclose(a, b, rtol=0, atol=atol):
                raise ValueError(f'per-participant mismatch: {task} {tag}')
            if task != 'forecast':
                y = [labels[pid] for pid in ids]
                if set(y) == {0, 1} and abs(A.auroc(y, a) - A.auroc(y, b)) > atol:
                    raise ValueError(f'AUROC mismatch: {task} {tag}')
