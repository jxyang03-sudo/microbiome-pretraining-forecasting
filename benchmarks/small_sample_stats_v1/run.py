import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.hmp2_pretrain_v1 import aggregate as A
from benchmarks.hmp2_extpretrain_v2 import aggregate_v2 as E

from .stats import BOOT, SEED, adjust, corrected, interval, ratio, stratified

MODELS = {'v1': ('M1', 'M2'), 'v1_models': ('M3', 'M4', 'M5', 'M6'),
          'batch2': ('M7', 'M7F', 'M8F'), 'v2': ('M1', 'M2'), 'v2_more': ('M3', 'M6')}


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_output(output, *sources):
    target = output.resolve()
    if output.exists() or any(source.resolve() in (target, *target.parents) for source in sources):
        raise ValueError('output must be a new directory outside the input roots')


def publish(output, summary, markdown, extras=None):
    payloads = {'summary.json': json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                'SUMMARY.md': markdown, **(extras or {})}
    output.mkdir(mode=0o700, parents=True)
    sums = {}
    for name, payload in payloads.items():
        data = payload.encode('utf-8')
        with (output / name).open('xb') as stream:
            stream.write(data)
        sums[name] = hashlib.sha256(data).hexdigest()
    with (output / 'SHA256SUMS.json').open('x', encoding='utf-8') as stream:
        json.dump(sums, stream, indent=2)


def load(root):
    for r in range(3):
        for f in range(5):
            audit = read(root / f'r{r}_f{f}' / 'audit.json')
            if not audit['checks'] or not audit['isolation']:
                raise ValueError('incomplete audit')
    return A.load(root)[0]


def checked_rows(row, task, tags):
    values = {t: row[task][t] for t in tags}
    ids = sorted(next(iter(values.values())))
    if not ids or any(set(v) != set(ids) for v in values.values()):
        raise ValueError(f'{task}: missing or mismatched patient coverage')
    if any(type(row['labels'][p]) is not int or row['labels'][p] not in (0, 1) for p in ids):
        raise ValueError('invalid IBD label')
    a = np.asarray([[values[t][p] for t in tags] for p in ids], dtype=float)
    shape = (len(ids), len(tags), 2) if task == 'forecast' else (len(ids), len(tags))
    if a.shape != shape or not np.isfinite(a).all() or (a < 0).any() or (task != 'forecast' and (a > 1).any()):
        raise ValueError(f'{task}: invalid scores')
    return ids, a


def forecast(folds, tags, n=BOOT):
    fold_delta, boot = [], []
    for (r, f), row in sorted(folds.items()):
        ids, x = checked_rows(row, 'forecast', tags)
        labels = [row.get('diagnosis', {}).get(p, row['labels'][p]) for p in ids]
        idx = stratified(labels, [SEED, 0, r, f], n)
        fold_delta.append(x[:, 0].mean(0) - x[:, 1].mean(0))
        boot.append(np.concatenate((x.mean(0, keepdims=True), x[idx].mean(1)), axis=0))
    values = np.mean(boot, axis=0)
    delta = values[:, 0] - values[:, 1]
    return {name: {'corrected_t': corrected(np.asarray(fold_delta)[:, j]),
                   'bootstrap_ci95': interval(delta[1:, j]),
                   'relative_to_scratch': ratio(delta[:, j], values[:, 2, j]),
                   'improvement_space': ratio(delta[:, j], values[:, 3, j] - values[:, 2, j])}
            for j, name in enumerate(('mse', 'mae'))}


def classification(folds, task, tags, n=BOOT):
    point, boot = [], []
    for r in range(3):
        scores = {}
        for f in range(5):
            row = folds[r, f]
            ids, x = checked_rows(row, task, tags)
            for p, pair in zip(ids, x):
                if p in scores:
                    raise ValueError('participant appears twice in one repeat')
                scores[p] = (row['labels'][p], pair)
        y = np.array([scores[p][0] for p in sorted(scores)])
        x = np.array([scores[p][1] for p in sorted(scores)])
        if set(y) != {0, 1}:
            raise ValueError('AUROC requires both classes in every repeat')
        def effect(idx):
            return A.auroc(y[idx], x[idx, 0]) - A.auroc(y[idx], x[idx, 1])
        point.append(effect(np.arange(len(y))))
        boot.append([effect(i) for i in stratified(y, [SEED, 1 + A.CLS_TASKS.index(task), r], n)])
    d = np.asarray(boot).mean(0)
    mean = float(np.mean(point))
    return {'per_repeat': point, 'mean': mean, 'bootstrap_ci95': interval(d),
            'p_centered_bootstrap': float((1 + np.sum(np.abs(d - mean) >= abs(mean))) / (n + 1))}


def summarize(folds, run, primary_family=None):
    out, p = {}, {}
    for model in MODELS[run]:
        for task in ('forecast', *A.CLS_TASKS):
            pairs = (list(E.pairs_for(task)) if run.startswith('v2') else
                     [('primary' if b == 'Scratch' else 'auxiliary', a, b)
                      for a, b in (A.FORECAST_PAIRS if task == 'forecast' else A.CLS_PAIRS)])
            for frac in A.FRACTIONS:
                for role, a, b in pairs:
                    tags = [A.tag(model, init, frac) for init in (a, b)]
                    key = f'{model}|{task}|{a}-{b}|{frac}'
                    # Space ratio only has a direct interpretation for E/P − Scratch.
                    if task == 'forecast':
                        record = forecast(folds, tags + [A.tag(model, 'Scratch', frac), 'HistoryMean'])
                        for j in ('mse', 'mae'):
                            if b != 'Scratch':
                                record[j]['improvement_space'] = None
                        prob = record['mse']['corrected_t']['p']
                    else:
                        record = classification(folds, task, tags)
                        prob = record['p_centered_bootstrap']
                    out[key] = record
                    is_primary = role == 'primary' if primary_family is None else key in primary_family
                    if frac == '1.0' and is_primary:
                        p[key] = prob
    if primary_family is not None and set(p) != set(primary_family):
        raise ValueError('primary family contains unknown or non-100% comparisons')
    return {'exploratory': True, 'run': run, 'comparisons': out, 'multiplicity': adjust(p)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', choices=MODELS)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--primary-family', type=Path, help='reviewed JSON array of 100% comparison keys')
    a = parser.parse_args()
    check_output(a.output, a.source)
    result = summarize(load(a.source), a.run, read(a.primary_family) if a.primary_family else None)
    lines = ['# Small-sample reanalysis (exploratory)', '', '| Comparison | Difference | 95% interval | ΔMSE MDE | Holm | BH |',
             '|---|---:|---|---:|---:|---:|']
    for key, rec in result['comparisons'].items():
        m = rec.get('mse')
        significant = result['multiplicity'].get(key, {})
        cells = [key.replace('|', r'\|'), str(m['corrected_t']['mean'] if m else rec['mean']),
                 str(m['corrected_t']['ci95'] if m else rec['bootstrap_ci95']),
                 str(m['corrected_t']['mde80']) if m else '—',
                 str(significant.get('holm', '—')) + (' ✓' if significant.get('holm_significant') else ''),
                 str(significant.get('bh', '—')) + (' ✓' if significant.get('bh_significant') else '')]
        lines.append('| ' + ' | '.join(cells) + ' |')
    lines.extend(['', '## Supplementary forecast statistics', '',
                  '| Comparison | Metric | Mean difference | Patient bootstrap 95% interval | Δ/Scratch | Share of possible improvement |',
                  '|---|---|---:|---|---|---|'])
    for key, rec in result['comparisons'].items():
        if 'mse' not in rec:
            continue
        for metric in ('mse', 'mae'):
            row = rec[metric]
            cells = [key.replace('|', r'\|'), metric.upper(), f"{row['corrected_t']['mean']:.5g}",
                     str(row['bootstrap_ci95'])]
            for field in ('relative_to_scratch', 'improvement_space'):
                ratio_rec = row[field]
                cells.append(f"{ratio_rec['value']:.5g} {ratio_rec['ci95_conditional']}" if ratio_rec else '—')
            lines.append('| ' + ' | '.join(cells) + ' |')
    publish(a.output, result, '\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
