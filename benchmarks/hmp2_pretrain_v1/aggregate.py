"""Pre-registered aggregation of the full run (preregistration v1, section "Main comparisons and decisions"). Locked before any test
metric was viewed. Runs on the cluster; writes only participant-free summaries to runs/full_v1/aggregate/.

Fixed choices where the preregistration is silent (decided before results, 2026-11-21):
- Forecast fold value = equal-weight mean over the fold's test participants of the per-participant mean squared CLR
  error (secondary: MAE). Delta = pretrained - comparator per outer fold (15 folds); a "win" is delta < 0 (strict).
  Improved <=> mean delta < 0 AND wins >= 12/15. Primary metric for the decision: MSE.
- Classification: per repeat, the 5 folds' participant-level probabilities are pooled (each participant once).
  AUROC: IBD = positive, Mann-Whitney with average ranks for ties. AUPRC: nonIBD = positive, score 1 - p,
  step-wise average precision (sklearn definition).
- Bootstrap: per task x repeat, 2000 resamples of participants with replacement, stratified by label (class sizes
  fixed), seed [2026112400, task index, repeat]; the same resamples serve every comparison of that task x repeat
  (paired). Interval = 2.5th / 97.5th percentiles (numpy linear). "Median lower bound" = median over the 3 repeats
  of the per-repeat 2.5th percentiles. Improved <=> delta AUROC > 0 in all 3 repeats AND median lower bound > -0.02.
- Primary comparisons: label fraction 1.0; P1 - Scratch, P2 - Scratch (all tasks) and P2 - W (forecast). The same
  comparisons at 0.25 / 0.5 form the label-efficiency curve. M2 - M1, model - baselines and model - negative control
  are descriptive only (no decision).
- Across folds / repeats: mean and sample SD (ddof=1).
Refuses to run unless all 15 folds are evaluated and every audit check passed.

  python -B -m benchmarks.hmp2_pretrain_v1.aggregate [--root DIR]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / 'runs' / 'full_v1'
REPEATS, FOLDS = 3, 5
MODELS, FRACTIONS = ('M1', 'M2'), ('0.25', '0.5', '1.0')
CLS_TASKS = ('cls_early', 'cls_all')
FORECAST_PAIRS = (('P1', 'Scratch'), ('P2', 'Scratch'), ('P2', 'W'))
CLS_PAIRS = (('P1', 'Scratch'), ('P2', 'Scratch'))
FORECAST_BASELINES = ('HistoryMean', 'LastObservation')
CLS_BASELINES = ('LR_meanCLR', 'LR_visit_pattern_control')
N_BOOT, MIN_WINS, LOWER_MARGIN = 2000, 12, -0.02


# ---------------- metrics ----------------
def auroc(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        raise ValueError('AUROC needs both classes')
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2.0)[inv]              # average 1-based ranks for ties
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    if y.sum() == 0:
        raise ValueError('AP needs a positive')
    order = np.argsort(-s, kind='mergesort')
    s, y = s[order], y[order]
    thr = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tps = np.cumsum(y)[thr]
    fps = thr + 1 - tps
    precision, recall = tps / (tps + fps), tps / tps[-1]
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def auprc_nonibd(y, p):
    return average_precision(1 - np.asarray(y, float), 1 - np.asarray(p, float))


def mean_sd(x):
    x = np.asarray(x, float)
    return {'mean': float(x.mean()), 'sd': float(x.std(ddof=1)) if len(x) > 1 else None, 'n': int(len(x))}


# ---------------- loading ----------------
def load(root):
    root = Path(root)
    folds, provenance = {}, {}
    for r in range(REPEATS):
        for f in range(FOLDS):
            d = root / ('r%d_f%d' % (r, f))
            a = json.loads((d / 'audit.json').read_text(encoding='utf-8'))
            if not (a.get('test_evaluated') and all(a['checks'].values()) and not a['missing_fits']
                    and all(v == 0 for v in a['isolation'].values())):
                raise SystemExit('fold %s not complete/verified; aggregation refused' % d.name)
            raw = (d / 'private' / 'test_results.json').read_bytes()
            folds[(r, f)] = json.loads(raw)
            provenance[d.name] = {'fold_fingerprint': a['fold_fingerprint'], 'n_features': a['n_features'],
                                  'n_test': a['n_test'], 'test_results_sha256': hashlib.sha256(raw).hexdigest()}
    return folds, provenance


def tag(kind, init, frac):
    return '%s|%s|%s' % (kind, init, frac)


# ---------------- forecast ----------------
def forecast_table(folds):
    tags = sorted({t for res in folds.values() for t in res['forecast']})
    fold_vals = {t: {'mse': [], 'mae': []} for t in tags}
    n_part = []
    for key in sorted(folds):
        fc = folds[key]['forecast']
        pids = set(fc[tags[0]])
        if any(set(fc[t]) != pids for t in tags):
            raise RuntimeError('forecast participant sets differ within fold %s' % (key,))
        n_part.append(len(pids))
        for t in tags:
            v = np.array([fc[t][p] for p in sorted(pids)], float)
            fold_vals[t]['mse'].append(float(v[:, 0].mean()))
            fold_vals[t]['mae'].append(float(v[:, 1].mean()))
    return tags, fold_vals, n_part


def paired_folds(fold_vals, a, b, decide):
    out = {}
    for m in ('mse', 'mae'):
        d = np.array(fold_vals[a][m]) - np.array(fold_vals[b][m])
        rec = mean_sd(d)
        rec.update(wins=int((d < 0).sum()), per_fold=d.tolist(),
                   per_repeat_mean=[float(d[r * FOLDS:(r + 1) * FOLDS].mean()) for r in range(REPEATS)])
        out[m] = rec
    if decide:
        out['improved'] = bool(out['mse']['mean'] < 0 and out['mse']['wins'] >= MIN_WINS)
    return out


def forecast_summary(folds):
    tags, fv, n_part = forecast_table(folds)
    s = {'n_participants_per_fold': n_part,
         'absolute': {t: {m: mean_sd(fv[t][m]) for m in ('mse', 'mae')} for t in tags},
         'pretraining': {}, 'descriptive': {'M2_minus_M1': {}, 'model_minus_baseline': {}}}
    for kind in MODELS:
        for frac in FRACTIONS:
            for a, b in FORECAST_PAIRS:
                s['pretraining']['%s|%s-%s|%s' % (kind, a, b, frac)] = paired_folds(fv, tag(kind, a, frac), tag(kind, b, frac), True)
            for init in ('Scratch', 'P1', 'P2', 'W'):
                for base in FORECAST_BASELINES:
                    s['descriptive']['model_minus_baseline']['%s-%s' % (tag(kind, init, frac), base)] = \
                        paired_folds(fv, tag(kind, init, frac), base, False)
    for frac in FRACTIONS:
        for init in ('Scratch', 'P1', 'P2', 'W'):
            s['descriptive']['M2_minus_M1']['%s|%s' % (init, frac)] = paired_folds(fv, tag('M2', init, frac), tag('M1', init, frac), False)
    return s


# ---------------- classification ----------------
def pooled(folds, task, r):
    """Participant -> (label, {tag: prob}) pooled over the 5 folds of repeat r."""
    preds, labels = {}, {}
    for f in range(FOLDS):
        res = folds[(r, f)]
        tags = sorted(res[task])
        pids = set(res[task][tags[0]])
        if any(set(res[task][t]) != pids for t in tags):
            raise RuntimeError('%s participant sets differ in r%d f%d' % (task, r, f))
        for p in pids:
            if p in preds:
                raise RuntimeError('participant tested twice in repeat %d' % r)
            preds[p] = {t: float(res[task][t][p]) for t in tags}
            labels[p] = int(res['labels'][p])
    order = sorted(preds)
    y = np.array([labels[p] for p in order], float)
    P = {t: np.array([preds[p][t] for p in order]) for t in preds[order[0]]}
    return y, P


def boot_indices(y, seed):
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    return [np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] for _ in range(N_BOOT)]


def delta_rec(y, pa, pb, idx):
    d_roc = auroc(y, pa) - auroc(y, pb)
    d_pr = auprc_nonibd(y, pa) - auprc_nonibd(y, pb)
    br = np.array([auroc(y[i], pa[i]) - auroc(y[i], pb[i]) for i in idx])
    bp = np.array([auprc_nonibd(y[i], pa[i]) - auprc_nonibd(y[i], pb[i]) for i in idx])
    return {'d_auroc': float(d_roc), 'd_auroc_ci95': [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
            'd_auprc_nonibd': float(d_pr), 'd_auprc_ci95': [float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))]}


def cls_summary(folds, task):
    ti = CLS_TASKS.index(task)
    per_rep = [pooled(folds, task, r) for r in range(REPEATS)]
    idx = [boot_indices(y, [2026112400, ti, r]) for r, (y, _) in enumerate(per_rep)]
    tags = sorted(per_rep[0][1])
    s = {'n_participants_per_repeat': [int(len(y)) for y, _ in per_rep],
         'n_ibd_per_repeat': [int(y.sum()) for y, _ in per_rep],
         'absolute': {t: {'auroc': mean_sd([auroc(y, P[t]) for y, P in per_rep]),
                          'auprc_nonibd': mean_sd([auprc_nonibd(y, P[t]) for y, P in per_rep]),
                          'auroc_per_repeat': [auroc(y, P[t]) for y, P in per_rep]} for t in tags},
         'pretraining': {}, 'descriptive': {'M2_minus_M1': {}, 'model_minus_LR_meanCLR': {}, 'model_minus_negative_control': {}}}

    def compare(a, b):
        reps = [delta_rec(y, P[a], P[b], idx[r]) for r, (y, P) in enumerate(per_rep)]
        lows = [x['d_auroc_ci95'][0] for x in reps]
        return {'per_repeat': reps, 'd_auroc': mean_sd([x['d_auroc'] for x in reps]),
                'd_auprc_nonibd': mean_sd([x['d_auprc_nonibd'] for x in reps]),
                'n_repeats_positive': int(sum(x['d_auroc'] > 0 for x in reps)), 'median_lower_bound': float(np.median(lows))}
    for kind in MODELS:
        for frac in FRACTIONS:
            for a, b in CLS_PAIRS:
                rec = compare(tag(kind, a, frac), tag(kind, b, frac))
                rec['improved'] = bool(rec['n_repeats_positive'] == REPEATS and rec['median_lower_bound'] > LOWER_MARGIN)
                s['pretraining']['%s|%s-%s|%s' % (kind, a, b, frac)] = rec
            for init in ('Scratch', 'P1', 'P2'):
                t = tag(kind, init, frac)
                s['descriptive']['model_minus_LR_meanCLR'][t] = compare(t, 'LR_meanCLR')
                s['descriptive']['model_minus_negative_control'][t] = compare(t, 'LR_visit_pattern_control')
    for frac in FRACTIONS:
        for init in ('Scratch', 'P1', 'P2'):
            s['descriptive']['M2_minus_M1']['%s|%s' % (init, frac)] = compare(tag('M2', init, frac), tag('M1', init, frac))
    return s


# ---------------- report ----------------
def markdown(summary):
    L = ['# HMP2 pretraining study: preregistered aggregate results (exploratory)', '',
         'Generated automatically by `aggregate.py`. The decision rules are in the section "Main comparisons and decisions" of the preregistration; the docstring of the script lists the details not specified by the preregistration that were fixed in advance.', '']
    fc = summary['forecast']
    L += ['## Forecasting task (15 paired outer folds; ΔMSE < 0 favors pretraining)', '',
          '| Comparison | Label fraction | Mean ΔMSE ± SD | Folds won | Mean ΔMAE | Decision "improved" |', '|---|---|---|---|---|---|']
    for k, v in fc['pretraining'].items():
        kind, comp, frac = k.split('|')
        L.append('| %s %s | %s | %.4g ± %.3g | %d/15 | %.4g | %s |' % (kind, comp, frac, v['mse']['mean'], v['mse']['sd'],
                                                                   v['mse']['wins'], v['mae']['mean'], 'yes' if v['improved'] else 'no'))
    L += ['', '| Group | Mean MSE ± SD (15 folds) | Mean MAE |', '|---|---|---|']
    for t, v in fc['absolute'].items():
        L.append('| %s | %.4g ± %.3g | %.4g |' % (t, v['mse']['mean'], v['mse']['sd'], v['mae']['mean']))
    for task, name in (('cls_early', 'Early-window classification'), ('cls_all', 'All-observation classification')):
        c = summary[task]
        L += ['', '## %s (5 folds pooled per repeat; n = %s)' % (name, c['n_participants_per_repeat']), '',
              '| Comparison | Label fraction | ΔAUROC per repeat | Repeats with ΔAUROC>0 | Median lower bound | Mean ΔAUPRC(nonIBD) | Decision "improved" |',
              '|---|---|---|---|---|---|---|']
        for k, v in c['pretraining'].items():
            kind, comp, frac = k.split('|')
            L.append('| %s %s | %s | %s | %d/3 | %.3f | %.3f | %s |' % (
                kind, comp, frac, ', '.join('%.3f' % x['d_auroc'] for x in v['per_repeat']), v['n_repeats_positive'],
                v['median_lower_bound'], v['d_auprc_nonibd']['mean'], 'yes' if v['improved'] else 'no'))
        L += ['', '| Group | Mean AUROC ± SD (3 repeats) | Mean AUPRC(nonIBD) |', '|---|---|---|']
        for t, v in c['absolute'].items():
            L.append('| %s | %.3f ± %.3f | %.3f |' % (t, v['auroc']['mean'], v['auroc']['sd'], v['auprc_nonibd']['mean']))
    L += ['', '## Preregistered sensitivity analyses not performed', '']
    L += ['- %s' % x for x in summary['not_implemented']]
    return '\n'.join(L) + '\n'


NOT_IMPLEMENTED = ['Prevalence thresholds of 5% and 25% (10% in the main analysis)',
                   'Early-window classification: one randomly chosen visit per person',
                   'All-observation classification: K = 8; and all participants with K = min(number of visits, 4)']


def aggregate(root):
    root = Path(root)
    folds, provenance = load(root)
    summary = {'forecast': forecast_summary(folds), 'cls_early': cls_summary(folds, 'cls_early'),
               'cls_all': cls_summary(folds, 'cls_all'), 'provenance': provenance,
               'aggregate_py_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'not_implemented': NOT_IMPLEMENTED, 'exploratory': True}
    out = root / 'aggregate'
    out.mkdir(mode=0o700)
    with (out / 'summary.json').open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=1)
    with (out / 'SUMMARY.md').open('x', encoding='utf-8') as f:
        f.write(markdown(summary))
    sums = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir())}
    with (out / 'SHA256SUMS.json').open('x', encoding='utf-8') as f:
        json.dump(sums, f, indent=1)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(DEFAULT_ROOT))
    aggregate(ap.parse_args().root)
    print('aggregate written')


if __name__ == '__main__':
    main()
