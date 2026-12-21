"""Pre-registered aggregation of the v2 full run (preregistration v2,
section "Main comparisons and decisions"). Locked before any v2 test result existed. Runs on the cluster; writes only participant-free
summaries to <root>/aggregate/.

Reuses the locked v1 aggregation functions unchanged (benchmarks/hmp2_pretrain_v1/aggregate.py): loading with the
complete/verified refusal, per-participant CLR MSE/MAE fold values, paired fold deltas, per-repeat pooling, AUROC /
AUPRC(nonIBD), stratified paired bootstrap and the decision constants. Hence:
- Forecast: fold value = equal-weight mean over test participants of per-participant CLR MSE (secondary MAE);
  delta per outer fold (15); win = delta < 0; improved <=> mean delta < 0 AND wins >= 12/15.
- Classification: per repeat pool the 5 folds; 2000 stratified paired bootstrap resamples per task x repeat with the
  v1 seed [2026112400, task index, repeat], shared by every comparison of that task x repeat; improved <=> delta AUROC
  > 0 in all 3 repeats AND median of the per-repeat 2.5th percentiles > -0.02.
Comparisons (every model M1/M2 x task x label fraction; the decision rule is evaluated for each):
  primary       E-all-P1, E-all-P2, E-adult-P1, E-adult-P2 - Scratch   (decision at label fraction 1.0)
  added_value   E-all-Pk - I-Pk, E-adult-Pk - I-Pk
  data_control  E-all-P2 - W, E-adult-P2 - W                            (forecast only)
  init_control  E-all-P1 - E-shuf-P1
  incohort      I-P1 - Scratch, I-P2 - Scratch, I-P2 - W (forecast)     (v1 replication on the v2 data, auxiliary)
  auxiliary     E-all-Pk - E-adult-Pk, E-shuf-P1 - Scratch
  "Learned transferable knowledge" <=> improved(E-all-P1 - Scratch) AND improved(E-all-P1 - E-shuf-P1).
  Focus hypothesis (stated in advance): M2, cls_all, E-all-P1 - Scratch and E-all-P2 - Scratch at 1.0.
  Fractions 0.25 / 0.5 give the label-efficiency curve. Everything is exploratory.
Descriptive only (no decision): M2 - M1 per init and fraction; model - History Mean / Last Observation (forecast);
model - LR_meanCLR and model - visit-pattern negative control (classification); v2 Scratch vs v1 Scratch (the data
version and feature space differ: forecast CLR MSE is on a different feature space and is reported side by side
without a delta; classification deltas use the v2 bootstrap resamples only when every fold has the same test
participants and labels in both runs).

  python -B -m benchmarks.hmp2_extpretrain_v2.aggregate_v2 [--root DIR] [--v1-root DIR]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.hmp2_pretrain_v1 import aggregate as A1

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE / 'runs' / 'full_v2'
V1_ROOT = HERE.parent / 'hmp2_pretrain_v1' / 'runs' / 'full_v1'
MODELS, REPEATS, FOLDS, FRACTIONS = ('M1', 'M2'), A1.REPEATS, A1.FOLDS, A1.FRACTIONS
EXT_INITS = ('E-all-P1', 'E-all-P2', 'E-adult-P1', 'E-adult-P2', 'E-shuf-P1')
CLS_INITS = ('Scratch', 'I-P1', 'I-P2') + EXT_INITS
FORECAST_INITS = ('Scratch', 'W', 'I-P1', 'I-P2') + EXT_INITS
ROLES = (
    ('primary', (('E-all-P1', 'Scratch'), ('E-all-P2', 'Scratch'), ('E-adult-P1', 'Scratch'), ('E-adult-P2', 'Scratch'))),
    ('added_value', (('E-all-P1', 'I-P1'), ('E-all-P2', 'I-P2'), ('E-adult-P1', 'I-P1'), ('E-adult-P2', 'I-P2'))),
    ('data_control', (('E-all-P2', 'W'), ('E-adult-P2', 'W'))),
    ('init_control', (('E-all-P1', 'E-shuf-P1'),)),
    ('incohort', (('I-P1', 'Scratch'), ('I-P2', 'Scratch'), ('I-P2', 'W'))),
    ('auxiliary', (('E-all-P1', 'E-adult-P1'), ('E-all-P2', 'E-adult-P2'), ('E-shuf-P1', 'Scratch'))),
)
ROLE_NAMES = {'primary': 'Primary: external pretraining − Scratch', 'added_value': 'Added value of external data: external − in-cohort (same task)',
              'data_control': 'Data-amount control for forecasting: external P2 − W', 'init_control': 'Initialization control: E-all-P1 − E-shuf-P1',
              'incohort': 'In-cohort pretraining (replication of v1, auxiliary)', 'auxiliary': 'Auxiliary: E-all − E-adult, E-shuf − Scratch'}
FOCUS = [('cls_all', 'M2|E-all-P1-Scratch|1.0'), ('cls_all', 'M2|E-all-P2-Scratch|1.0')]
NOT_IMPLEMENTED = ['Sensitivity analyses deferred from v1 (prevalence thresholds 5% / 25%, one early-window visit per person, K = 8, etc.): not part of this preregistration',
                   'HallAB_2017 independent validation: run once separately after this aggregation']


def pairs_for(task):
    for role, pairs in ROLES:
        for a, b in pairs:
            if 'W' in (a, b) and task != 'forecast':
                continue
            yield role, a, b


def key(kind, a, b, frac):
    return '%s|%s-%s|%s' % (kind, a, b, frac)


def check_tags(folds):
    """Refuse if any expected model / baseline tag is missing in any fold; return extra tags (reported, not used)."""
    extra = set()
    for k, res in folds.items():
        for task, inits in (('forecast', FORECAST_INITS), ('cls_early', CLS_INITS), ('cls_all', CLS_INITS)):
            need = {A1.tag(m, i, f) for m in MODELS for i in inits for f in FRACTIONS}
            need |= set(A1.FORECAST_BASELINES if task == 'forecast' else A1.CLS_BASELINES)
            if need - set(res[task]):
                raise SystemExit('fold %s %s: missing tags %s' % (k, task, sorted(need - set(res[task]))[:5]))
            extra |= {'%s:%s' % (task, t) for t in set(res[task]) - need}
    return sorted(extra)


# ---------------- forecast ----------------
def forecast_summary(folds):
    tags, fv, n_part = A1.forecast_table(folds)
    s = {'n_participants_per_fold': n_part,
         'absolute': {t: {m: A1.mean_sd(fv[t][m]) for m in ('mse', 'mae')} for t in tags},
         'pretraining': {}, 'learned_knowledge': {},
         'descriptive': {'M2_minus_M1': {}, 'model_minus_baseline': {}}}
    for kind in MODELS:
        for frac in FRACTIONS:
            for role, a, b in pairs_for('forecast'):
                rec = A1.paired_folds(fv, A1.tag(kind, a, frac), A1.tag(kind, b, frac), True)
                rec['role'] = role
                s['pretraining'][key(kind, a, b, frac)] = rec
            s['learned_knowledge']['%s|%s' % (kind, frac)] = bool(
                s['pretraining'][key(kind, 'E-all-P1', 'Scratch', frac)]['improved']
                and s['pretraining'][key(kind, 'E-all-P1', 'E-shuf-P1', frac)]['improved'])
            for init in FORECAST_INITS:
                for base in A1.FORECAST_BASELINES:
                    s['descriptive']['model_minus_baseline']['%s-%s' % (A1.tag(kind, init, frac), base)] = \
                        A1.paired_folds(fv, A1.tag(kind, init, frac), base, False)
    for frac in FRACTIONS:
        for init in FORECAST_INITS:
            s['descriptive']['M2_minus_M1']['%s|%s' % (init, frac)] = \
                A1.paired_folds(fv, A1.tag('M2', init, frac), A1.tag('M1', init, frac), False)
    return s


# ---------------- classification ----------------
def compare_fn(per_rep, idx):
    def compare(a, b, pa=None, pb=None):
        reps = []
        for r, (y, P) in enumerate(per_rep):
            reps.append(A1.delta_rec(y, (pa[r] if pa else P)[a], (pb[r] if pb else P)[b], idx[r]))
        return {'per_repeat': reps, 'd_auroc': A1.mean_sd([x['d_auroc'] for x in reps]),
                'd_auprc_nonibd': A1.mean_sd([x['d_auprc_nonibd'] for x in reps]),
                'n_repeats_positive': int(sum(x['d_auroc'] > 0 for x in reps)),
                'median_lower_bound': float(np.median([x['d_auroc_ci95'][0] for x in reps]))}
    return compare


def cls_summary(folds, task):
    ti = A1.CLS_TASKS.index(task)
    per_rep = [A1.pooled(folds, task, r) for r in range(REPEATS)]
    idx = [A1.boot_indices(y, [2026112400, ti, r]) for r, (y, _) in enumerate(per_rep)]
    tags = sorted(per_rep[0][1])
    compare = compare_fn(per_rep, idx)
    s = {'n_participants_per_repeat': [int(len(y)) for y, _ in per_rep],
         'n_ibd_per_repeat': [int(y.sum()) for y, _ in per_rep],
         'absolute': {t: {'auroc': A1.mean_sd([A1.auroc(y, P[t]) for y, P in per_rep]),
                          'auprc_nonibd': A1.mean_sd([A1.auprc_nonibd(y, P[t]) for y, P in per_rep]),
                          'auroc_per_repeat': [A1.auroc(y, P[t]) for y, P in per_rep]} for t in tags},
         'pretraining': {}, 'learned_knowledge': {},
         'descriptive': {'M2_minus_M1': {}, 'model_minus_LR_meanCLR': {}, 'model_minus_negative_control': {}}}
    for kind in MODELS:
        for frac in FRACTIONS:
            for role, a, b in pairs_for(task):
                rec = compare(A1.tag(kind, a, frac), A1.tag(kind, b, frac))
                rec['improved'] = bool(rec['n_repeats_positive'] == REPEATS and rec['median_lower_bound'] > A1.LOWER_MARGIN)
                rec['role'] = role
                s['pretraining'][key(kind, a, b, frac)] = rec
            s['learned_knowledge']['%s|%s' % (kind, frac)] = bool(
                s['pretraining'][key(kind, 'E-all-P1', 'Scratch', frac)]['improved']
                and s['pretraining'][key(kind, 'E-all-P1', 'E-shuf-P1', frac)]['improved'])
            for init in CLS_INITS:
                t = A1.tag(kind, init, frac)
                s['descriptive']['model_minus_LR_meanCLR'][t] = compare(t, 'LR_meanCLR')
                s['descriptive']['model_minus_negative_control'][t] = compare(t, 'LR_visit_pattern_control')
    for frac in FRACTIONS:
        for init in CLS_INITS:
            s['descriptive']['M2_minus_M1']['%s|%s' % (init, frac)] = compare(A1.tag('M2', init, frac), A1.tag('M1', init, frac))
    return s, per_rep, idx


# ---------------- v2 vs v1 Scratch (descriptive) ----------------
def version_check(f2, v1_root, cls_ctx):
    v1_root = Path(v1_root)
    if not (v1_root / 'r0_f0' / 'audit.json').exists():
        return {'available': False}
    f1, prov1 = A1.load(v1_root)
    out = {'available': True, 'v1_provenance': prov1, 'forecast': {}, 'note':
           'v1 and v2 differ in data version and feature space; forecast CLR MSE values are on different feature spaces and are shown side by side, not subtracted.'}
    _, fv1, n1 = A1.forecast_table(f1)
    _, fv2, n2 = A1.forecast_table(f2)
    out['forecast']['n_participants_per_fold'] = {'v1': n1, 'v2': n2}
    for t in [A1.tag(m, 'Scratch', fr) for m in MODELS for fr in FRACTIONS] + list(A1.FORECAST_BASELINES):
        out['forecast'][t] = {'v1': {m: A1.mean_sd(fv1[t][m]) for m in ('mse', 'mae')},
                              'v2': {m: A1.mean_sd(fv2[t][m]) for m in ('mse', 'mae')}}
    for task in A1.CLS_TASKS:
        per_rep2, idx = cls_ctx[task]
        same = all(f1[k]['labels'] == f2[k]['labels'] and
                   set(next(iter(f1[k][task].values()))) == set(next(iter(f2[k][task].values()))) for k in f2)
        per_rep1 = [A1.pooled(f1, task, r) for r in range(REPEATS)]
        rec = {'same_test_participants_and_labels': bool(same)}
        for m in MODELS:
            for fr in FRACTIONS:
                t = A1.tag(m, 'Scratch', fr)
                r = {'v1_auroc': A1.mean_sd([A1.auroc(y, P[t]) for y, P in per_rep1]),
                     'v2_auroc': A1.mean_sd([A1.auroc(y, P[t]) for y, P in per_rep2])}
                if same:
                    if any(not np.array_equal(a[0], b[0]) for a, b in zip(per_rep1, per_rep2)):
                        raise RuntimeError('pooled label order differs although fold labels agree')
                    r['v2_minus_v1'] = compare_fn(per_rep2, idx)(t, t, pa=[P for _, P in per_rep2], pb=[P for _, P in per_rep1])
                rec[t] = r
        out[task] = rec
    return out


# ---------------- report ----------------
def yes(b):
    return 'yes' if b else 'no'


def markdown(summary):
    L = ['# HMP2 external pretraining v2: preregistered aggregate results (exploratory)', '',
         'Generated automatically by `aggregate_v2.py`. The decision rules are those of v1 (the locked v1 aggregation functions are reused); the groups of comparisons are listed in the docstring of the script and in the'
         'section "Main comparisons and decisions" of the preregistration. There are many comparisons, and all results are interpreted as exploratory.', '']
    fc = summary['forecast']
    L += ['## Focus hypothesis stated in advance (M2, all-observation classification, 100% labels)', '',
          '| Comparison | ΔAUROC per repeat | Repeats with ΔAUROC>0 | Median lower bound | Decision "improved" |', '|---|---|---|---|---|']
    for task, k in FOCUS:
        v = summary[task]['pretraining'][k]
        L.append('| %s | %s | %d/3 | %.3f | %s |' % (k, ', '.join('%.3f' % x['d_auroc'] for x in v['per_repeat']),
                                                   v['n_repeats_positive'], v['median_lower_bound'], yes(v['improved'])))
    L += ['', '## "Learned transferable microbiome knowledge" (E-all-P1 − Scratch and E-all-P1 − E-shuf-P1 both improved)', '',
          '| Model | Label fraction | Forecasting | Early-window classification | All-observation classification |', '|---|---|---|---|---|']
    for m in MODELS:
        for fr in FRACTIONS:
            k = '%s|%s' % (m, fr)
            L.append('| %s | %s | %s | %s | %s |' % (m, fr, yes(fc['learned_knowledge'][k]), yes(summary['cls_early']['learned_knowledge'][k]),
                                                    yes(summary['cls_all']['learned_knowledge'][k])))
    for role, _ in ROLES:
        L += ['', '## %s' % ROLE_NAMES[role], '', '### Forecasting (15 paired folds; ΔMSE < 0 favors the first group)', '',
              '| Model | Comparison | Label fraction | Mean ΔMSE ± SD | Folds won | Mean ΔMAE | Decision "improved" |', '|---|---|---|---|---|---|---|']
        for k, v in fc['pretraining'].items():
            if v['role'] == role:
                m, comp, fr = k.split('|')
                L.append('| %s | %s | %s | %.4g ± %.3g | %d/15 | %.4g | %s |' % (m, comp, fr, v['mse']['mean'], v['mse']['sd'],
                                                                          v['mse']['wins'], v['mae']['mean'], yes(v['improved'])))
        for task, name in (('cls_early', 'Early-window classification'), ('cls_all', 'All-observation classification')):
            rows = [(k, v) for k, v in summary[task]['pretraining'].items() if v['role'] == role]
            L += ['', '### %s (5 folds pooled per repeat)' % name, '',
                  '| Model | Comparison | Label fraction | ΔAUROC per repeat | Repeats with ΔAUROC>0 | Median lower bound | Mean ΔAUPRC(nonIBD) | Decision "improved" |',
                  '|---|---|---|---|---|---|---|---|']
            for k, v in rows:
                m, comp, fr = k.split('|')
                L.append('| %s | %s | %s | %s | %d/3 | %.3f | %.3f | %s |' % (
                    m, comp, fr, ', '.join('%.3f' % x['d_auroc'] for x in v['per_repeat']), v['n_repeats_positive'],
                    v['median_lower_bound'], v['d_auprc_nonibd']['mean'], yes(v['improved'])))
    L += ['', '## Absolute values by group', '', '### Forecasting (mean over 15 folds, CLR MSE)', '', '| Group | MSE ± SD | MAE |', '|---|---|---|']
    for t, v in fc['absolute'].items():
        L.append('| %s | %.4g ± %.3g | %.4g |' % (t, v['mse']['mean'], v['mse']['sd'], v['mae']['mean']))
    for task, name in (('cls_early', 'Early-window classification'), ('cls_all', 'All-observation classification')):
        c = summary[task]
        L += ['', '### %s (n = %s)' % (name, c['n_participants_per_repeat']), '',
              '| Group | Mean AUROC ± SD (3 repeats) | Mean AUPRC(nonIBD) |', '|---|---|---|']
        for t, v in c['absolute'].items():
            L.append('| %s | %.3f ± %.3f | %.3f |' % (t, v['auroc']['mean'], v['auroc']['sd'], v['auprc_nonibd']['mean']))
    vc = summary['v1_vs_v2_scratch']
    L += ['', '## Scratch in v2 and v1 (descriptive)', '']
    if not vc['available']:
        L.append('v1 results are not available.')
    else:
        L += [vc['note'], '', '| Group | v1 MSE | v2 MSE |', '|---|---|---|']
        for t, v in vc['forecast'].items():
            if t != 'n_participants_per_fold':
                L.append('| %s | %.4g | %.4g |' % (t, v['v1']['mse']['mean'], v['v2']['mse']['mean']))
        for task in A1.CLS_TASKS:
            L += ['', '%s: same test participants and labels in both runs = %s' % (task, yes(vc[task]['same_test_participants_and_labels'])), '',
                  '| Group | v1 AUROC | v2 AUROC | v2 − v1 per repeat |', '|---|---|---|---|']
            for t, v in vc[task].items():
                if t == 'same_test_participants_and_labels':
                    continue
                d = ', '.join('%.3f' % x['d_auroc'] for x in v['v2_minus_v1']['per_repeat']) if 'v2_minus_v1' in v else '—'
                L.append('| %s | %.3f | %.3f | %s |' % (t, v['v1_auroc']['mean'], v['v2_auroc']['mean'], d))
    L += ['', '## Not part of this aggregation', ''] + ['- %s' % x for x in summary['not_implemented']]
    return '\n'.join(L) + '\n'


def aggregate(root, v1_root=V1_ROOT):
    root = Path(root)
    folds, provenance = A1.load(root)
    extra_tags = check_tags(folds)
    fc = forecast_summary(folds)
    ce, pe, ie = cls_summary(folds, 'cls_early')
    ca, pa, ia = cls_summary(folds, 'cls_all')
    summary = {'forecast': fc, 'cls_early': ce, 'cls_all': ca,
               'v1_vs_v2_scratch': version_check(folds, v1_root, {'cls_early': (pe, ie), 'cls_all': (pa, ia)}),
               'extra_tags_not_used': extra_tags, 'provenance': provenance, 'aggregate_v2_py_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'v1_aggregate_py_sha256': hashlib.sha256(Path(A1.__file__).read_bytes()).hexdigest(),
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
    ap.add_argument('--v1-root', default=str(V1_ROOT))
    a = ap.parse_args()
    aggregate(a.root, a.v1_root)
    print('aggregate written')


if __name__ == '__main__':
    main()
