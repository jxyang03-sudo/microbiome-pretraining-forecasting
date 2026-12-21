"""v2 data (preregistration v2).

Builds, once, from the exported cMD 3.21.8 tables:
  pool    external pretraining pool: every cMD stool sample except HMP_2019_ibdmdb and the held-out HallAB_2017,
          minus samples with composition L1 < 0.01 to any HMP2 or HallAB sample; participants = (study, subject)
          sequences on weeks = (days_from_first_collection - first) / 7, same-day samples averaged, samples without a
          day each a single-visit sequence (P1 only), sequences > 26 visits cut into consecutive chunks re-based to week 0;
          adult flag (modal age_category adult/senior); 10% of subjects held out for pretraining early stopping.
  hmp2    downstream: cMD-processed HMP2 abundances joined to the official IBDMDB metadata by External ID, with the v1
          rules (zero-mass samples dropped; same (week_num, visit_num) averaged; renormalised).
  hallab  independent validation (built here, used only after v2 is final): subjects with conflicting labels dropped.
The build is cached to one .npz plus a JSON report (with SHA-256); training tasks load the cache and verify the SHA.
"""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmarks.hmp2_pretrain_v1.data import Participant

ROOT = Path('/path/to/microbiome-pretraining-forecasting')
CMD = ROOT / 'data/curated_metagenomic_data_20261122/export_v2'
HMP2_META = ROOT / 'data/hmp2_ibdmdb_20261121/hmp2_metadata_2018-08-20.csv'
BUILT = ROOT / 'data/hmp2_extpretrain_v2_20261122'
HMP2_STUDY, HOLDOUT = 'HMP_2019_ibdmdb', 'HallAB_2017'
MAX_VISITS, DEDUP_L1, VAL_FRACTION, VAL_SEED = 26, 0.01, 0.10, 2026112500


# ---------------- reading ----------------
def read_species(path):
    """Species x samples MetaPhlAn percentages -> (species list, sample ids, samples x species array)."""
    with gzip.open(path, 'rt', encoding='utf-8', newline='') as f:
        r = csv.reader(f, delimiter='\t')
        header = next(r)
        species, rows = [], []
        for line in r:
            if not line:
                continue
            species.append(line[0])
            rows.append([float(v) for v in line[1:]])
    return species, header[1:], np.array(rows, float).T.reshape(len(header) - 1, len(species))


def read_cmd_metadata(path):
    with open(path, encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f, delimiter='\t'))


def to_union(species, X, index):
    out = np.zeros((X.shape[0], len(index)))
    out[:, [index[s] for s in species]] = X
    return out


def normalise(X):
    s = X.sum(1, keepdims=True)
    return X / np.where(s > 0, s, 1.0)


# ---------------- sequences ----------------
def group_days(samples):
    """samples: list of (day or None, composition). -> list of sequences [(weeks array, X array)]."""
    timed = [(d, x) for d, x in samples if d is not None]
    seqs = [(np.zeros(1), x[None, :]) for d, x in samples if d is None]
    if timed:
        days = sorted({d for d, _ in timed})
        X = np.stack([np.mean([x for d, x in timed if d == day], 0) for day in days])
        w = (np.array(days, float) - days[0]) / 7.0
        for s in range(0, len(days), MAX_VISITS):
            ws = w[s:s + MAX_VISITS]
            seqs.append((ws - ws[0], normalise(X[s:s + MAX_VISITS])))
    return seqs


def min_l1(A, B, chunk=16):
    """Minimum L1 distance from each row of A to the rows of B (compositions)."""
    out = np.empty(len(A))
    B = B.astype(np.float32)
    for s in range(0, len(A), chunk):
        a = A[s:s + chunk].astype(np.float32)
        out[s:s + chunk] = np.abs(a[:, None, :] - B[None, :, :]).sum(-1).min(1)
    return out


def modal(values):
    vals = [v for v in values if v]
    if not vals:
        return ''
    u, c = np.unique(vals, return_counts=True)
    return str(u[np.argmax(c)])


# ---------------- build ----------------
def build(cmd_dir=CMD, hmp2_meta=HMP2_META):
    cmd_dir = Path(cmd_dir)
    meta = read_cmd_metadata(cmd_dir / 'metadata.tsv')
    mrow = {(r['study_name'], r['sample_id']): r for r in meta}
    tables = {p.name[:-7]: read_species(p) for p in sorted((cmd_dir / 'species').glob('*.tsv.gz'))}
    species = sorted({s for sp, _, _ in tables.values() for s in sp})
    index = {s: j for j, s in enumerate(species)}
    report = {'n_species_union': len(species), 'studies': {}}

    # downstream HMP2 (cMD abundances, official metadata)
    with open(hmp2_meta, newline='', encoding='utf-8', errors='replace') as f:
        mgx = {r['External ID']: r for r in csv.DictReader(f) if r['data_type'] == 'metagenomics'}
    sp, ids, X = tables[HMP2_STUDY]
    Xh = normalise(to_union(sp, X, index))
    recs = {}
    dropped_zero = 0
    for i, sid in enumerate(ids):
        if X[i].sum() <= 0:
            dropped_zero += 1
            continue
        m = mgx[sid]
        recs.setdefault(m['Participant ID'], []).append((float(m['week_num']), m['visit_num'], m['diagnosis'], Xh[i]))
    hmp2 = []
    for pid in sorted(recs):
        dx = {d for _, _, d, _ in recs[pid]}
        if len(dx) != 1:
            raise ValueError('conflicting HMP2 diagnosis')
        groups = {}
        for w, v, _, x in recs[pid]:
            groups.setdefault((w, v), []).append(x)
        keys = sorted(groups)
        hmp2.append(Participant(pid, dx.pop(), [k[0] for k in keys], normalise(np.stack([np.mean(groups[k], 0) for k in keys]))))
    hmp2_rows = Xh[X.sum(1) > 0]
    report['hmp2'] = {'samples': int(len(ids)), 'zero_mass_dropped': dropped_zero, 'participants': len(hmp2),
                      'by_diagnosis': {d: sum(p.diagnosis == d for p in hmp2) for d in ('CD', 'UC', 'nonIBD')}}

    # held-out validation HallAB_2017
    sp, ids, X = tables[HOLDOUT]
    Xv = normalise(to_union(sp, X, index))
    subj = {}
    for i, sid in enumerate(ids):
        r = mrow[(HOLDOUT, sid)]
        if r['body_site'] == 'stool' and X[i].sum() > 0:
            d = r['days_from_first_collection']
            subj.setdefault(r['subject_id'], []).append((float(d) if d else None, r['study_condition'], Xv[i]))
    hallab, conflicting = [], 0
    for s in sorted(subj):
        conds = {c for _, c, _ in subj[s]}
        if len(conds) != 1:
            conflicting += 1
            continue
        seqs = group_days([(d, x) for d, _, x in subj[s]])
        if len(seqs) != 1:
            raise ValueError('HallAB subject without a single timed sequence')
        w, Xs = seqs[0]
        hallab.append(Participant('HallAB|' + s, 'nonIBD' if conds.pop() == 'control' else 'IBD', w, Xs))
    hallab_rows = Xv[X.sum(1) > 0]
    report['hallab'] = {'subjects_dropped_conflicting_label': conflicting, 'participants': len(hallab),
                        'ibd': sum(p.diagnosis == 'IBD' for p in hallab), 'control': sum(p.diagnosis == 'nonIBD' for p in hallab)}

    # external pool
    ref = np.concatenate([hmp2_rows, hallab_rows])
    pool_samples = {}
    n_stool = n_zero = 0
    for study in sorted(tables):
        if study in (HMP2_STUDY, HOLDOUT):
            continue
        sp, ids, X = tables[study]
        Xs = normalise(to_union(sp, X, index))
        kept = 0
        for i, sid in enumerate(ids):
            r = mrow.get((study, sid))
            if r is None or r['body_site'] != 'stool':
                continue
            n_stool += 1
            if X[i].sum() <= 0:
                n_zero += 1
                continue
            d = r['days_from_first_collection']
            pool_samples.setdefault((study, r['subject_id']), []).append((float(d) if d else None, r['age_category'], Xs[i]))
            kept += 1
        report['studies'][study] = kept
    keys = sorted(pool_samples)
    flat = np.stack([x for k in keys for _, _, x in pool_samples[k]])
    dist = min_l1(flat, ref)
    dup = dist < DEDUP_L1
    pos, pool, subj_of = 0, [], []
    adult, val_subject = [], {}
    rng = np.random.default_rng(VAL_SEED)
    perm = rng.permutation(len(keys))
    n_val = int(round(VAL_FRACTION * len(keys)))
    val_keys = {keys[j] for j in perm[:n_val]}
    for k in keys:
        items = pool_samples[k]
        mask = dup[pos:pos + len(items)]
        pos += len(items)
        items = [it for it, m in zip(items, mask) if not m]
        if not items:
            continue
        is_adult = modal([a for _, a, _ in items]) in ('adult', 'senior')
        for c, (w, Xs) in enumerate(group_days([(d, x) for d, _, x in items])):
            pid = '%s|%s|%d' % (k[0], k[1], c)
            pool.append(Participant(pid, 'external', w, Xs))
            subj_of.append('%s|%s' % k)
            adult.append(is_adult)
            val_subject[pid] = k in val_keys
    report['pool'] = {'stool_samples': n_stool, 'zero_mass_dropped': n_zero, 'dedup_removed': int(dup.sum()),
                      'min_l1_to_reference_quantiles_0_.001_.01': [float(q) for q in np.quantile(dist, [0, .001, .01])],
                      'subjects': len({s for s in subj_of}), 'sequences': len(pool),
                      'samples_after_day_merge': int(sum(len(p.weeks) for p in pool)),
                      'sequences_ge2_visits': sum(len(p.weeks) >= 2 for p in pool),
                      'sequences_ge2_visits_span_ge4w': sum(len(p.weeks) >= 2 and p.weeks[-1] - p.weeks[0] >= 4 for p in pool),
                      'adult_sequences': int(sum(adult)), 'val_sequences': int(sum(val_subject.values())),
                      'val_subjects': n_val}
    return {'species': species, 'pool': pool, 'pool_subject': subj_of, 'pool_adult': adult, 'pool_val': val_subject,
            'hmp2': hmp2, 'hallab': hallab, 'report': report}


# ---------------- cache ----------------
def _pack(parts):
    X = np.concatenate([p.X for p in parts]).astype(np.float32)
    w = np.concatenate([p.weeks for p in parts]).astype(np.float64)
    off = np.cumsum([0] + [len(p.weeks) for p in parts])
    return X, w, off, np.array([p.pid for p in parts]), np.array([p.diagnosis for p in parts])


def save(b, out=BUILT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False, mode=0o700)
    arrays = {'species': np.array(b['species']), 'pool_subject': np.array(b['pool_subject']),
              'pool_adult': np.array(b['pool_adult']), 'pool_val': np.array([b['pool_val'][p.pid] for p in b['pool']])}
    for name in ('pool', 'hmp2', 'hallab'):
        X, w, off, pid, dx = _pack(b[name])
        arrays.update({name + '_X': X, name + '_w': w, name + '_off': off, name + '_pid': pid, name + '_dx': dx})
    with open(out / 'built.npz', 'xb') as f:
        np.savez_compressed(f, **arrays)
    rep = dict(b['report'], built_npz_sha256=hashlib.sha256((out / 'built.npz').read_bytes()).hexdigest())
    with open(out / 'build_report.json', 'x', encoding='utf-8') as f:
        json.dump(rep, f, indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o))
    return rep


def load(path=BUILT):
    path = Path(path)
    rep = json.loads((path / 'build_report.json').read_text(encoding='utf-8'))
    raw = (path / 'built.npz').read_bytes()
    if hashlib.sha256(raw).hexdigest() != rep['built_npz_sha256']:
        raise RuntimeError('built.npz does not match build_report.json')
    a = np.load(path / 'built.npz')
    out = {'species': [str(s) for s in a['species']], 'report': rep}
    for name in ('pool', 'hmp2', 'hallab'):
        X, w, off, pid, dx = (a[name + k] for k in ('_X', '_w', '_off', '_pid', '_dx'))
        out[name] = [Participant(str(pid[i]), str(dx[i]), w[off[i]:off[i + 1]], X[off[i]:off[i + 1]].astype(np.float64))
                     for i in range(len(pid))]
    out['pool_subject'] = [str(s) for s in a['pool_subject']]
    out['pool_adult'] = [bool(x) for x in a['pool_adult']]
    out['pool_val'] = {p.pid: bool(v) for p, v in zip(out['pool'], a['pool_val'])}
    return out


if __name__ == '__main__':
    print(json.dumps(save(build()), indent=1, default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
