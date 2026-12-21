"""Example builders, batching, losses, the shared fit loop, evaluation and the numpy/torch baselines."""
import copy
import time

import numpy as np
import torch
from torch import nn

from .data import LANDMARK

LR, WD, BATCH, MAX_EPOCHS, PATIENCE, CLIP = 1e-3, 1e-4, 16, 300, 10, 1.0
P1_CELL_FRACTION, P2_MIN_GAP, K_ALL, TEST_DRAWS, VAL_DRAWS = 0.15, 4.0, 4, 20, 5


# ---------------- examples (lists of dicts holding indices into an Encoded participant) ----------------
def forecast_examples(enc, ids):
    out = []
    for i in ids:
        w = enc[i].weeks
        h, f = np.flatnonzero(w <= LANDMARK), np.flatnonzero(w > LANDMARK)
        if len(h) and len(f):
            out.append({'pid': i, 'inp': h, 'query': f})
    return out


def window_example(e, rng):
    """P2/W window: random later target with an earlier cut at least P2_MIN_GAP weeks before it."""
    w = e.weeks
    targets = [j for j in range(len(w)) if (w[:j + 1] <= w[j] - P2_MIN_GAP).any()]
    if not targets:
        return None
    j = int(rng.choice(targets))
    cuts = np.flatnonzero(w <= w[j] - P2_MIN_GAP)
    c = int(rng.choice(cuts))
    return {'pid': e.pid, 'inp': np.arange(c + 1), 'query': np.array([j])}


def window_examples(enc, ids, rng):
    out = [window_example(enc[i], rng) for i in ids]
    return [x for x in out if x is not None]


def p1_examples(enc, ids, rng):
    out = []
    for i in ids:
        n, F = enc[i].Z.shape
        tmask = np.zeros((n, F), bool)
        if n >= 2:
            tmask[int(rng.integers(n))] = True
        rest = np.argwhere(~tmask)
        k = max(1, int(round(P1_CELL_FRACTION * len(rest))))
        pick = rest[rng.choice(len(rest), size=k, replace=False)]
        tmask[pick[:, 0], pick[:, 1]] = True
        out.append({'pid': i, 'inp': np.arange(n), 'target_mask': tmask})
    return out


def cls_examples(enc, ids, version, rng=None, draws=1):
    out = []
    for i in ids:
        w = enc[i].weeks
        if version == 'early':
            idx = np.flatnonzero(w <= LANDMARK)
            if len(idx):
                out.append({'pid': i, 'inp': idx})
        else:
            if len(w) >= K_ALL:
                for _ in range(draws):
                    out.append({'pid': i, 'inp': np.sort(rng.choice(len(w), size=K_ALL, replace=False))})
    return out


# ---------------- batching ----------------
def collate(examples, enc):
    B = len(examples)
    F = enc[examples[0]['pid']].Z.shape[1]
    V = max(len(e['inp']) for e in examples)
    b = {'values': torch.zeros(B, V, F), 'cell_mask': torch.zeros(B, V, F), 'visit_mask': torch.zeros(B, V, dtype=torch.bool),
         'times': torch.zeros(B, V), 'pids': [e['pid'] for e in examples]}
    has_q = 'query' in examples[0]
    has_t = 'target_mask' in examples[0]
    if has_q:
        Q = max(len(e['query']) for e in examples)
        b.update(q_times=torch.zeros(B, Q), q_mask=torch.zeros(B, Q, dtype=torch.bool), targets=torch.zeros(B, Q, F))
    if has_t:
        b.update(target_mask=torch.zeros(B, V, F), targets=torch.zeros(B, V, F))
    for k, e in enumerate(examples):
        p, idx = enc[e['pid']], e['inp']
        n = len(idx)
        z = torch.from_numpy(p.Z[idx])
        vis = torch.ones(n, F)
        if has_t:
            t = torch.from_numpy(e['target_mask'][idx].astype(np.float32))
            b['target_mask'][k, :n], b['targets'][k, :n] = t, z
            vis = vis - t
        b['values'][k, :n] = z * vis
        b['cell_mask'][k, :n] = vis
        b['visit_mask'][k, :n] = True
        b['times'][k, :n] = torch.from_numpy(p.weeks[idx].astype(np.float32))
        if has_q:
            q = e['query']
            b['q_times'][k, :len(q)] = torch.from_numpy(p.weeks[q].astype(np.float32))
            b['q_mask'][k, :len(q)] = True
            b['targets'][k, :len(q)] = torch.from_numpy(p.Z[q])
    return b


def batches(examples, enc, rng, size=BATCH):
    order = rng.permutation(len(examples))
    return [collate([examples[j] for j in order[s:s + size]], enc) for s in range(0, len(order), size)]


# ---------------- losses (participant-equal) ----------------
def forecast_loss(pred, b):
    m = b['q_mask'].float().unsqueeze(-1)
    se = ((pred - b['targets']) ** 2 * m).sum((1, 2)) / (m.sum((1, 2)) * pred.shape[-1])
    return se.mean()


def p1_loss(pred, b):
    m = b['target_mask']
    return (((pred - b['targets']) ** 2 * m).sum((1, 2)) / m.sum((1, 2)).clamp(min=1)).mean()


def cls_loss(logit, labels, pos_weight):
    return nn.functional.binary_cross_entropy_with_logits(logit, labels, pos_weight=pos_weight)


# ---------------- micro-batching (memory only; losses are participant means, so weighting is exact) ----------------
MICRO = {'M1': 16, 'M2': 2}


def chunk(b, idx):
    """Rows `idx` of a batch, trimmed to the chunk's own maximum visit/query length (padding invariant)."""
    idx = list(idx)
    nv = max(1, int(b['visit_mask'][idx].sum(1).max()))
    out = {'pids': [b['pids'][i] for i in idx]}
    for k in ('values', 'cell_mask', 'visit_mask', 'times', 'target_mask'):
        if k in b:
            out[k] = b[k][idx, :nv]
    if 'q_mask' in b:
        nq = max(1, int(b['q_mask'][idx].sum(1).max()))
        for k in ('q_times', 'q_mask'):
            out[k] = b[k][idx, :nq]
        out['targets'] = b['targets'][idx, :nq]
    elif 'targets' in b:
        out['targets'] = b['targets'][idx, :nv]
    return out


def chunks(b, size):
    n = len(b['pids'])
    return [(chunk(b, range(s, min(s + size, n))), min(s + size, n) - s) for s in range(0, n, size)]


def chunked_value(loss_fn, net, b, size):
    n = len(b['pids'])
    return sum(float(loss_fn(net, c)) * m for c, m in chunks(b, size)) / n


# ---------------- shared fit loop ----------------
def fit(net, params, train_batches, loss_fn, val_fn, seed, max_epochs=MAX_EPOCHS, patience=PATIENCE, micro=BATCH):
    """AdamW, clip 1, early stopping on val_fn (strict <, patience), best-epoch weights restored.
    Each optimisation batch is processed in micro-chunks with size-weighted gradient accumulation."""
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    best, best_epoch, best_state, since, trace = np.inf, 0, None, 0, []
    t0 = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        torch.manual_seed(int(seed) * 1000 + epoch)
        net.train()
        losses = []
        for b in train_batches(np.random.default_rng([int(seed), epoch])):
            opt.zero_grad(set_to_none=True)
            n = len(b['pids'])
            total = 0.0
            for c, m in chunks(b, micro):
                loss = loss_fn(net, c) * (m / n)
                if not torch.isfinite(loss):
                    raise FloatingPointError('nonfinite training loss')
                loss.backward()
                total += float(loss.detach())
            nn.utils.clip_grad_norm_(params, CLIP, error_if_nonfinite=True)
            opt.step()
            losses.append(total)
        net.eval()
        with torch.no_grad():
            v = float(val_fn(net))
        if not np.isfinite(v):
            raise FloatingPointError('nonfinite validation loss')
        trace.append({'epoch': epoch, 'train': float(np.mean(losses)), 'val': v})
        if v < best:
            best, best_epoch, since, best_state = v, epoch, 0, copy.deepcopy(net.state_dict())
        else:
            since += 1
            if since >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    return {'best_epoch': best_epoch, 'best_val': best, 'epochs_run': len(trace), 'seconds': time.perf_counter() - t0,
            'trace': trace}


# ---------------- prediction ----------------
@torch.no_grad()
def predict_forecast(net, examples, enc):
    net.eval()
    return [net.forecast(collate([e], enc))[0, :len(e['query'])].numpy() for e in examples]   # one participant per call


@torch.no_grad()
def predict_cls(net, examples, enc):
    net.eval()
    out = {}
    for e in examples:
        out.setdefault(e['pid'], []).append(float(torch.sigmoid(net.classify(collate([e], enc)))[0]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def forecast_errors(pred_z, examples, enc, pre):
    """Per participant: mean over target visits and features of squared / absolute CLR error."""
    rows = {}
    for p, e in zip(pred_z, examples):
        y = pre.to_clr(enc[e['pid']].Z[e['query']])
        yhat = pre.to_clr(p)
        rows[e['pid']] = (float(((yhat - y) ** 2).mean()), float(np.abs(yhat - y).mean()))
    return rows


def baseline_forecasts(examples, enc):
    hm = [np.repeat(enc[e['pid']].Z[e['inp']].mean(0, keepdims=True), len(e['query']), 0) for e in examples]
    lo = [np.repeat(enc[e['pid']].Z[e['inp']][-1:], len(e['query']), 0) for e in examples]
    return {'HistoryMean': hm, 'LastObservation': lo}


# ---------------- L2 logistic regression (sklearn-style objective, C=1, balanced) ----------------
def l2_logistic(x_tr, y_tr, x_te, C=1.0):
    mu, sd = x_tr.mean(0), x_tr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    X = torch.tensor((x_tr - mu) / sd, dtype=torch.float64)
    Xt = torch.tensor((x_te - mu) / sd, dtype=torch.float64)
    y = torch.tensor(y_tr, dtype=torch.float64)
    n, n1 = len(y), float(y.sum())
    w_s = torch.where(y > 0, n / (2 * n1), n / (2 * (n - n1)))
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b0 = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b0], lr=1, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12,
                            line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad()
        z = X @ w + b0
        loss = C * (w_s * nn.functional.binary_cross_entropy_with_logits(z, y, reduction='none')).sum() + 0.5 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        return torch.sigmoid(Xt @ w + b0).numpy()


def pattern_features(weeks, version):
    """Visit-pattern-only negative control (not microbial): counts, span, presence per 8-week bin."""
    w = weeks[weeks <= LANDMARK] if version == 'early' else weeks
    bins = np.arange(0, 64, 8)
    pres = [float(((w >= a) & (w < a + 8)).any()) for a in bins]
    return np.array([len(w), (w.max() - w.min()) if len(w) else 0.0] + pres)
