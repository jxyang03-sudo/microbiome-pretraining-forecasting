"""M1 visit-token Transformer and M2 HyperIMTS (adapted port) with shared heads/pretext heads.

Batch dict (float32 unless noted): values [B,V,F] (0 at unobserved cells), cell_mask [B,V,F] (1 = visible input cell),
visit_mask [B,V] bool, times [B,V] weeks; forecast/P2 add q_times [B,Q], q_mask [B,Q] bool; P1 adds target_mask [B,V,F].
Encoder weights transfer from pretraining; downstream and pretext heads never transfer.
"""
import math

import torch
from torch import nn

from .hyperimts_port import HypergraphEncoder, HypergraphLearner, hyper_forward, decode

D_MODEL, N_HEADS, N_LAYERS, FFN, DROPOUT, TIME_SCALE, TIME_LENGTH = 64, 4, 2, 128, 0.1, 60.0, 64


def time_encoding(t, d=D_MODEL):
    """Fixed sinusoidal encoding of real weeks; t [...] -> [..., d]."""
    i = torch.arange(d // 2, dtype=torch.float32, device=t.device)
    freq = torch.exp(-math.log(1000.0) * 2 * i / d)
    ang = t.unsqueeze(-1).float() * freq
    return torch.cat([torch.sin(ang), torch.cos(ang)], -1)


def _seeded(seed, factory):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        return factory()


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, x, mask):
        s = self.score(x).squeeze(-1).masked_fill(~mask, float('-inf'))
        return (torch.softmax(s, 1).unsqueeze(-1) * x).sum(1)


class QueryHead(nn.Module):
    """[pooled representation ; time encoding of the query week] -> F."""
    def __init__(self, d_in, n_features):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in + D_MODEL, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, n_features))

    def forward(self, pooled, q_times):
        q = time_encoding(q_times)
        return self.mlp(torch.cat([pooled.unsqueeze(1).expand(-1, q.shape[1], -1), q], -1))


class ClsHead(nn.Module):
    def __init__(self, d_in):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d_in, D_MODEL), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(D_MODEL, 1))

    def forward(self, pooled):
        return self.mlp(pooled).squeeze(-1)


class M1Encoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.inp = nn.Linear(2 * n_features, D_MODEL)
        layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, FFN, DROPOUT, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)

    def forward(self, b):
        x = self.inp(torch.cat([b['values'] * b['cell_mask'], b['cell_mask']], -1)) + time_encoding(b['times'])
        return self.enc(x, src_key_padding_mask=~b['visit_mask'])


class M2Encoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.encoder = HypergraphEncoder(n_features, TIME_LENGTH, D_MODEL)
        self.learner = HypergraphLearner(N_LAYERS, D_MODEL, N_HEADS, TIME_LENGTH)

    def forward(self, b, mode, y_mask=None, q=False):
        x_mark = (b['times'] / TIME_SCALE).unsqueeze(-1)
        if mode == 'forecast':
            qm = b['q_mask'].float().unsqueeze(-1).expand(-1, -1, b['values'].shape[-1])
            return hyper_forward(self.encoder, self.learner, b['values'], x_mark, b['cell_mask'], 'forecast',
                                 y=torch.zeros_like(qm), y_mark=(b['q_times'] / TIME_SCALE).unsqueeze(-1), y_mask=qm)
        if mode == 'impute':
            return hyper_forward(self.encoder, self.learner, b['values'], x_mark, b['cell_mask'], 'impute', y_mask=y_mask)
        return hyper_forward(self.encoder, self.learner, b['values'], x_mark, b['cell_mask'], 'encode')


class Net(nn.Module):
    def __init__(self, kind, n_features, seeds):
        super().__init__()
        if kind not in ('M1', 'M2'):
            raise ValueError(kind)
        self.kind = kind
        self.encoder = _seeded(seeds['encoder'], lambda: (M1Encoder if kind == 'M1' else M2Encoder)(n_features))
        d_pool = D_MODEL if kind == 'M1' else 3 * D_MODEL
        if kind == 'M1':
            self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict({
                'forecast': QueryHead(D_MODEL, n_features), 'pool': AttnPool(D_MODEL), 'cls': ClsHead(D_MODEL)}))
            self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict({
                'p1': nn.Linear(D_MODEL, n_features), 'p2': QueryHead(D_MODEL, n_features)}))
        else:
            self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict({
                'forecast': nn.Linear(3 * D_MODEL, 1), 'cls': ClsHead(d_pool)}))
            self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict({
                'p1': nn.Linear(3 * D_MODEL, 1), 'p2': nn.Linear(3 * D_MODEL, 1)}))

    # ---- encoder transfer ----
    def encoder_state(self):
        return {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}

    def load_encoder_state(self, state):
        self.encoder.load_state_dict(state, strict=True)

    # ---- tasks ----
    def forecast(self, b, head='forecast'):
        if self.kind == 'M1':
            tok = self.encoder(b)
            mod = self.heads['forecast'] if head == 'forecast' else self.pretext['p2']
            return mod(masked_mean(tok, b['visit_mask']), b['q_times'])
        out = self.encoder(b, 'forecast')
        pred = decode(self.heads['forecast'] if head == 'forecast' else self.pretext['p2'], out)
        return pred[:, b['values'].shape[1]:, :]

    def p2(self, b):
        return self.forecast(b, head='p2')

    def p1(self, b):
        if self.kind == 'M1':
            return self.pretext['p1'](self.encoder(b))
        return decode(self.pretext['p1'], self.encoder(b, 'impute', y_mask=b['target_mask']))

    def classify(self, b):
        if self.kind == 'M1':
            tok = self.encoder(b)
            return self.heads['cls'](self.heads['pool'](tok, b['visit_mask']))
        out = self.encoder(b, 'encode')
        B, L, E = out['shape']
        nodes = masked_mean(out['nodes'], out['node_mask'] > 0)
        steps = out['step_mask'].sum(-1) > 0
        temporal = masked_mean(out['temporal'], steps)
        variable = out['variable'].mean(1)
        return self.heads['cls'](torch.cat([nodes, temporal, variable], -1))


def parameter_counts(net):
    enc = sum(p.numel() for p in net.encoder.parameters())
    heads = sum(p.numel() for p in net.heads.parameters())
    pre = sum(p.numel() for p in net.pretext.parameters())
    return {'encoder': enc, 'downstream_heads': heads, 'pretext_heads': pre, 'total': enc + heads + pre}
