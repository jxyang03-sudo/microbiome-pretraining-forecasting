"""t-PatchGNN adapted to the v1 batch interface (exploratory pilot).

Source: t-PatchGNN (Zhang et al., ICML 2024), as implemented in PyOmniTS models/tPatchGNN.py (Ladbaby/PyOmniTS, MIT).
Kept: learnable time embedding (linear + periodic), TTCN filter-generated aggregation inside each patch, per-series
Transformer across patches, time-adaptive graph (learned node vectors gated by the patch states) with a one-hop GCN
across species, Linear temporal aggregation, and the MLP decoder on [series state ; time embedding of the query].
Adapted: patches are fixed TIME WINDOWS (PATCH_WEEKS weeks over the GRID-week horizon) holding a variable number of
irregular visits (the transformable-patch idea of the original paper), because v1 visits are irregular and the
PyOmniTS adaptor needs equal-length regular sequences. Values are the standardised CLR inputs; masked or out-of-window
cells contribute nothing. Separate decoders serve forecasting, P1 (reconstruction at visit times) and P2.
Hyperparameters follow common t-PatchGNN defaults: hidden 64, te_dim 10, node_dim 10, 1 head, 1 layer, hop 1.
"""
import math

import torch
from torch import nn
import torch.nn.functional as Fn

from benchmarks.hmp2_pretrain_v1.models import _seeded

GRID, PATCH_WEEKS = 60.0, 8.0
HID, TE, NODE, HEADS = 64, 10, 10, 1


class PositionalEncoding(nn.Module):
    def __init__(self, d, max_len=64):
        super().__init__()
        pe = torch.zeros(max_len, d)
        pos = torch.arange(max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0), persistent=False)

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]


class GCN(nn.Module):
    """One-hop graph convolution with one adaptive support (PyOmniTS gcn with support_len=1, order=1)."""
    def __init__(self, d):
        super().__init__()
        self.mlp = nn.Conv2d(2 * d, d, kernel_size=(1, 1))

    def forward(self, x, a):                        # x (B, d, F, P), a (B, P, F, F)
        x1 = torch.einsum('bfnm,bmnv->bfvm', x, a)
        return Fn.relu(self.mlp(torch.cat([x, x1], 1)))


class TPGEncoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.F, self.P = n_features, int(math.ceil(GRID / PATCH_WEEKS))
        self.te_scale, self.te_periodic = nn.Linear(1, 1), nn.Linear(1, TE - 1)
        in_dim, self.ttcn_dim = 1 + TE, HID - 1
        self.filters = nn.Sequential(nn.Linear(in_dim, self.ttcn_dim), nn.ReLU(), nn.Linear(self.ttcn_dim, self.ttcn_dim),
                                     nn.ReLU(), nn.Linear(self.ttcn_dim, in_dim * self.ttcn_dim))
        self.T_bias = nn.Parameter(torch.randn(1, self.ttcn_dim))
        self.pe = PositionalEncoding(HID)
        self.tf = nn.TransformerEncoder(nn.TransformerEncoderLayer(HID, HEADS, batch_first=True), num_layers=1)
        self.nodevec1 = nn.Parameter(torch.randn(n_features, NODE))
        self.nodevec2 = nn.Parameter(torch.randn(NODE, n_features))
        self.lin1, self.lin2 = nn.Linear(HID, NODE), nn.Linear(HID, NODE)
        self.gate1 = nn.Sequential(nn.Linear(HID + NODE, 1), nn.Tanh(), nn.ReLU())
        self.gate2 = nn.Sequential(nn.Linear(HID + NODE, 1), nn.Tanh(), nn.ReLU())
        self.gcn = GCN(HID)
        self.agg = nn.Linear(HID * self.P, HID)

    def te(self, t):
        return torch.cat([self.te_scale(t), torch.sin(self.te_periodic(t))], -1)

    def forward(self, b):
        vals, cm, vm, t = b['values'], b['cell_mask'], b['visit_mask'].float(), b['times']
        B, V, F = vals.shape
        P = self.P
        window = torch.clamp((t / PATCH_WEEKS).floor().long(), 0, P - 1)                  # (B, V)
        inwin = Fn.one_hot(window, P).float().permute(0, 2, 1)                             # (B, P, V)
        mask = (cm * vm.unsqueeze(-1)).permute(0, 2, 1).unsqueeze(2) * inwin.unsqueeze(1)   # (B, F, P, V)
        tt = (t / GRID).unsqueeze(-1)                                                      # (B, V, 1)
        x = torch.cat([vals.permute(0, 2, 1).unsqueeze(-1),
                       self.te(tt).unsqueeze(1).expand(B, F, V, TE)], -1)                  # (B, F, V, 1+TE)
        x = x.unsqueeze(2).expand(B, F, P, V, 1 + TE) * mask.unsqueeze(-1)
        N = B * F * P
        x, m = x.reshape(N, V, 1 + TE), mask.reshape(N, V, 1)
        filt = self.filters(x) * m + (1 - m) * (-1e8)
        filt = torch.softmax(filt, dim=-2).view(N, V, self.ttcn_dim, -1)
        h = torch.relu((x.unsqueeze(-2) * filt).sum(-3).sum(-1) + self.T_bias)              # (N, HID-1)
        h = torch.cat([h, (m.sum(1) > 0).float()], -1).view(B, F, P, HID)
        x = self.tf(self.pe(h.reshape(B * F, P, HID))).view(B, F, P, HID)
        n1 = self.nodevec1.view(1, 1, F, NODE).expand(B, P, F, NODE)
        n2 = self.nodevec2.view(1, 1, NODE, F).expand(B, P, NODE, F)
        xp = x.permute(0, 2, 1, 3)                                                        # (B, P, F, HID)
        n1 = n1 + self.gate1(torch.cat([xp, n1], -1)) * self.lin1(xp)
        n2 = n2 + (self.gate2(torch.cat([xp, n2.permute(0, 1, 3, 2)], -1)) * self.lin2(xp)).permute(0, 1, 3, 2)
        adp = torch.softmax(torch.relu(n1 @ n2), -1)                                        # (B, P, F, F)
        x = self.gcn(x.permute(0, 3, 1, 2), adp).permute(0, 2, 3, 1)                        # (B, F, P, HID)
        return self.agg(x.reshape(B, F, P * HID))                                           # (B, F, HID)


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(HID + TE, HID), nn.ReLU(), nn.Linear(HID, HID), nn.ReLU(), nn.Linear(HID, 1))

    def forward(self, h, te_q):                      # h (B, F, HID), te_q (B, Q, TE) -> (B, Q, F)
        B, F, _ = h.shape
        Q = te_q.shape[1]
        z = torch.cat([h.unsqueeze(1).expand(B, Q, F, HID), te_q.unsqueeze(2).expand(B, Q, F, TE)], -1)
        return self.mlp(z).squeeze(-1)


class NetTPG(nn.Module):
    kind = 'TPG'

    def __init__(self, n_features, seeds):
        super().__init__()
        self.encoder = _seeded(seeds['encoder'], lambda: TPGEncoder(n_features))
        self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict({'forecast': Decoder()}))
        self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict({'p1': Decoder(), 'p2': Decoder()}))

    def encoder_state(self):
        return {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}

    def load_encoder_state(self, state):
        self.encoder.load_state_dict(state, strict=True)

    def _query(self, mod, b, times):
        return mod(self.encoder(b), self.encoder.te((times / GRID).unsqueeze(-1)))

    def forecast(self, b, head='forecast'):
        return self._query(self.heads['forecast'] if head == 'forecast' else self.pretext['p2'], b, b['q_times'])

    def p2(self, b):
        return self.forecast(b, head='p2')

    def p1(self, b):
        return self._query(self.pretext['p1'], b, b['times'])


def seeds_for(repeat, fold):
    base = 100000 * repeat + 1000 * fold + 950
    return {'encoder': base + 1, 'head': base + 2, 'pretext': base + 3, 'base': base}
