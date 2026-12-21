"""Additional encoders for the v1 protocol (addendum to preregistration v1).

  M3  iTransformer  (thuml/iTransformer @ c2426e68)  one token per variable, attention across variables
  M4  STraTS        (sindhura97/STraTS @ e936cda2)   one token per observation triplet (time, variable, value)
  M5  GRU-D         (STraTS repo modeling_grud.py)   recurrent over visits with input/hidden decay
  M6  PatchTST      (PyOmniTS PatchTST @ 50a8b59)    channel-independent patches over each variable's weekly series

Same batch dict and Net interface as benchmarks/hmp2_pretrain_v1/models.py (encoder / heads / pretext; forecast, p1,
p2, classify), so the v1 examples, fit loop, losses, seeds rule and evaluation are reused unchanged.
"""
import math

import torch
from torch import nn
import torch.nn.functional as Fn

from benchmarks.hmp2_pretrain_v1.models import (D_MODEL, N_HEADS, N_LAYERS, FFN, DROPOUT, TIME_SCALE, ClsHead, QueryHead,
                                                time_encoding, _seeded)

GRID = 60                      # integer weeks 0..59 (HMP2 week_num is integer, observed range 0..57)
EPS = 1e-5                     # as in iTransformer / PatchTST instance normalisation
PATCH, STRIDE = 4, 2           # M6 patch length / stride in weeks (PatchTST: overlapping patches, stride = patch / 2)
KINDS = ('M3', 'M4', 'M5', 'M6')


# ---------------- shared: integer-week grid + masked per-variable instance normalisation (M3, M6) ----------------
def to_grid(b):
    """Visible cells -> [B, F, T] mean values and 0/1 mask on the integer-week grid (duplicate weeks averaged)."""
    vals, cm, vm, t = b['values'], b['cell_mask'], b['visit_mask'], b['times']
    B, V, F = vals.shape
    w = torch.round(t).long()
    if bool(((w < 0) | (w >= GRID))[vm].any()) or bool((t != torch.round(t))[vm].any()):
        raise ValueError('visit week outside the integer grid 0..%d' % (GRID - 1))
    m = cm * vm.unsqueeze(-1).float()
    idx = w.clamp(0, GRID - 1).unsqueeze(1).expand(-1, F, -1)
    s = torch.zeros(B, F, GRID).scatter_add_(2, idx, (vals * m).transpose(1, 2))
    c = torch.zeros(B, F, GRID).scatter_add_(2, idx, m.transpose(1, 2))
    return s / c.clamp(min=1.0), (c > 0).float()


def instance_norm(x, m):
    n = m.sum(-1)
    mu = (x * m).sum(-1) / n.clamp(min=1.0)
    var = (((x - mu.unsqueeze(-1)) * m) ** 2).sum(-1) / n.clamp(min=1.0)
    sigma = torch.where(n > 0, torch.sqrt(var + EPS), torch.ones_like(var))
    return m * (x - mu.unsqueeze(-1)) / sigma.unsqueeze(-1), mu, sigma


class VarQueryHead(nn.Module):
    """Per variable f and query week q: z = MLP([e_f ; time_enc(q)]) -> 1, de-normalised as z * sigma_f + mu_f."""
    def __init__(self):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(2 * D_MODEL, D_MODEL), nn.GELU(), nn.Linear(D_MODEL, 1))

    def forward(self, tok, mu, sigma, times):
        B, F, d = tok.shape
        Q = times.shape[1]
        q = time_encoding(times)
        h = torch.cat([tok.unsqueeze(1).expand(B, Q, F, d), q.unsqueeze(2).expand(B, Q, F, d)], -1)
        return self.mlp(h).squeeze(-1) * sigma.unsqueeze(1) + mu.unsqueeze(1)


class FlatCls(nn.Module):
    """Original iTransformer / PatchTST classification head: GELU -> dropout -> flatten all variable tokens in order
    (B, F * d) -> Linear -> logit. Flattening keeps variable identity (variable tokens carry no identity embedding)."""
    def __init__(self, n_features):
        super().__init__()
        self.drop = nn.Dropout(DROPOUT)
        self.proj = nn.Linear(n_features * D_MODEL, 1)

    def forward(self, tok):
        return self.proj(self.drop(Fn.gelu(tok)).reshape(tok.shape[0], -1)).squeeze(-1)


def post_norm_encoder():
    layer = nn.TransformerEncoderLayer(D_MODEL, N_HEADS, FFN, DROPOUT, activation='gelu', batch_first=True, norm_first=False)
    return nn.TransformerEncoder(layer, N_LAYERS, enable_nested_tensor=False)


# ---------------- M3 iTransformer ----------------
class M3Encoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.embed = nn.Linear(2 * GRID + 2, D_MODEL)
        self.drop = nn.Dropout(DROPOUT)
        self.enc = post_norm_encoder()
        self.norm = nn.LayerNorm(D_MODEL)

    def forward(self, b):
        x, m = to_grid(b)
        xt, mu, sigma = instance_norm(x, m)
        tok = self.drop(self.embed(torch.cat([xt, m, mu.unsqueeze(-1), sigma.unsqueeze(-1)], -1)))   # [B,F,d]
        return self.norm(self.enc(tok)), mu, sigma


# ---------------- M6 PatchTST (channel independent) ----------------
class M6Encoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.n_patch = (GRID - PATCH) // STRIDE + 2                              # PatchTST: replication padding by one stride
        self.embed = nn.Linear(2 * PATCH, D_MODEL, bias=False)                  # PatchTST value_embedding has no bias
        pos = torch.arange(self.n_patch, dtype=torch.float32).unsqueeze(1)      # fixed sinusoidal PositionalEmbedding
        div = torch.exp(torch.arange(0, D_MODEL, 2, dtype=torch.float32) * (-math.log(10000.0) / D_MODEL))
        pe = torch.zeros(self.n_patch, D_MODEL)
        pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
        self.register_buffer('pos', pe)
        self.drop = nn.Dropout(DROPOUT)
        self.enc = post_norm_encoder()
        self.norm = nn.LayerNorm(D_MODEL)
        self.flat = nn.Linear(self.n_patch * D_MODEL, D_MODEL)                  # FlattenHead analogue (-> d, not pred_len)
        self.stat = nn.Linear(2, D_MODEL)

    def forward(self, b):
        x, m = to_grid(b)
        xt, mu, sigma = instance_norm(x, m)
        B, F, T = xt.shape
        z = torch.cat([xt, xt[..., -1:].expand(-1, -1, STRIDE)], -1)           # ReplicationPad1d((0, stride))
        mm = torch.cat([m, m[..., -1:].expand(-1, -1, STRIDE)], -1)
        p = torch.cat([z.unfold(-1, PATCH, STRIDE), mm.unfold(-1, PATCH, STRIDE)], -1)   # [B,F,P,2*PATCH]
        h = self.drop(self.embed(p) + self.pos).reshape(B * F, self.n_patch, D_MODEL)
        h = self.norm(self.enc(h)).reshape(B, F, self.n_patch * D_MODEL)        # channels never interact
        tok = self.flat(h) + self.stat(torch.stack([mu, sigma], -1))
        return tok, mu, sigma


# ---------------- M4 STraTS ----------------
class CVE(nn.Module):
    def __init__(self):
        super().__init__()
        k = int(math.sqrt(D_MODEL))
        self.W1 = nn.Parameter(torch.empty(1, k))
        self.b1 = nn.Parameter(torch.zeros(k))
        self.W2 = nn.Parameter(torch.empty(k, D_MODEL))
        nn.init.xavier_uniform_(self.W1)
        nn.init.xavier_uniform_(self.W2)

    def forward(self, x):
        return torch.tanh(x.unsqueeze(-1) @ self.W1 + self.b1) @ self.W2


class StratsTransformer(nn.Module):
    """STraTS's own Transformer: no LayerNorm, residuals averaged ((x + y) / 2), attention dropout as an additive mask."""
    def __init__(self):
        super().__init__()
        N, d, h = N_LAYERS, D_MODEL, N_HEADS
        dk, dff = d // h, 2 * d
        self.h = h

        def init(shape):
            s = math.sqrt(6 / (shape[-1] + shape[-2]))
            return nn.Parameter(torch.rand(shape) * 2 * s - s)
        self.Wq, self.Wk, self.Wv = init((N, h, d, dk)), init((N, h, d, dk)), init((N, h, d, dk))
        self.Wo, self.W1, self.W2 = init((N, h * dk, d)), init((N, d, dff)), init((N, dff, d))
        self.b1, self.b2 = nn.Parameter(torch.zeros(N, 1, 1, dff)), nn.Parameter(torch.zeros(N, 1, 1, d))

    def forward(self, x, mask):
        B, L, _ = x.shape
        neg = torch.finfo(x.dtype).min
        base = ((1 - mask[:, :, None] * mask[:, None, :]) * neg)[:, None]
        for i in range(self.Wq.shape[0]):
            q = torch.einsum('bld,hde->bhle', x, self.Wq[i])
            k = torch.einsum('bld,hde->bhle', x, self.Wk[i])
            v = torch.einsum('bld,hde->bhle', x, self.Wv[i])
            A = torch.einsum('bhle,bhke->bhlk', q, k)
            lm = (base + ((torch.rand_like(A) < DROPOUT).float() * neg if self.training else 0.0)).clamp(min=neg)
            A = torch.softmax(A + lm, -1)
            o = torch.einsum('bhkl,bhle->bkhe', A, v).reshape(B, L, -1) @ self.Wo[i]
            x = (Fn.dropout(o, DROPOUT, self.training) + x) / 2
            f = Fn.gelu(x @ self.W1[i] + self.b1[i][0]) @ self.W2[i] + self.b2[i][0]
            x = (Fn.dropout(f, DROPOUT, self.training) + x) / 2
        return x


class M4Encoder(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.F = n_features
        self.cve_time, self.cve_value = CVE(), CVE()
        self.var = nn.Embedding(n_features, D_MODEL)
        self.tf = StratsTransformer()
        self.Wf = nn.Parameter(torch.empty(D_MODEL, D_MODEL))
        self.bf = nn.Parameter(torch.zeros(D_MODEL))
        self.uf = nn.Parameter(torch.empty(D_MODEL, 1))
        nn.init.xavier_uniform_(self.Wf)
        nn.init.xavier_uniform_(self.uf)

    def forward(self, b):
        B, V, F = b['values'].shape
        obs = (b['cell_mask'] * b['visit_mask'].unsqueeze(-1).float()).reshape(B, V * F)
        if self.training:                                                        # STraTS variable dropout (augmentation)
            keep = (torch.rand(B, F) > DROPOUT).float()
            obs = obs * keep.unsqueeze(1).expand(B, V, F).reshape(B, V * F)
        vals = b['values'].reshape(B, V * F)
        times = (b['times'] / GRID * 2 - 1).unsqueeze(-1).expand(B, V, F).reshape(B, V * F)   # STraTS: time / max * 2 - 1
        var = torch.arange(F).repeat(V).unsqueeze(0).expand(B, -1)
        e = Fn.dropout(self.cve_time(times) + self.cve_value(vals) + self.var(var), DROPOUT, self.training)
        c = self.tf(e, obs)
        a = (torch.tanh(c @ self.Wf + self.bf) @ self.uf)[..., 0] + (1 - obs) * torch.finfo(c.dtype).min
        return (c * torch.softmax(a, -1).unsqueeze(-1)).sum(1)                   # fusion attention -> [B,d]


# ---------------- M5 GRU-D ----------------
class M5Encoder(nn.Module):
    """GRU-D cell as in STraTS modeling_grud.py (decay of the last observation towards 0 = training mean after
    standardisation; hidden decay; variational dropout masks), one step per visit; padded steps leave the state unchanged."""
    def __init__(self, n_features):
        super().__init__()
        I, H = n_features, D_MODEL
        z = lambda *s: nn.Parameter(torch.zeros(*s))                               # noqa: E731

        def xav(*s):
            p = nn.Parameter(torch.empty(*s))
            nn.init.xavier_uniform_(p)
            return p

        def orth(*s):
            p = nn.Parameter(torch.empty(*s))
            nn.init.orthogonal_(p)
            return p
        self.W_gamma, self.b_gamma, self.W_gamma_h, self.b_gamma_h = z(1, I), z(1, I), z(I, H), z(1, H)
        self.W_z, self.W_r, self.W = xav(I, H), xav(I, H), xav(I, H)
        self.V_z, self.V_r, self.V = xav(I, H), xav(I, H), xav(I, H)
        self.U_z, self.U_r, self.U = orth(H, H), orth(H, H), orth(H, H)
        self.b_z, self.b_r, self.b = z(1, H), z(1, H), z(1, H)
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, b):
        x_all, vm = b['values'], b['visit_mask']
        m_all = b['cell_mask'] * vm.unsqueeze(-1).float()
        B, V, I = x_all.shape
        H = self.U.shape[0]
        h, xprev = torch.zeros(B, H), torch.zeros(B, I)
        delta, last_t = torch.zeros(B, I), None
        if self.training:
            dm = [Fn.dropout(torch.ones(B, I), DROPOUT, True) for _ in range(3)]
            dh = [Fn.dropout(torch.ones(B, H), DROPOUT, True) for _ in range(3)]
            dmm = [Fn.dropout(torch.ones(B, I), DROPOUT, True) for _ in range(3)]
        else:
            dm = dh = dmm = None
        prev_m = torch.zeros(B, I)
        for t in range(V):
            valid = vm[:, t].float().unsqueeze(-1)
            tt = b['times'][:, t].unsqueeze(-1)
            if last_t is not None:                                               # GRU-D time-since-last-observation
                gap = (tt - last_t).clamp(min=0)
                delta = torch.where(valid > 0, gap + (1 - prev_m) * delta, delta)
            x_t, m_t = x_all[:, t], m_all[:, t]
            xp = xprev * (1 - m_t) + m_t * x_t
            g = torch.exp(-torch.clip(self.W_gamma * delta + self.b_gamma, min=0))
            xi = m_t * x_t + (1 - m_t) * g * xprev
            gh = torch.exp(-torch.clip(delta @ self.W_gamma_h + self.b_gamma_h, min=0))
            hd = gh * h
            if dm is not None:
                xz, xr, xh = dm[0] * xi, dm[1] * xi, dm[2] * xi
                mz, mr, mh = dmm[0] * m_t, dmm[1] * m_t, dmm[2] * m_t
                hz, hr, hh = dh[0] * hd, dh[1] * hd, dh[2] * hd
            else:
                xz = xr = xh = xi
                mz = mr = mh = m_t
                hz = hr = hh = hd
            zt = torch.sigmoid(xz @ self.W_z + hz @ self.U_z + mz @ self.V_z + self.b_z)
            rt = torch.sigmoid(xr @ self.W_r + hr @ self.U_r + mr @ self.V_r + self.b_r)
            hn = torch.tanh(xh @ self.W + (rt * hh) @ self.U + mh @ self.V + self.b)
            hn = (1 - zt) * hd + zt * hn
            h = valid * hn + (1 - valid) * h
            xprev = valid * xp + (1 - valid) * xprev
            prev_m = torch.where(valid > 0, m_t, prev_m)
            last_t = tt if last_t is None else torch.where(valid > 0, tt, last_t)
        return self.drop(h)                                                      # state after the last real visit


# ---------------- network wrapper ----------------
class NetX(nn.Module):
    def __init__(self, kind, n_features, seeds):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        enc = {'M3': M3Encoder, 'M4': M4Encoder, 'M5': M5Encoder, 'M6': M6Encoder}[kind]
        self.encoder = _seeded(seeds['encoder'], lambda: enc(n_features))
        if self.variable_tokens:
            self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict({
                'forecast': VarQueryHead(), 'cls': FlatCls(n_features)}))
            self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict({'p1': VarQueryHead(), 'p2': VarQueryHead()}))
        else:
            self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict({
                'forecast': QueryHead(D_MODEL, n_features), 'cls': ClsHead(D_MODEL)}))
            self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict({
                'p1': QueryHead(D_MODEL, n_features), 'p2': QueryHead(D_MODEL, n_features)}))

    @property
    def variable_tokens(self):
        return self.kind in ('M3', 'M6')

    def encoder_state(self):
        return {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}

    def load_encoder_state(self, state):
        self.encoder.load_state_dict(state, strict=True)

    def _query(self, mod, b, times):
        if self.variable_tokens:
            tok, mu, sigma = self.encoder(b)
            return mod(tok, mu, sigma, times)
        return mod(self.encoder(b), times)

    def forecast(self, b, head='forecast'):
        return self._query(self.heads['forecast'] if head == 'forecast' else self.pretext['p2'], b, b['q_times'])

    def p2(self, b):
        return self.forecast(b, head='p2')

    def p1(self, b):
        return self._query(self.pretext['p1'], b, b['times'])

    def classify(self, b):
        if self.variable_tokens:
            tok, _, _ = self.encoder(b)
            return self.heads['cls'](tok)
        return self.heads['cls'](self.encoder(b))
