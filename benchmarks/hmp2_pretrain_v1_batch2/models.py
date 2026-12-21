"""Irregular-time v1 adapters with the existing NetX training interface."""

import math

import torch
from torch import nn

from benchmarks.hmp2_pretrain_v1.models import ClsHead, D_MODEL, _seeded, time_encoding
from benchmarks.hmp2_pretrain_v1_models.models_more import VarQueryHead

KINDS = ('M7', 'M8')
OPTIONAL_KINDS = ('M7F', 'M8F')


def masked_softmax(scores, mask):
    weights = torch.softmax(scores.masked_fill(~mask, torch.finfo(scores.dtype).min), dim=-1)
    weights = weights * mask
    return weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)


def visible(batch):
    return batch['cell_mask'].bool() & batch['visit_mask'].unsqueeze(-1)


def mean(tokens, mask, dim):
    weights = mask.unsqueeze(-1)
    return (tokens * weights).sum(dim) / weights.sum(dim).clamp_min(1)


class ASTGIEncoder(nn.Module):
    """Observed events with temporal neighbor propagation and relative query attention."""

    def __init__(self, features):
        super().__init__()
        self.channel = nn.Parameter(torch.randn(features, D_MODEL) * 0.02)
        self.value = nn.Linear(1, D_MODEL)
        self.spatial = nn.Linear(D_MODEL, D_MODEL)
        self.key = nn.Linear(D_MODEL, D_MODEL)
        self.query = nn.Linear(D_MODEL, D_MODEL)
        self.message = nn.Linear(D_MODEL, D_MODEL)
        self.mix = nn.LayerNorm(D_MODEL)
        self.decay = nn.Parameter(torch.tensor(0.0))

    def read(self, events, mask, times, query_times, causal=False):
        query = self.query(time_encoding(query_times)[:, :, None] + self.channel)
        lag = query_times[:, :, None] - times[:, None]
        distance = lag.abs()
        available = mask.transpose(1, 2)[:, None].expand(-1, query_times.shape[1], -1, -1)
        if causal:
            available = available & (lag[:, :, None] >= 0)
        nearest = distance[:, :, None].expand_as(available).masked_fill(~available, float('inf'))
        indices = nearest.argsort(dim=-1, stable=True)[..., :min(4, times.shape[1])]
        chosen = torch.zeros_like(available).scatter(-1, indices, True) & available
        score = torch.einsum('bqfd,blfd->bqfl', query, self.key(events)) / math.sqrt(D_MODEL)
        score = score - nn.functional.softplus(self.decay) * distance[:, :, None]
        weights = masked_softmax(score, chosen)
        return torch.einsum('bqfl,blfd->bqfd', weights, self.message(events))

    def forward(self, b):
        mask = visible(b)
        tokens = self.value((b['values'] * mask).unsqueeze(-1)) + self.channel
        tokens = tokens + time_encoding(b['times']).unsqueeze(2)
        tokens = tokens + self.spatial(mean(tokens, mask, 2)).unsqueeze(2)
        return self.mix(tokens + self.read(tokens, mask, b['times'], b['times'], causal=True)) * mask.unsqueeze(-1)


class WaveEncoder(nn.Module):
    """Per-variable temporal attention, recency pooling and long/short variable graphs."""

    def __init__(self, features):
        super().__init__()
        self.channel = nn.Parameter(torch.randn(features, D_MODEL) * 0.02)
        self.value = nn.Linear(1, D_MODEL)
        self.temporal = nn.MultiheadAttention(D_MODEL, 4, dropout=0.1, batch_first=True)
        self.long_graph = nn.Parameter(torch.randn(features, 8) * 0.02)
        self.short_key = nn.Linear(D_MODEL, 16)
        self.graph_gate = nn.Parameter(torch.tensor(0.0))
        self.mix = nn.Sequential(nn.Linear(2 * D_MODEL, D_MODEL), nn.LayerNorm(D_MODEL))
        self.decay = nn.Parameter(torch.tensor(-2.25))

    def forward(self, b):
        mask = visible(b).transpose(1, 2)
        B, F, L = mask.shape
        tokens = self.value((b['values'].transpose(1, 2) * mask).unsqueeze(-1))
        tokens = tokens + self.channel[None, :, None] + time_encoding(b['times'])[:, None]
        flat = mask.flatten(0, 1)
        safe = flat.clone()
        safe[:, 0] |= ~flat.any(1)
        x = tokens.flatten(0, 1)
        attended = self.temporal(x, x, x, key_padding_mask=~safe, need_weights=False)[0]
        tokens = (x + attended).reshape(B, F, L, D_MODEL)
        latest = b['times'][:, None].expand_as(mask).masked_fill(~mask, torch.finfo(tokens.dtype).min).amax(-1)
        latest = torch.where(mask.any(-1), latest, 0)
        lag = (latest.unsqueeze(-1) - b['times'][:, None]).clamp_min(0)
        weights = masked_softmax(-nn.functional.softplus(self.decay) * lag, mask)
        pooled = (weights.unsqueeze(-1) * tokens).sum(2)
        keys = self.short_key(pooled)
        observed = mask.any(-1)[:, None]
        local = masked_softmax(keys @ keys.transpose(-1, -2) / 4, observed)
        static = masked_softmax((self.long_graph @ self.long_graph.T)[None].expand(B, -1, -1), observed)
        gate = torch.sigmoid(self.graph_gate)
        graph = gate * local + (1 - gate) * static
        keep = graph.argsort(dim=-1, descending=True, stable=True)[..., :max(1, math.ceil(0.7 * F))]
        graph = graph * torch.zeros_like(graph, dtype=torch.bool).scatter(-1, keep, True)
        graph = graph / graph.sum(-1, keepdim=True).clamp_min(1e-12)
        return self.mix(torch.cat([pooled, graph @ pooled], -1)) * mask.any(-1).unsqueeze(-1)


class Net(nn.Module):
    def __init__(self, kind, n_features, seeds):
        super().__init__()
        from .faithful import ASTGIFaithful, WaveFaithful, WaveReadout

        self.kind = kind
        factory = {'M7': ASTGIEncoder, 'M8': WaveEncoder, 'M7F': ASTGIFaithful, 'M8F': WaveFaithful}[kind]
        self.encoder = _seeded(seeds['encoder'], lambda: factory(n_features))
        self.heads = _seeded(seeds['head'], lambda: nn.ModuleDict(
            {'forecast': VarQueryHead(), 'cls': WaveReadout(n_features) if kind == 'M8F' else ClsHead(D_MODEL)}))
        self.pretext = _seeded(seeds['pretext'], lambda: nn.ModuleDict(
            {'p1': VarQueryHead(), 'p2': VarQueryHead()}))

    def encoder_state(self):
        return {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}

    def load_encoder_state(self, state):
        self.encoder.load_state_dict(state, strict=True)

    def query(self, b, times, head):
        encoded = self.encoder(b, times) if self.kind == 'M7F' else self.encoder(b)
        if self.kind in ('M7', 'M7F'):
            out = self.encoder.read(encoded, visible(b), b['times'], times) if self.kind == 'M7' else encoded
            flat = out.flatten(0, 1)
            neutral = flat[..., 0]
            return head(flat, torch.zeros_like(neutral), torch.ones_like(neutral),
                        times.reshape(-1, 1)).reshape(out.shape[:3])
        neutral = encoded[..., 0]
        return head(encoded, torch.zeros_like(neutral), torch.ones_like(neutral), times)

    def forecast(self, b):
        return self.query(b, b['q_times'], self.heads['forecast'])

    def p1(self, b):
        return self.query(b, b['times'], self.pretext['p1'])

    def p2(self, b):
        return self.query(b, b['q_times'], self.pretext['p2'])

    def classify(self, b):
        mask = visible(b)
        encoded = self.encoder(b)
        if self.kind in ('M7F', 'M8F'):
            return self.heads['cls'](encoded)
        if self.kind == 'M7':
            encoded = mean(encoded, mask, 1)
        return self.heads['cls'](mean(encoded, mask.any(1), 1))
