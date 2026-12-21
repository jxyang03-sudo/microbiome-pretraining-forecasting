"""Point-graph ASTGI and closer WaveGNN adapters, implemented from the methods."""

from itertools import repeat

import torch
from torch import nn

from benchmarks.hmp2_pretrain_v1.models import D_MODEL, time_encoding

from .models import masked_softmax, visible


def mlp(width, hidden, output, dropout=0.1):
    return nn.Sequential(nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, output))


@torch.no_grad()
def neighbors(query, points, k, query_times=None, point_times=None, block=256):
    """Exact within-patient learned-coordinate kNN, blocking the distance matrix."""
    if not len(points):
        raise ValueError('neighbor search requires at least one visible point')
    parts = []
    for start in range(0, len(query), block):
        stop = start + block
        dist = torch.cdist(query[start:stop], points)
        if query_times is not None:
            dist.masked_fill_(point_times[None] > query_times[start:stop, None], torch.inf)
        distance, index = dist.topk(min(k, len(points)), largest=False, sorted=False)
        parts.append((index, torch.isfinite(distance)))
    return tuple(torch.cat(items) for items in zip(*parts))


class Propagation(nn.Module):
    def __init__(self, coord, width):
        super().__init__()
        self.relation = mlp(coord + 2 * width, 2 * width, 1)
        self.message = mlp(coord + width, 2 * width, width)
        self.update = mlp(width, 2 * width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, points, states, index, mask):
        relative = points[:, None] - points[index]
        neighbor = states[index]
        scores = self.relation(torch.cat((relative, states[:, None].expand_as(neighbor), neighbor), -1))
        weights = masked_softmax(scores.squeeze(-1), mask)
        message = self.message(torch.cat((neighbor, relative), -1))
        return self.norm(states + self.update((weights[..., None] * message).sum(1)))


class ASTGIFaithful(nn.Module):
    """Two causal point-graph layers plus the separate ASTGI query aggregation."""

    def __init__(self, features, k=8, width=32, coord=16):
        super().__init__()
        self.k, self.features, self.width = k, features, width
        self.channel = nn.Embedding(features, coord)
        self.time = mlp(1, 2 * coord, coord, dropout=0)
        self.value = mlp(1, 2 * width, width)
        self.layers = nn.ModuleList(Propagation(2 * coord, width) for _ in range(2))
        self.query_relation = mlp(2 * coord + width, 2 * width, 1)
        self.query_value = mlp(width, width, width)
        self.output = nn.Linear(width, D_MODEL)

    def coordinates(self, times, channels):
        return torch.cat((self.channel(channels), self.time(times[..., None])), -1)

    def points(self, values, times, mask):
        visits, channels = mask.nonzero(as_tuple=True)
        if not len(visits):
            return None
        observed_times = times[visits]
        points = self.coordinates(observed_times, channels)
        state = self.value(values[visits, channels, None])
        index, valid = neighbors(points, points, self.k, observed_times, observed_times)
        for layer in self.layers:
            state = layer(points, state, index, valid)
        return points, state

    def forward(self, b, query_times=None):
        outputs = []
        masks = visible(b)
        queries = query_times if query_times is not None else repeat(None)
        channels = torch.arange(self.features, device=b['values'].device)
        for values, times, mask, query in zip(b['values'], b['times'], masks, queries):
            encoded = self.points(values, times, mask)
            if query is None:
                pooled = values.new_zeros(self.width) if encoded is None else encoded[1].mean(0)
                outputs.append(self.output(pooled))
                continue
            if encoded is None:
                outputs.append(self.output(values.new_zeros((len(query), self.features, self.width))))
                continue
            points, state = encoded
            n = len(query)
            q = self.coordinates(query.repeat_interleave(self.features), channels.repeat(n))
            index, valid = neighbors(q, points, self.k)
            vals = state[index]
            score = self.query_relation(torch.cat((q[:, None] - points[index], vals), -1))
            weights = masked_softmax(score.squeeze(-1), valid)
            readout = (weights[..., None] * self.query_value(vals)).sum(1)
            outputs.append(self.output(readout).reshape(n, self.features, D_MODEL))
        return torch.stack(outputs)


class WaveFaithful(nn.Module):
    """Closer WaveGNN path with token temporal encoder and three graph layers."""

    def __init__(self, features):
        super().__init__()
        d = D_MODEL // 2
        self.embed = mlp(1, d, d, dropout=0)
        self.token = nn.Parameter(torch.randn(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, 8, dim_feedforward=128, dropout=0.1, batch_first=True)
        self.temporal = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.project = nn.Linear(d, D_MODEL)
        self.global_nodes = nn.Parameter(torch.randn(features, D_MODEL))
        self.dynamic = nn.MultiheadAttention(D_MODEL, 8, batch_first=True)
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.decay = nn.Parameter(torch.tensor(0.1))
        self.graph_layers = nn.ModuleList(nn.Linear(D_MODEL, D_MODEL) for _ in range(3))
        self.norms = nn.ModuleList(nn.LayerNorm(D_MODEL) for _ in range(3))

    def forward(self, b):
        mask = visible(b).transpose(1, 2)
        batch, features, length = mask.shape
        values = b['values'].transpose(1, 2).unsqueeze(-1)
        x = (self.embed(values) + time_encoding(b['times'], D_MODEL // 2)[:, None]) * mask[..., None]
        x = torch.cat((self.token.expand(batch * features, -1, -1), x.flatten(0, 1)), 1)
        key_mask = torch.cat((mask.new_ones((batch * features, 1)), mask.flatten(0, 1)), 1)
        hidden = self.temporal(x, src_key_padding_mask=~key_mask)[:, 1:].reshape(batch, features, length, -1)
        times = b['times'][:, None]
        latest = times.expand_as(mask).masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
        latest = torch.where(mask.any(-1, keepdim=True), latest, 0)
        pooled = self.project((hidden * masked_softmax(-self.decay * (latest - times), mask)[..., None]).sum(2))
        observed = mask.any(-1)
        safe = observed.clone()
        safe[:, 0] |= ~observed.any(1)
        _, local = self.dynamic(pooled, pooled, pooled, key_padding_mask=~safe)
        diagonal = torch.eye(features, device=x.device, dtype=torch.bool)
        global_scores = self.global_nodes @ self.global_nodes.T
        static = masked_softmax(global_scores[None].expand(batch, -1, -1), ~diagonal & observed[:, None])
        adjacency = (self.alpha * local + (1 - self.alpha) * static) * observed[:, None]
        threshold = adjacency.flatten(1).kthvalue(max(1, int(features * features * 0.3))).values
        adjacency = adjacency * (adjacency > threshold[:, None, None])
        for linear, norm in zip(self.graph_layers, self.norms):
            # Source → target, as in GCNConv with no added normalization.
            pooled = torch.relu(norm(pooled + adjacency.transpose(-1, -2) @
                                     nn.functional.linear(pooled, linear.weight) + linear.bias))
        return pooled * observed[..., None]


class WaveReadout(nn.Module):
    """Flatten plus max readout, with a capped MLP width for HMP2."""

    def __init__(self, features):
        super().__init__()
        self.flat = mlp(features * D_MODEL, D_MODEL, D_MODEL)
        self.combine = mlp(2 * D_MODEL, D_MODEL, D_MODEL)
        self.classifier = mlp(D_MODEL, D_MODEL, 1)

    def forward(self, x):
        return self.classifier(self.combine(torch.cat((self.flat(x.flatten(1)), x.amax(1)), -1))).squeeze(-1)
