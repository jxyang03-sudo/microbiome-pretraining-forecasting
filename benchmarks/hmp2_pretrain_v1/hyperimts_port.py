"""HyperIMTS (ICML 2025) hypergraph encoder/learner, ported from PyOmniTS without einops/ExpConfigs/logger.

Source: references/github_repos/PyOmniTS/models/HyperIMTS.py (PyOmniTS commit 50a8b59bf922ff931275e5594538a865d7e9cb42,
file SHA-256 4ddea84189bec648df73d92eef687402d91a73abc02f0d58f13d6141fbd7ee8f).

Changes relative to the source (all other arithmetic is unchanged):
  1. einops repeat/rearrange replaced by equivalent unsqueeze/expand/permute/reshape.
  2. get_fine_grained_embedding: the source fills its output with one global masked_scatter_, which consumes padded
     slots of one sample for the next sample when samples in a batch have different numbers of observations. Here the
     scatter is done per sample (identical result for equal-length batches; required for batch invariance).
  3. The CUDA out-of-memory fallback (bare try/except) is removed; CPU errors propagate.
  4. Task-specific heads/adaptors are not part of the port; `hyper_forward` builds the inputs for three modes:
     'forecast' (queries appended as target nodes), 'impute' (masked cells as target nodes) and 'encode' (no targets).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _rep_mid(t, n):            # "B N -> B L N"
    return t.unsqueeze(1).expand(-1, n, -1)


def _rep_last(t, d):           # "B N -> B N D"
    return t.unsqueeze(-1).expand(-1, -1, d)


def pad_and_flatten(tensor: Tensor, mask: Tensor, max_len: int) -> Tensor:
    batch_size = tensor.shape[0]
    tensor_flat = tensor.reshape(batch_size, -1)
    mask_flat = mask.reshape(batch_size, -1)
    dest = torch.cumsum(mask_flat, dim=1) - 1
    keep = (mask_flat == 1) & (dest < max_len)
    result = torch.zeros((batch_size, max_len), dtype=tensor.dtype, device=tensor.device)
    rows = torch.arange(batch_size, device=tensor.device).unsqueeze(1).expand_as(mask_flat)
    result[rows[keep], dest[keep].long()] = tensor_flat[keep]
    return result


def unpad_and_reshape(tensor_flattened: Tensor, original_mask: Tensor, original_shape: tuple) -> Tensor:
    original_mask = original_mask.bool()
    result = torch.zeros(original_shape, dtype=tensor_flattened.dtype, device=tensor_flattened.device)
    counts = original_mask.sum(dim=tuple(range(1, original_mask.dim())))
    batch_size, max_len = tensor_flattened.shape[:2]
    steps = torch.arange(max_len, device=tensor_flattened.device).expand(batch_size, max_len)
    result[original_mask] = tensor_flattened[steps < counts.unsqueeze(-1)]
    return result


class HypergraphEncoder(nn.Module):
    def __init__(self, enc_in, time_length, d_model):
        super().__init__()
        self.enc_in, self.time_length, self.d_model = enc_in, time_length, d_model
        self.variable_hyperedge_weights = nn.Parameter(torch.randn(enc_in, d_model), requires_grad=True)
        self.relu = nn.ReLU()
        self.observation_node_encoder = nn.Linear(2, d_model)
        self.temporal_hyperedge_encoder = nn.Linear(1, d_model)

    def forward(self, x_L_flattened, x_y_mask_flattened, y_mask_L_flattened, x_y_mark, variable_indices_flattened,
                time_indices_flattened, N_OBSERVATIONS_MAX):
        B, E, L = x_L_flattened.shape[0], self.enc_in, x_y_mark.shape[1]
        x_L_flattened = torch.stack([x_L_flattened, 1 - x_y_mask_flattened + y_mask_L_flattened], dim=-1)
        steps = (torch.ones(B, L, device=x_L_flattened.device).cumsum(dim=1) - 1).unsqueeze(-1).expand(-1, -1, N_OBSERVATIONS_MAX)
        temporal_incidence_matrix = (_rep_mid(time_indices_flattened, L) == steps).to(torch.float32)
        temporal_incidence_matrix = temporal_incidence_matrix * _rep_mid(x_y_mask_flattened, L)
        variables = (torch.ones([B, E], device=x_L_flattened.device).cumsum(dim=1) - 1).unsqueeze(-1).expand(-1, -1, N_OBSERVATIONS_MAX)
        variable_incidence_matrix = (variables == _rep_mid(variable_indices_flattened, E)).to(torch.float32)
        variable_incidence_matrix = variable_incidence_matrix * _rep_mid(x_y_mask_flattened, E)
        observation_nodes = self.relu(self.observation_node_encoder(x_L_flattened)) * _rep_last(x_y_mask_flattened, self.d_model)
        temporal_hyperedges = torch.sin(self.temporal_hyperedge_encoder(x_y_mark))
        variable_hyperedges = self.relu(self.variable_hyperedge_weights.unsqueeze(0).expand(B, -1, -1))
        return observation_nodes, temporal_hyperedges, variable_hyperedges, temporal_incidence_matrix, variable_incidence_matrix


class MultiHeadAttentionBlock(nn.Module):
    def __init__(self, dim_Q, dim_K, dim_V, n_dim, num_heads):
        super().__init__()
        self.dim_V, self.num_heads, self.n_dim = dim_V, num_heads, n_dim
        self.fc_q = nn.Linear(dim_Q, n_dim)
        self.fc_k = nn.Linear(dim_K, n_dim)
        self.fc_v = nn.Linear(dim_K, n_dim)
        self.fc_o = nn.Linear(n_dim, n_dim)

    def forward(self, Q, K, mask=None):
        Q = self.fc_q(Q)
        K, V = self.fc_k(K), self.fc_v(K)
        dim_split = self.n_dim // self.num_heads
        Q_ = torch.cat(Q.split(dim_split, dim=2), dim=0)
        K = torch.cat(K.split(dim_split, dim=2), dim=0)
        V = torch.cat(V.split(dim_split, dim=2), dim=0)
        att = Q_.bmm(K.transpose(1, 2)) / math.sqrt(self.n_dim)
        if mask is not None:
            att = att.masked_fill(mask.repeat(self.num_heads, 1, 1) == 0, -10e9)
        A = torch.softmax(att, 2)
        O = torch.cat((Q_ + A.bmm(V)).split(Q.size(0), dim=0), 2)
        return O + F.relu(self.fc_o(O))


class IrregularityAwareAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.value_proj = nn.Linear(d_model, d_model)
        self.scale = d_model ** 0.5
        self.threshold = nn.Parameter(torch.tensor(0.5), requires_grad=True)

    def forward(self, x, query_aux=None, key_aux=None, merge_coefficients=None):
        query, key, value = self.query_proj(x), self.key_proj(x), self.value_proj(x)
        scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        if query_aux is not None and key_aux is not None:
            aux = torch.matmul(query_aux, key_aux.transpose(-2, -1)) / (key_aux.shape[-1] ** 0.5)
            m = (scores > self.threshold) & (aux != 0)
            scores = torch.where(m, (1 - merge_coefficients) * scores + merge_coefficients * aux, scores)
        return torch.matmul(torch.softmax(scores, dim=-1), value)


class HypergraphLearner(nn.Module):
    def __init__(self, n_layers, d_model, n_heads, time_length):
        super().__init__()
        self.n_layers, self.d_model = n_layers, d_model
        self.activation = nn.ReLU()
        mk = lambda k: nn.ModuleList(MultiHeadAttentionBlock(d_model, k * d_model, k * d_model, d_model, n_heads)  # noqa: E731
                                     for _ in range(n_layers))
        self.node2variable_hyperedge, self.node2temporal_hyperedge, self.node_self_update = mk(2), mk(2), mk(3)
        self.variable_hyperedge2variable_hyperedge = IrregularityAwareAttention(d_model)
        self.hyperedge2node = nn.ModuleList(nn.Linear(3 * d_model, d_model) for _ in range(n_layers))
        self.hyperedge2hyperedge_layers = [n_layers - 1]
        self.scale = 1 / time_length

    def forward(self, observation_nodes, temporal_hyperedges, variable_hyperedges, time_indices_flattened,
                variable_indices_flattened, temporal_incidence_matrix, variable_incidence_matrix, x_y_mask_flattened,
                x_y_mask, y_mask_L_flattened):
        D = self.d_model
        t_idx, v_idx = _rep_last(time_indices_flattened, D), _rep_last(variable_indices_flattened, D)
        for i in range(self.n_layers):
            if i == 0:
                mt = 1 - _rep_mid(y_mask_L_flattened, temporal_incidence_matrix.shape[1])
                mt = torch.where(mt == 0, torch.full_like(mt, 1e-8), mt)
            temporal_upd = self.node2temporal_hyperedge[i](
                temporal_hyperedges, torch.cat([variable_hyperedges.gather(1, v_idx), observation_nodes], -1),
                temporal_incidence_matrix if i != 0 else temporal_incidence_matrix * mt)
            if i == 0:
                mv = 1 - _rep_mid(y_mask_L_flattened, variable_incidence_matrix.shape[1])
                mv = torch.where(mv == 0, torch.full_like(mv, 1e-8), mv)
            variable_upd = self.node2variable_hyperedge[i](
                variable_hyperedges, torch.cat([temporal_hyperedges.gather(1, t_idx), observation_nodes], -1),
                variable_incidence_matrix if i != 0 else variable_incidence_matrix * mv)
            variable_hyperedges, temporal_hyperedges = variable_upd, temporal_upd
            tg, vg = temporal_hyperedges.gather(1, t_idx), variable_hyperedges.gather(1, v_idx)
            nodes_upd = self.node_self_update[i](observation_nodes, torch.cat([tg, vg, observation_nodes], -1),
                                                 x_y_mask_flattened.unsqueeze(2) * x_y_mask_flattened.unsqueeze(1))
            observation_nodes = self.activation((observation_nodes + self.hyperedge2node[i](torch.cat([nodes_upd, tg, vg], -1)))
                                                * _rep_last(x_y_mask_flattened, D))
            if i in self.hyperedge2hyperedge_layers:
                qk = self.get_fine_grained_embedding(observation_nodes, x_y_mask)
                merge = x_y_mask.transpose(-1, -2) @ x_y_mask
                n_obs = merge.diagonal(offset=0, dim1=-2, dim2=-1)
                denom = n_obs.unsqueeze(-1).expand(-1, -1, x_y_mask.shape[-1])
                merge = torch.where((n_obs != 0).unsqueeze(-1), merge / denom.clamp(min=1), merge)
                variable_upd = variable_upd + self.variable_hyperedge2variable_hyperedge(variable_upd, qk, qk, merge)
                variable_hyperedges = variable_upd
        return observation_nodes, temporal_hyperedges, variable_hyperedges

    def get_fine_grained_embedding(self, tensor_flattened, target_shape):
        """Per-sample scatter of node embeddings back to (B, L, ENC_IN) (fixes cross-sample misalignment, see header)."""
        B, L, E = target_shape.shape
        nd = max(1, int(tensor_flattened.shape[-1] * self.scale))
        src = tensor_flattened[:, :, :nd]
        mask = target_shape > 0
        counts = mask.reshape(B, -1).sum(1)
        steps = torch.arange(src.shape[1], device=src.device).expand(B, -1)
        result = torch.zeros((B, L, E, nd), dtype=src.dtype, device=src.device)
        result[mask] = src[steps < counts.unsqueeze(-1)]
        return result.permute(0, 2, 1, 3).reshape(B, E, L * nd)


def hyper_forward(encoder, learner, x, x_mark, x_mask, mode, y=None, y_mark=None, y_mask=None):
    """x:[B,L1,E] values (0 where unobserved), x_mark:[B,L1,1], x_mask:[B,L1,E] float 0/1.
    forecast: y_mark/y_mask give query steps (values unknown). impute: y_mask marks masked target cells within x steps.
    Returns nodes, temporal, variable, time/variable indices (flattened), the full step mask and its shape."""
    if mode == 'forecast':
        x_y_mark = torch.cat([x_mark, y_mark], 1)
        x_L = torch.cat([x, torch.zeros_like(y_mask)], 1)
        x_y_mask = torch.cat([x_mask, y_mask], 1)
        y_mask_L = torch.cat([torch.zeros_like(x_mask), y_mask], 1)
    elif mode == 'impute':
        x_y_mark, x_L, x_y_mask, y_mask_L = x_mark, x * x_mask, x_mask + y_mask, y_mask
    elif mode == 'encode':
        x_y_mark, x_L, x_y_mask, y_mask_L = x_mark, x * x_mask, x_mask, torch.zeros_like(x_mask)
    else:
        raise ValueError(mode)
    if bool((x_y_mask > 1).any()):
        raise ValueError('input and target cells overlap')
    B, L, E = x_L.shape
    time_idx = torch.cumsum(torch.ones_like(x_L).to(torch.int64), dim=1) - 1
    var_idx = torch.cumsum(torch.ones_like(x_L).to(torch.int64), dim=-1) - 1
    nmax = int(x_y_mask.sum((1, 2)).max())
    flat = lambda t: pad_and_flatten(t, x_y_mask, nmax)  # noqa: E731
    xf, mf, yf, tf, vf = flat(x_L), flat(x_y_mask), flat(y_mask_L), flat(time_idx).long(), flat(var_idx).long()
    nodes, temporal, variable, tim, vim = encoder(xf, mf, yf, x_y_mark, vf, tf, nmax)
    nodes, temporal, variable = learner(nodes, temporal, variable, tf, vf, tim, vim, mf, x_y_mask, yf)
    return {'nodes': nodes, 'temporal': temporal, 'variable': variable, 'time_idx': tf, 'var_idx': vf,
            'node_mask': mf, 'step_mask': x_y_mask, 'shape': (B, L, E)}


def decode(decoder, out):
    D = out['nodes'].shape[-1]
    feats = torch.cat([out['nodes'], out['temporal'].gather(1, _rep_last(out['time_idx'], D)),
                       out['variable'].gather(1, _rep_last(out['var_idx'], D))], -1)
    return unpad_and_reshape(decoder(feats).squeeze(-1), out['step_mask'], out['shape'])        # [B, L, E]
