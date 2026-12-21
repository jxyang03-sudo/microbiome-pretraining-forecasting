"""M2 (unchanged) and TPG with a cohort-specific patch width, behind one factory.

Model time is (day + offset) / denominator * 60, so the division by 60 inside both architectures yields the
cohort-level normalised time; it is applied once, in cohorts.model_time.
TPGEncoder repeats the frozen adapter with the patch width as a parameter (width 8 reproduces it exactly, tested).
"""
import math

import torch
from torch import nn

from benchmarks.hmp2_pretrain_v1.models import Net, _seeded
from benchmarks.tpatchgnn_pilot_v1.models import GRID, HEADS, HID, NODE, TE, Decoder, GCN, PositionalEncoding

MODELS = ("M2", "TPG")


class TPGEncoder(nn.Module):
    def __init__(self, n_features, width):
        super().__init__()
        self.F, self.P, self.width = n_features, int(math.ceil(GRID / width)), float(width)
        self.te_scale, self.te_periodic = nn.Linear(1, 1), nn.Linear(1, TE - 1)
        in_dim, self.ttcn_dim = 1 + TE, HID - 1
        self.filters = nn.Sequential(nn.Linear(in_dim, self.ttcn_dim), nn.ReLU(),
                                     nn.Linear(self.ttcn_dim, self.ttcn_dim), nn.ReLU(),
                                     nn.Linear(self.ttcn_dim, in_dim * self.ttcn_dim))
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

    def window(self, t):
        """Left-closed right-open patches; everything from the last edge on falls into the last patch."""
        return torch.clamp((t / self.width).floor().long(), 0, self.P - 1)

    def forward(self, b):
        vals, cm, vm, t = b["values"], b["cell_mask"], b["visit_mask"].float(), b["times"]
        B, V, F = vals.shape
        P = self.P
        win = self.window(t)                                                                # (B, V)
        m = (cm * vm.unsqueeze(-1)).permute(0, 2, 1)                                        # (B, F, V)
        tt = (t / GRID).unsqueeze(-1)
        x = torch.cat([vals.permute(0, 2, 1).unsqueeze(-1), self.te(tt).unsqueeze(1).expand(B, F, V, TE)], -1)
        x = x * m.unsqueeze(-1)
        # Each visit lies in exactly one patch, so its filter is computed once and the softmax is taken over the
        # visits of the same patch. Same arithmetic as the frozen adapter, without the factor P (tested).
        filt = self.filters(x) * m.unsqueeze(-1) + (1 - m.unsqueeze(-1)) * (-1e8)           # (B, F, V, C)
        c = filt.shape[-1]
        idx = win.view(B, 1, V, 1).expand(B, F, V, c)
        top = torch.full((B, F, P, c), float("-inf"), dtype=filt.dtype).scatter_reduce(2, idx, filt.detach(), "amax")
        e = torch.exp(filt - top.gather(2, idx))
        total = torch.zeros(B, F, P, c, dtype=filt.dtype).scatter_add(2, idx, e)
        w = (e / total.gather(2, idx)).view(B, F, V, self.ttcn_dim, 1 + TE)
        part = (x.unsqueeze(-2) * w).sum(-1)                                                # (B, F, V, HID - 1)
        h = torch.zeros(B, F, P, self.ttcn_dim, dtype=filt.dtype).scatter_add(
            2, win.view(B, 1, V, 1).expand(B, F, V, self.ttcn_dim), part)
        seen = torch.zeros(B, F, P, dtype=filt.dtype).scatter_add(2, win.view(B, 1, V).expand(B, F, V), m)
        h = torch.cat([torch.relu(h + self.T_bias), (seen > 0).to(filt.dtype).unsqueeze(-1)], -1)
        x = self.tf(self.pe(h.reshape(B * F, P, HID))).view(B, F, P, HID)
        n1 = self.nodevec1.view(1, 1, F, NODE).expand(B, P, F, NODE)
        n2 = self.nodevec2.view(1, 1, NODE, F).expand(B, P, NODE, F)
        xp = x.permute(0, 2, 1, 3)
        n1 = n1 + self.gate1(torch.cat([xp, n1], -1)) * self.lin1(xp)
        n2 = n2 + (self.gate2(torch.cat([xp, n2.permute(0, 1, 3, 2)], -1)) * self.lin2(xp)).permute(0, 1, 3, 2)
        adp = torch.softmax(torch.relu(n1 @ n2), -1)
        x = self.gcn(x.permute(0, 3, 1, 2), adp).permute(0, 2, 3, 1)
        return self.agg(x.reshape(B, F, P * HID))


class NetTPG(nn.Module):
    kind = "TPG"

    def __init__(self, n_features, seeds, width):
        super().__init__()
        self.encoder = _seeded(seeds["encoder"], lambda: TPGEncoder(n_features, width))
        self.heads = _seeded(seeds["head"], lambda: nn.ModuleDict({"forecast": Decoder()}))
        self.pretext = _seeded(seeds["pretext"], lambda: nn.ModuleDict({"p1": Decoder(), "p2": Decoder()}))

    def encoder_state(self):
        return {k: v.detach().clone() for k, v in self.encoder.state_dict().items()}

    def load_encoder_state(self, state):
        self.encoder.load_state_dict(state, strict=True)

    def _query(self, mod, b, times):
        return mod(self.encoder(b), self.encoder.te((times / GRID).unsqueeze(-1)))

    def forecast(self, b, head="forecast"):
        return self._query(self.heads["forecast"] if head == "forecast" else self.pretext["p2"], b, b["q_times"])

    def p2(self, b):
        return self.forecast(b, head="p2")

    def p1(self, b):
        return self._query(self.pretext["p1"], b, b["times"])


def make(model, n_features, seeds, width):
    if model == "M2":
        return Net("M2", n_features, seeds)
    if model == "TPG":
        return NetTPG(n_features, seeds, width)
    raise ValueError(model)


def pretrain_seeds(model, repeat):
    base = 2026113000 + 1000 * MODELS.index(model) + 10 * repeat
    return {"encoder": base + 1, "head": base + 2, "pretext": base + 3, "train": base + 4}


def downstream_seeds(model, r, f, repeat):
    """Paired with the pretraining repeat: Scratch and every arm of one repeat share this stream."""
    base = 5000000 + 1000000 * MODELS.index(model) + 100000 * r + 10000 * f + 1000 * repeat
    return {"encoder": base + 1, "head": base + 2, "pretext": base + 3, "base": base}


def parameter_counts(net):
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    return {"encoder": count(net.encoder), "downstream_heads": count(net.heads), "pretext_heads": count(net.pretext)}
