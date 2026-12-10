"""A small message-passing graph neural network over the bay of Fig. 1.

The graph is the physical scheme, not the truth table. Nodes are the five
electrical nodes (busbar 1, busbar 2, the junction under QS2/QS3, the node
between Q1 and QS1, the outgoing line), the four switches, and the three
ammeters, which hang on the Q1-QS1 node. Each switch and ammeter node gets a
fault probability.

Nothing in the model enumerates states, so the same weights can run on a
graph with more bays; the table, by contrast, grows as 2^(nK + nA).
"""

import numpy as np
import torch
from torch import nn

from .simulate import ALPHA

B1, B2, J, M, L, QS2, QS3, Q1, QS1, PAA, PAB, PAC = range(12)
N_NODES = 12
EDGES = [(B1, QS2), (QS2, J), (B2, QS3), (QS3, J), (J, Q1), (Q1, M),
         (M, QS1), (QS1, L), (PAA, M), (PAB, M), (PAC, M)]
# Output order matches bay.VARIABLES: Aa, Ab, Ac, Q1, QS1, QS2, QS3.
VAR_NODES = [PAA, PAB, PAC, Q1, QS1, QS2, QS3]
SWITCH_NODES = [Q1, QS1, QS2, QS3]       # order of the reported switch columns
TYPE = {B1: 0, B2: 0, J: 0, M: 0, L: 0, QS1: 1, QS2: 1, QS3: 1, Q1: 2,
        PAA: 3, PAB: 3, PAC: 3}
N_FEAT = 7   # type one-hot (bus, disconnector, breaker, ammeter), closed, log current, bit


def adjacency():
    a = torch.zeros(N_NODES, N_NODES)
    for i, j in EDGES:
        a[i, j] = a[j, i] = 1.0
    return a


def features(readings, sw_rep):
    """Node features for a batch: readings (n, 3) amperes, sw_rep (n, 4) bits."""
    n = len(readings)
    x = np.zeros((n, N_NODES, N_FEAT), dtype=np.float32)
    for node, t in TYPE.items():
        x[:, node, t] = 1.0
    for col, node in enumerate(SWITCH_NODES):
        x[:, node, 4] = sw_rep[:, col]
    for col, node in enumerate((PAA, PAB, PAC)):
        x[:, node, 5] = np.log1p(readings[:, col] / ALPHA)
        x[:, node, 6] = readings[:, col] > ALPHA
    return torch.from_numpy(x)


class BayGNN(nn.Module):
    def __init__(self, hidden=64, layers=6):
        super().__init__()
        self.register_buffer("adj", adjacency())
        self.inp = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.ReLU())
        self.msg = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            for _ in range(layers)
        )
        self.norm = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.inp(x)                                   # (batch, nodes, hidden)
        for msg, norm in zip(self.msg, self.norm):
            agg = torch.einsum("ij,bjh->bih", self.adj, h)  # sum over neighbours
            h = norm(h + msg(torch.cat([h, agg], dim=-1)))
        g = h.mean(dim=1, keepdim=True).expand_as(h)      # whole-bay context
        logits = self.head(torch.cat([h, g], dim=-1)).squeeze(-1)
        return logits[:, VAR_NODES]                        # (batch, 7) fault logits
