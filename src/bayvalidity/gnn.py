"""A small message-passing graph neural network over the bay of Fig. 1.

The graph is the physical scheme, not the truth table. Nodes are the five
electrical nodes (busbar 1, busbar 2, the junction under QS2/QS3, the node
between Q1 and QS1, the outgoing line), the four switches, and the three
ammeters, which hang on the Q1-QS1 node. Each switch and ammeter node gets a
fault probability.

Nothing in the model enumerates states, so the same weights can run on a
graph with more bays; the table, by contrast, grows as 2^(nK + nA).

Python notes for a Java / Node reader
-------------------------------------
* torch (PyTorch) is the neural-network library. A "tensor" is its array type,
  like a numpy array that can also work out gradients for training.
* A model is a class that extends nn.Module. The constructor (__init__) creates
  the layers; forward() says how data flows through them. Calling model(x)
  runs forward(x).
* nn.Linear(a, b) is a layer of b neurons, each taking a weighted sum of a
  inputs plus a bias. nn.ReLU() sets negative values to zero.
* "self" is Python's "this", and is written out as the first parameter of
  every method.
* Shapes: (batch, nodes, hidden) means: for each snapshot in the batch, for
  each of the 12 nodes, a list of 64 numbers describing that node.
"""

import numpy as np
import torch
from torch import nn

from .simulate import ALPHA

# Node numbers. This one line assigns 0, 1, ... 11 to the twelve names in order,
# like an enum in Java.
B1, B2, J, M, L, QS2, QS3, Q1, QS1, PAA, PAB, PAC = range(12)
N_NODES = 12

# The wiring of the bay: each pair is one connection.
EDGES = [
    (B1, QS2), (QS2, J),        # busbar 1 through QS2 to the junction
    (B2, QS3), (QS3, J),        # busbar 2 through QS3 to the junction
    (J, Q1), (Q1, M),           # junction through the breaker Q1 to node M
    (M, QS1), (QS1, L),         # node M through QS1 to the line
    (PAA, M), (PAB, M), (PAC, M),   # the three ammeters measure at node M
]

# The nodes whose signals we judge, in VARIABLES order: Aa, Ab, Ac, Q1, QS1, QS2, QS3.
VAR_NODES = [PAA, PAB, PAC, Q1, QS1, QS2, QS3]
# The switch nodes in the order of the reported switch columns (Q1, QS1, QS2, QS3).
SWITCH_NODES = [Q1, QS1, QS2, QS3]
# The type of each node: 0 = bus/electrical point, 1 = disconnector, 2 = breaker, 3 = ammeter.
TYPE = {B1: 0, B2: 0, J: 0, M: 0, L: 0,
        QS1: 1, QS2: 1, QS3: 1,
        Q1: 2,
        PAA: 3, PAB: 3, PAC: 3}

# Each node starts with 7 numbers:
#   slots 0-3: its type as a "one-hot" code (a 1 in the slot for its type, 0 elsewhere)
#   slot 4:    reported closed (switches only)
#   slot 5:    log(1 + current / 10 A)  (ammeters only; squeezes 0-1200 A onto a small scale)
#   slot 6:    the 1995 bit, current above 10 A (ammeters only)
N_FEAT = 7


def adjacency():
    """A 12 x 12 table of who is connected to whom: 1 if connected, 0 if not."""
    a = torch.zeros(N_NODES, N_NODES)
    for edge in EDGES:
        i = edge[0]
        j = edge[1]
        a[i, j] = 1.0
        a[j, i] = 1.0           # connections work both ways
    return a


def features(readings, sw_rep):
    """Build the starting 7 numbers for every node of every snapshot.

    readings: (n, 3) currents in amperes.  sw_rep: (n, 4) reported switch bits.
    Returns a tensor of shape (n, 12, 7).
    """
    n = len(readings)
    x = np.zeros((n, N_NODES, N_FEAT), dtype=np.float32)

    # Slots 0-3: the node type, the same for every snapshot.
    # x[:, node, slot] means "this node and slot, in every snapshot at once".
    for node in TYPE:
        node_type = TYPE[node]
        x[:, node, node_type] = 1.0

    # Slot 4: reported switch position.
    for column in range(len(SWITCH_NODES)):
        node = SWITCH_NODES[column]
        x[:, node, 4] = sw_rep[:, column]

    # Slots 5 and 6: the ammeter readings.
    ammeter_nodes = (PAA, PAB, PAC)
    for column in range(len(ammeter_nodes)):
        node = ammeter_nodes[column]
        current = readings[:, column]
        x[:, node, 5] = np.log1p(current / ALPHA)      # log1p(v) = log(1 + v)
        x[:, node, 6] = current > ALPHA                # True/False stored as 1.0/0.0

    return torch.from_numpy(x)                        # numpy array -> torch tensor


class BayGNN(nn.Module):
    """The network: an input layer, 6 rounds of message passing, and an output head."""

    def __init__(self, hidden=64, layers=6):
        super().__init__()                           # like super() in a Java constructor

        # The connection table, stored with the model (a "buffer": saved, but not trained).
        self.register_buffer("adj", adjacency())

        # Input layer: 7 starting numbers -> 64-number description of each node.
        self.inp = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.ReLU())

        # One message-passing block per round. Each takes 128 numbers (the node's
        # own 64 plus the 64 gathered from its neighbours) and returns 64.
        # nn.ModuleList is a list of layers that PyTorch knows to train.
        message_blocks = []
        for _ in range(layers):                      # "_" = a loop variable we do not use
            block = nn.Sequential(
                nn.Linear(2 * hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
            )
            message_blocks.append(block)
        self.msg = nn.ModuleList(message_blocks)

        # One normalisation per round, to keep the numbers in a stable range.
        norm_layers = []
        for _ in range(layers):
            norm_layers.append(nn.LayerNorm(hidden))
        self.norm = nn.ModuleList(norm_layers)

        # Output head: node's own 64 + whole-bay summary 64 -> one number.
        self.head = nn.Sequential(
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        """x: (batch, 12, 7) starting features. Returns (batch, 7) fault scores."""
        # Step 1: each node's 7 numbers become a 64-number description.
        h = self.inp(x)                                       # (batch, 12, 64)

        # Step 2: six rounds of message passing.
        for round_number in range(len(self.msg)):
            message_block = self.msg[round_number]
            norm_layer = self.norm[round_number]

            # Gather: each node adds up its neighbours' descriptions.
            # adj (12 x 12) times h: row i of adj picks out node i's neighbours.
            # einsum spells out the sum:  gathered[b, i, :] = sum over j of adj[i, j] * h[b, j, :]
            gathered = torch.einsum("ij,bjh->bih", self.adj, h)   # (batch, 12, 64)

            # Combine: put own and gathered side by side (128 numbers) and pass through the block.
            combined = torch.cat([h, gathered], dim=-1)           # dim=-1: join along the last axis
            update = message_block(combined)                      # (batch, 12, 64)

            # Update: add to the old description (a "residual"), then normalise.
            h = norm_layer(h + update)

        # Step 3: a whole-bay summary, the average over the 12 nodes, given to every node.
        summary = h.mean(dim=1, keepdim=True)                 # (batch, 1, 64)
        summary = summary.expand_as(h)                        # copied to all 12 nodes: (batch, 12, 64)

        # Step 4: each node's own description + the summary -> one score per node.
        both = torch.cat([h, summary], dim=-1)                # (batch, 12, 128)
        scores = self.head(both)                              # (batch, 12, 1)
        scores = scores.squeeze(-1)                           # drop the last size-1 axis: (batch, 12)

        # Keep only the 7 nodes that carry signals, in VARIABLES order.
        # These are "logits": a sigmoid turns each into a probability that the signal is wrong.
        return scores[:, VAR_NODES]                           # (batch, 7)
