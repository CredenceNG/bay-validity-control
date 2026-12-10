"""Synthetic continuous telemetry for the bay, with injected signalling and measurement faults.

Every modelling choice here is an assumption, stated so it can be argued with:

* Dead band alpha = 10 A. A healthy ammeter on a dead circuit reads interference
  of a few amperes, |N(0, 2 A)|.
* An energised line carries a balanced load drawn log-uniformly from 30 A to
  1200 A, with 3 % phase unbalance, or is unloaded (0 A) with probability 0.15.
* Switch states are uniform over the 16 combinations.
* Each sample has 0, 1 or 2 faults (probabilities 0.3, 0.4, 0.3), on variables
  chosen uniformly. Every fault flips the one-bit value, so the truth table
  sees exactly the same faults the GNN sees:
    - switch fault: the reported position is wrong;
    - ammeter fault on a live phase: the meter reads dead, |N(0, 2 A)|;
    - ammeter fault on a dead phase: spurious pickup, uniform 12 A to 50 A.
"""

import numpy as np

from .bay import VARIABLES, energised

ALPHA = 10.0
NOISE_FLOOR = 2.0
LOAD_MIN, LOAD_MAX = 30.0, 1200.0
P_UNLOADED = 0.15
UNBALANCE = 0.03
PICKUP = (12.0, 50.0)
P_NFAULTS = (0.3, 0.4, 0.3)


def sample(n, seed=0):
    """Return readings (n, 3) in amperes, reported switches (n, 4), fault mask (n, 7)."""
    rng = np.random.default_rng(seed)
    sw_true = rng.integers(0, 2, size=(n, 4))
    live = np.array([energised(*s) for s in sw_true])
    load = np.exp(rng.uniform(np.log(LOAD_MIN), np.log(LOAD_MAX), size=n))
    load = np.where(live & (rng.random(n) > P_UNLOADED), load, 0.0)
    i_true = load[:, None] * (1 + UNBALANCE * rng.standard_normal((n, 3)))
    i_true = np.clip(i_true, 0, None)

    readings = i_true * (1 + 0.005 * rng.standard_normal((n, 3)))
    readings = readings + np.abs(NOISE_FLOOR * rng.standard_normal((n, 3)))
    sw_rep = sw_true.copy()

    faults = np.zeros((n, 7), dtype=np.int64)
    n_faults = rng.choice(3, size=n, p=P_NFAULTS)
    for k in range(n):
        for v in rng.choice(7, size=n_faults[k], replace=False):
            faults[k, v] = 1
            if v < 3:                                   # ammeter
                if i_true[k, v] > ALPHA:
                    readings[k, v] = abs(NOISE_FLOOR * rng.standard_normal())
                else:
                    readings[k, v] = rng.uniform(*PICKUP)
            else:                                       # switch
                sw_rep[k, v - 3] ^= 1
    return readings, sw_rep, faults


def to_bits(readings, sw_rep):
    """The 1995 one-bit encoding: rule (2) for ammeters, rule (1) for switches."""
    return np.concatenate([(readings > ALPHA).astype(int), sw_rep], axis=1)


assert len(VARIABLES) == 7
