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

Python notes for a Java / Node reader
-------------------------------------
* numpy ("np") works on whole arrays at once. Most lines below build all n
  samples in one go rather than looping, which is far faster in Python.
  Shapes are written (n, 3), meaning n rows and 3 columns.
* rng is a seeded random-number generator, like new java.util.Random(seed):
  the same seed always gives the same data, so results can be reproduced.
  IMPORTANT: the random numbers must be drawn in exactly this order, or the
  data (and every published number) changes. Do not reorder the rng calls.
"""

import numpy as np

from .bay import VARIABLES, energised

ALPHA = 10.0                    # dead band in amperes (the 1995 one-bit threshold)
NOISE_FLOOR = 2.0               # amperes of interference on a dead phase
LOAD_MIN = 30.0                 # smallest simulated load, amperes
LOAD_MAX = 1200.0               # largest simulated load, amperes
P_UNLOADED = 0.15               # chance an energised line carries no load
UNBALANCE = 0.03                # 3 % difference between phases
PICKUP = (12.0, 50.0)           # range of a faulty meter's spurious reading, amperes
P_NFAULTS = (0.3, 0.4, 0.3)     # chance of 0, 1 or 2 faults in one sample


def sample(n, seed=0):
    """Make n synthetic snapshots of the bay.

    Returns three numpy arrays:
      readings (n, 3): the three phase currents in amperes, as reported
      sw_rep   (n, 4): the reported switch bits, in the order Q1, QS1, QS2, QS3
      faults   (n, 7): 1 where a variable is faulty, in VARIABLES order
    """
    rng = np.random.default_rng(seed)

    # The true switch positions: a random 0 or 1 for each of 4 switches, n times.
    sw_true = rng.integers(0, 2, size=(n, 4))

    # Is each snapshot's bay energised? (One True/False per snapshot.)
    live_list = []
    for k in range(n):
        q1 = sw_true[k, 0]
        qs1 = sw_true[k, 1]
        qs2 = sw_true[k, 2]
        qs3 = sw_true[k, 3]
        live_list.append(energised(q1, qs1, qs2, qs3))
    live = np.array(live_list)

    # The load current: log-uniform between LOAD_MIN and LOAD_MAX, so small and
    # large loads are equally represented on a log scale.
    log_load = rng.uniform(np.log(LOAD_MIN), np.log(LOAD_MAX), size=n)
    load = np.exp(log_load)

    # Keep the load only where the bay is live and the line is not unloaded;
    # elsewhere the current is 0. np.where(condition, a, b) picks a or b per element,
    # like condition ? a : b applied to every element.
    loaded = live & (rng.random(n) > P_UNLOADED)
    load = np.where(loaded, load, 0.0)

    # Spread the load over three phases with a small random unbalance.
    # load[:, None] turns the n values into a column so it multiplies each of the 3 phases.
    unbalance = 1 + UNBALANCE * rng.standard_normal((n, 3))
    i_true = load[:, None] * unbalance
    i_true = np.clip(i_true, 0, None)              # currents cannot be negative

    # What a healthy meter reports: 0.5 % gain error, plus a few amperes of interference.
    gain_error = 1 + 0.005 * rng.standard_normal((n, 3))
    readings = i_true * gain_error
    interference = np.abs(NOISE_FLOOR * rng.standard_normal((n, 3)))
    readings = readings + interference

    # Reported switch positions start as the truth; faults will flip some of them.
    sw_rep = sw_true.copy()

    # Inject faults. How many faults in each snapshot: 0, 1 or 2.
    faults = np.zeros((n, 7), dtype=np.int64)
    n_faults = rng.choice(3, size=n, p=P_NFAULTS)
    for k in range(n):
        # Choose which variables are faulty (no repeats).
        faulty_variables = rng.choice(7, size=n_faults[k], replace=False)
        for v in faulty_variables:
            faults[k, v] = 1
            is_ammeter = v < 3                     # variables 0, 1, 2 are the ammeters
            if is_ammeter:
                phase_is_live = i_true[k, v] > ALPHA
                if phase_is_live:
                    # A failed meter on a live phase reads as if dead.
                    readings[k, v] = abs(NOISE_FLOOR * rng.standard_normal())
                else:
                    # A failed meter on a dead phase picks up a spurious current.
                    readings[k, v] = rng.uniform(PICKUP[0], PICKUP[1])
            else:
                # A switch fault: the reported position is the opposite of the truth.
                switch_column = v - 3
                sw_rep[k, switch_column] = 1 - sw_rep[k, switch_column]

    return readings, sw_rep, faults


def to_bits(readings, sw_rep):
    """The 1995 one-bit encoding of a batch of snapshots.

    Ammeters: 1 if the reading is above the dead band (rule 2 in the paper).
    Switches: the reported bit as it is (rule 1).
    Returns an (n, 7) array in VARIABLES order.
    """
    ammeter_bits = (readings > ALPHA).astype(int)   # True/False -> 1/0
    # Join the 3 ammeter columns and 4 switch columns side by side.
    return np.concatenate([ammeter_bits, sw_rep], axis=1)


# A safety check when the module loads: the simulator assumes 7 variables.
assert len(VARIABLES) == 7
