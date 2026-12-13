"""Classical baseline: normalised Lagrange multipliers and normalised residuals.

This is the topology-error identification method of Clements and Simoes-Costa
(1998), in the implicit-model form tested by Zhu and Abur (PSERC report 05-57,
2005), cut down to the one bay of Fig. 1.

Model. With only phase-current meters in the bay, the estimator works on flows.
The states are the currents through the two busbar disconnectors, f2 (QS2) and
f3 (QS3). Kirchhoff's current law carries their sum through Q1 and QS1 to the
line, so each phase meter measures I = f2 + f3. A switch signalled open adds
the constraint "no current through me":

    QS2 open: f2 = 0      QS3 open: f3 = 0      Q1 or QS1 open: f2 + f3 = 0

A switch signalled closed adds no constraint. In the full method a closed
breaker means zero voltage across it, but the bay has no voltage measurements,
so that constraint carries no information here. This is a real limit of the
classical method on this bay, not a simplification of convenience: a switch
reported closed that is really open can only be seen through the current it
fails to carry, and an unloaded line carries none either way.

Procedure (largest normalised residual or multiplier, removed one at a time):
  1. Solve the constrained weighted least squares problem.
  2. Normalise every residual and every multiplier by its standard deviation.
  3. If the largest is below 3.0, stop.
  4. Otherwise blame its owner: drop that meter, or drop that switch's
     constraint (the switch is declared really closed), and go back to 1.

Q1 and QS1 give the same constraint, so they always get equal multipliers.
That is the "critical pair" of Zhu and Abur: detectable, not identifiable.
Ties are broken in variable order (Q1 before QS1) and counted.

Python notes for a Java / Node reader
-------------------------------------
* numpy ("np") is Python's matrix library. An np.array is an n-dimensional
  array of numbers, and operations on it work on every element at once,
  without writing a loop: z * 2 doubles every element.
* "@" between two numpy arrays is matrix multiplication. "*" is element by
  element. ".T" is the transpose.
* np.linalg.pinv is the pseudo-inverse: the inverse when the matrix has one,
  and the best least-squares substitute when it does not.
"""

from dataclasses import dataclass, field

import numpy as np

from .bay import VARIABLES

THRESHOLD = 3.0         # a normalised value above this means "suspect"
SIGMA_FLOOR = 2.0       # amperes: interference on a dead phase
SIGMA_REL = 0.03        # phase unbalance, as a share of the reading

# One constraint row per switch, on the state vector (f2, f3), when the switch
# is signalled open. For example QS2 open means 1*f2 + 0*f3 = 0.
SWITCH_ROWS = {
    "Q1": (1.0, 1.0),
    "QS1": (1.0, 1.0),
    "QS2": (1.0, 0.0),
    "QS3": (0.0, 1.0),
}
SWITCHES = ["Q1", "QS1", "QS2", "QS3"]   # order of the reported switch bits
METERS = ["Aa", "Ab", "Ac"]              # order of the three readings

TINY = 1e-12            # below this a standard deviation counts as zero


@dataclass
class NLMResult:
    """What the classical test decided for one snapshot."""
    suspects: list = field(default_factory=list)   # names blamed, in the order they were blamed
    tied_steps: int = 0                            # steps where the largest value was tied
    steps: list = field(default_factory=list)      # (name, normalised value) for each step


def _null_space(constraint_matrix):
    """Directions of the state (f2, f3) that the open switches still allow.

    Uses the singular value decomposition (SVD), the standard way to find a
    null space. If no switch is open, every direction is allowed.
    """
    if len(constraint_matrix) == 0:
        return np.eye(2)                                   # 2x2 identity: both directions free

    # svd returns three results; we need only the second and third.
    _unused, singular_values, right_vectors = np.linalg.svd(constraint_matrix)
    rank = 0
    for value in singular_values:
        if value > 1e-9:
            rank = rank + 1
    # The right singular vectors after the first "rank" ones span the null space.
    free_directions = right_vectors[rank:]                 # rows from index rank onwards
    return free_directions.T                               # as columns


def _normalised_values(z, sigma, meters, constraints):
    """One constrained weighted-least-squares solve.

    z:           the three readings (a numpy array of amperes)
    sigma:       each reading's standard deviation (numpy array)
    meters:      indexes (0, 1, 2) of the meters still in use
    constraints: names of the switches whose "open" constraint is still in use
    Returns a dict of name -> normalised value, for every meter and constraint
    still in use. Large values point to the culprit.
    """
    number_of_meters = len(meters)

    # Every meter measures f2 + f3, so each row of H is (1, 1).
    H = np.ones((number_of_meters, 2))
    # sigma[meters] picks out the entries listed in "meters" (numpy indexing by a list).
    W = np.diag(1.0 / sigma[meters] ** 2)        # weights: trust precise meters more
    R = np.diag(sigma[meters] ** 2)              # measurement error covariance
    readings = z[meters]

    # One row per active constraint; reshape(-1, 2) keeps a 0 x 2 shape when there are none.
    rows = []
    for switch_name in constraints:
        rows.append(SWITCH_ROWS[switch_name])
    C = np.array(rows).reshape(-1, 2)

    N = _null_space(C)

    # Residual operator: residuals r = S @ readings. The pseudo-inverse copes
    # with an unobservable split between f2 and f3 (both bus disconnectors closed).
    HN = H @ N
    has_free_direction = N.shape[1] > 0          # .shape is the array's size, like (rows, columns)
    if has_free_direction:
        G = HN.T @ W @ HN
        S = np.eye(number_of_meters) - HN @ np.linalg.pinv(G) @ HN.T @ W
    else:
        S = np.eye(number_of_meters)             # nothing to estimate: residual = reading
    residuals = S @ readings
    residual_covariance = S @ R @ S.T

    values = {}

    # Normalised residual for each meter: residual divided by its standard deviation.
    for position in range(number_of_meters):
        meter_index = meters[position]
        variance = residual_covariance[position, position]
        standard_deviation = np.sqrt(max(variance, 0.0))
        if standard_deviation > TINY:
            values[METERS[meter_index]] = abs(residuals[position]) / standard_deviation
        else:
            values[METERS[meter_index]] = 0.0

    # Normalised Lagrange multiplier for each active switch constraint.
    if len(C) > 0:
        # Stationarity: H' W r = C' lambda  ->  lambda = (C C')^+ C H' W r  (minimum norm).
        A = np.linalg.pinv(C @ C.T) @ C @ H.T @ W @ S
        multipliers = A @ readings
        multiplier_covariance = A @ R @ A.T
        for position in range(len(constraints)):
            switch_name = constraints[position]
            variance = multiplier_covariance[position, position]
            standard_deviation = np.sqrt(max(variance, 0.0))
            if standard_deviation > TINY:
                values[switch_name] = abs(multipliers[position]) / standard_deviation
            else:
                values[switch_name] = 0.0

    return values


def run(readings, reported, threshold=THRESHOLD, sigma_rel=SIGMA_REL):
    """Identify suspects for one bay snapshot.

    readings:  the three phase currents in amperes.
    reported:  the reported switch bits, in the order Q1, QS1, QS2, QS3.
    sigma_rel: meter error as a share of the reading, on top of SIGMA_FLOOR.
    """
    z = np.asarray(readings, dtype=float)            # make sure it is a numpy array of floats
    sigma = SIGMA_FLOOR + sigma_rel * np.abs(z)      # element by element, for all three meters

    meters = [0, 1, 2]                               # all three meters start in use

    # Every switch reported open contributes a constraint.
    constraints = []
    for position in range(len(SWITCHES)):
        if reported[position] == 0:
            constraints.append(SWITCHES[position])

    result = NLMResult()

    while len(meters) > 0:
        values = _normalised_values(z, sigma, meters, constraints)

        # The candidates, in VARIABLES order, so ties go to the earlier variable.
        candidates = []
        for name in VARIABLES:
            if name in values:
                candidates.append(name)

        # Find the largest value. Strict ">" keeps the first one on a tie.
        best = candidates[0]
        for name in candidates[1:]:
            if values[name] > values[best]:
                best = name
        top = values[best]

        if top < threshold:
            break                                    # nothing left that looks wrong

        # Count how many candidates share the top value (a tie).
        tolerance = 1e-6 * max(top, 1.0)
        number_at_top = 0
        for name in candidates:
            if abs(values[name] - top) < tolerance:
                number_at_top = number_at_top + 1
        if number_at_top > 1:
            result.tied_steps = result.tied_steps + 1

        # Blame the culprit and remove it before the next solve.
        result.steps.append((best, round(float(top), 2)))
        result.suspects.append(best)
        if best in METERS:
            meters.remove(METERS.index(best))         # drop that meter
        else:
            constraints.remove(best)                  # the switch is declared really closed

    return result


def mask(result):
    """The result as seven 0/1 flags in VARIABLES order (1 = blamed)."""
    flags = []
    for name in VARIABLES:
        if name in result.suspects:
            flags.append(1)
        else:
            flags.append(0)
    return np.array(flags, dtype=int)
