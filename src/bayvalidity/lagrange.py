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
"""

from dataclasses import dataclass, field

import numpy as np

from .bay import VARIABLES

THRESHOLD = 3.0
SIGMA_FLOOR = 2.0       # amperes: interference on a dead phase
SIGMA_REL = 0.03        # phase unbalance, as a share of the reading

# constraint rows on the state (f2, f3), one per switch, in VARIABLES order
SWITCH_ROWS = {"Q1": (1.0, 1.0), "QS1": (1.0, 1.0), "QS2": (1.0, 0.0), "QS3": (0.0, 1.0)}
SWITCHES = ["Q1", "QS1", "QS2", "QS3"]
METERS = ["Aa", "Ab", "Ac"]


@dataclass
class NLMResult:
    suspects: list = field(default_factory=list)   # in the order they were blamed
    tied_steps: int = 0                            # steps where the largest value was tied
    steps: list = field(default_factory=list)      # (name, normalised value) per step


def _normalised(z, sigma, meters, constraints):
    """One constrained WLS solve. Returns {name: normalised value}."""
    n_m = len(meters)
    H = np.ones((n_m, 2))
    W = np.diag(1.0 / sigma[meters] ** 2)
    R = np.diag(sigma[meters] ** 2)
    zz = z[meters]
    C = np.array([SWITCH_ROWS[s] for s in constraints]).reshape(-1, 2)

    # null space of the constraints: the states the open switches still allow
    if len(C):
        _, s, vt = np.linalg.svd(C)
        rank = int((s > 1e-9).sum())
        N = vt[rank:].T
    else:
        N = np.eye(2)

    # residual operator r = S z (pseudo-inverse covers unobservable splits)
    HN = H @ N
    G = HN.T @ W @ HN
    S = np.eye(n_m) - HN @ np.linalg.pinv(G) @ HN.T @ W if N.shape[1] else np.eye(n_m)
    r = S @ zz
    cov_r = S @ R @ S.T

    out = {}
    for i, m in enumerate(meters):
        sd = np.sqrt(max(cov_r[i, i], 0.0))
        out[METERS[m]] = abs(r[i]) / sd if sd > 1e-12 else 0.0

    if len(C):
        # stationarity: H' W r = C' lam  ->  lam = (C C')^+ C H' W r   (minimum norm)
        A = np.linalg.pinv(C @ C.T) @ C @ H.T @ W @ S
        lam = A @ zz
        cov_l = A @ R @ A.T
        for j, sw in enumerate(constraints):
            sd = np.sqrt(max(cov_l[j, j], 0.0))
            out[sw] = abs(lam[j]) / sd if sd > 1e-12 else 0.0
    return out


def run(readings, reported, threshold=THRESHOLD, sigma_rel=SIGMA_REL):
    """Identify suspects for one bay snapshot.

    readings: three phase currents in amperes. reported: Q1, QS1, QS2, QS3 bits.
    sigma_rel: meter error as a share of the reading, on top of SIGMA_FLOOR.
    """
    z = np.asarray(readings, dtype=float)
    sigma = SIGMA_FLOOR + sigma_rel * np.abs(z)
    meters = [0, 1, 2]
    constraints = [s for s, b in zip(SWITCHES, reported) if b == 0]
    res = NLMResult()
    while meters:
        vals = _normalised(z, sigma, meters, constraints)
        order = [v for v in VARIABLES if v in vals]
        best = max(order, key=lambda v: vals[v])          # first in VARIABLES order on a tie
        top = vals[best]
        if top < threshold:
            break
        if sum(abs(vals[v] - top) < 1e-6 * max(top, 1.0) for v in order) > 1:
            res.tied_steps += 1
        res.steps.append((best, round(float(top), 2)))
        res.suspects.append(best)
        if best in METERS:
            meters.remove(METERS.index(best))
        else:
            constraints.remove(best)
    return res


def mask(result):
    return np.array([v in result.suspects for v in VARIABLES], dtype=int)
