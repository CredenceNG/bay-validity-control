"""The 1995 validity-control algorithm (Fig. 2 of the paper) on Table 1.

Stages: detection (blocks 5-6), localisation to the nearest tabulated set
(blocks 7-9), stratification of tied candidates by prior error probabilities
(block 9), and correction by the most probable replacement value (block 10).
"""

from dataclasses import dataclass, field

from .bay import ANALOG, TABLE_1, VARIABLES


@dataclass
class Hypothesis:
    set_number: int          # 1-based column of Table 1
    suspects: tuple          # variables whose measured value differs from the set
    score: float = 1.0       # product of prior error probabilities of the suspects


@dataclass
class Result:
    blocked: bool = False
    valid: bool = False
    matched_set: int | None = None
    distance: int | None = None
    hypotheses: list = field(default_factory=list)   # ranked, most probable first
    corrected: dict | None = None


def differing(measured, tabulated):
    return tuple(v for v, m, t in zip(VARIABLES, measured, tabulated) if m != t)


def detect(measured, table=TABLE_1):
    """Blocks 5-6: element-by-element comparison with every tabulated set."""
    for j, row in enumerate(table, start=1):
        if tuple(measured) == row:
            return j
    return None


def localise(measured, table=TABLE_1):
    """Blocks 7-9: the tabulated sets that differ least from the measured one."""
    suspects = [(j, differing(measured, row)) for j, row in enumerate(table, start=1)]
    d_min = min(len(s) for _, s in suspects)
    return d_min, [Hypothesis(j, s) for j, s in suspects if len(s) == d_min]


def stratify(hypotheses, p_error):
    """Block 9: rank tied candidates by a priori error probabilities.

    p_error maps each variable to its prior probability of being wrong.
    A candidate's score is the product over its suspect variables, which is
    proportional to its posterior when errors are rare and independent.
    The sort is stable, so equal scores keep Table 1 order.
    """
    for h in hypotheses:
        score = 1.0
        for v in h.suspects:
            score *= p_error[v]
        h.score = score
    return sorted(hypotheses, key=lambda h: -h.score)


def correct(measured, hypothesis, last_valid=None, table=TABLE_1):
    """Block 10: replacement values.

    Discrete variables are flipped. Analog variables take the last valid
    reading if one is given, otherwise the tabulated present/absent value.
    """
    row = table[hypothesis.set_number - 1]
    out = dict(zip(VARIABLES, measured))
    for v in hypothesis.suspects:
        if v in ANALOG and last_valid and v in last_valid:
            out[v] = last_valid[v]
        else:
            out[v] = row[VARIABLES.index(v)]
    return out


def run(measured, p_error=None, open_circuit=False, last_valid=None):
    """One polling cycle of the algorithm in Fig. 2."""
    if open_circuit:                      # blocks 3-4
        return Result(blocked=True)
    j = detect(measured)
    if j is not None:                     # block 6, yes -> block 12
        return Result(valid=True, matched_set=j, distance=0)
    d, hyps = localise(measured)
    p_error = p_error or {v: 1.0 for v in VARIABLES}
    hyps = stratify(hyps, p_error)
    return Result(
        distance=d,
        hypotheses=hyps,
        corrected=correct(measured, hyps[0], last_valid),
    )
