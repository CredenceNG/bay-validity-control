"""The switchgear bay of Fig. 1 in Anishchenko and Sule (1995).

One circuit breaker Q1, a line disconnector QS1, two bus disconnectors QS2 and
QS3 on a double busbar, and three phase ammeters PAa, PAb, PAc on the bay.

Each variable is one bit:
    switches  K = 1 closed, 0 open                       (rule 1 in the paper)
    ammeters  A = 1 if the reading exceeds the dead band  (rule 2 in the paper)
"""

from itertools import product

# Variable order follows the rows of Table 1.
VARIABLES = ("Aa", "Ab", "Ac", "Q1", "QS1", "QS2", "QS3")
ANALOG = ("Aa", "Ab", "Ac")
DISCRETE = ("Q1", "QS1", "QS2", "QS3")

# Table 1, transcribed column by column from the paper (sets 1 to 19).
# Each tuple is (Aa, Ab, Ac, Q1, QS1, QS2, QS3).
_ROWS = {
    "Aa":  "1110000000000000000",
    "Ab":  "1110000000000000000",
    "Ac":  "1110000000000000000",
    "Q1":  "1111000011110000111",
    "QS1": "1111111100000000111",
    "QS2": "1011101010101010010",
    "QS3": "1101110011001100100",
}
TABLE_1 = tuple(
    tuple(int(_ROWS[v][j]) for v in VARIABLES) for j in range(19)
)


def energised(q1: int, qs1: int, qs2: int, qs3: int) -> bool:
    """Load current can flow only through Q1 and QS1 and at least one bus disconnector."""
    return bool(q1 and qs1 and (qs2 or qs3))


def is_consistent(state) -> bool:
    """Technological consistency of one 7-bit set.

    Current present needs a closed path. Current absent is always possible
    (an unloaded line). Open-phase operation, where the three phases
    disagree, is excluded as abnormal, as in the paper.
    """
    aa, ab, ac, q1, qs1, qs2, qs3 = state
    if not (aa == ab == ac):
        return False
    if aa == 1:
        return energised(q1, qs1, qs2, qs3)
    return True


def all_states():
    """All 2^(nK + nA) = 128 combinations (expression 3 in the paper)."""
    return list(product((0, 1), repeat=len(VARIABLES)))


def consistent_states():
    """The truth table derived from the topology rather than transcribed."""
    return [s for s in all_states() if is_consistent(s)]


def as_dict(state):
    return dict(zip(VARIABLES, state))
