"""The 1995 validity-control algorithm (Fig. 2 of the paper) on Table 1.

Stages: detection (blocks 5-6), localisation to the nearest tabulated set
(blocks 7-9), stratification of tied candidates by prior error probabilities
(block 9), and correction by the most probable replacement value (block 10).

Python notes for a Java / Node reader
-------------------------------------
* "@dataclass" above a class generates the constructor, equals() and
  toString() for you from the listed fields, like a Java record or a Lombok
  @Data class. Hypothesis(5, ("Q1",)) creates one.
* "int | None" in a type hint means "an int, or nothing", like Integer that
  may be null in Java, or number | null in TypeScript. Python does not enforce
  type hints when the program runs; they are documentation.
* None is Python's null.
"""

from dataclasses import dataclass, field

from .bay import ANALOG, TABLE_1, VARIABLES


@dataclass
class Hypothesis:
    """One candidate explanation: "the readings are really set N, and these variables are wrong"."""
    set_number: int          # which set of Table 1, counted from 1 as in the paper
    suspects: tuple          # names of the variables that differ from that set
    score: float = 1.0       # product of the suspects' error probabilities (higher = more likely)


@dataclass
class Result:
    """Everything one run of the algorithm decides."""
    blocked: bool = False                 # True if the open-circuit check stopped the run
    valid: bool = False                   # True if the readings matched a set exactly
    matched_set: int | None = None        # the matching set, when valid
    distance: int | None = None           # how many variables differ from the nearest set(s)
    # A list of hypotheses, most probable first. "field(default_factory=list)"
    # gives every Result its own new empty list. (Writing "= []" would make all
    # Results share one list, a classic Python trap.)
    hypotheses: list = field(default_factory=list)
    corrected: dict | None = None         # the readings after correction


def differing(measured, tabulated):
    """Names of the variables where the measured set differs from a tabulated one.

    Example: measured (1,1,0,0,1,0,1) against set 2 (1,1,1,1,1,0,1)
    differs in Ac and Q1, so this returns ("Ac", "Q1").
    """
    names = []
    for index in range(len(VARIABLES)):
        if measured[index] != tabulated[index]:
            names.append(VARIABLES[index])
    return tuple(names)


def detect(measured, table=TABLE_1):
    """Blocks 5-6: compare the measured set with every set in the table.

    Returns the matching set number (1 to 19) if there is an exact match,
    otherwise None, meaning an error has been detected.
    "table=TABLE_1" is a default argument: callers may leave it out.
    """
    measured = tuple(measured)                    # so a list and a tuple compare the same way
    for index in range(len(table)):
        row = table[index]
        if measured == row:                       # == compares tuples element by element
            set_number = index + 1                # the paper counts sets from 1
            return set_number
    return None


def localise(measured, table=TABLE_1):
    """Blocks 7-9: find the tabulated set(s) closest to the measured one.

    "Closest" means fewest differing variables (the Hamming distance).
    Returns two values: that smallest distance, and one Hypothesis per set at
    that distance. Python can return several values at once as a tuple.
    """
    # First pass: work out which variables differ for every set.
    candidates = []                               # list of (set_number, suspects) pairs
    for index in range(len(table)):
        set_number = index + 1
        suspects = differing(measured, table[index])
        candidates.append((set_number, suspects))

    # Second pass: the smallest number of differences.
    smallest_distance = None
    for set_number, suspects in candidates:       # each pair unpacks into two names
        distance = len(suspects)
        if smallest_distance is None or distance < smallest_distance:
            smallest_distance = distance

    # Third pass: keep every set at that smallest distance. Several sets can
    # tie, as in the paper's worked example.
    nearest = []
    for set_number, suspects in candidates:
        if len(suspects) == smallest_distance:
            nearest.append(Hypothesis(set_number, suspects))

    return smallest_distance, nearest


def _score_of(hypothesis):
    """Sort key used by stratify: the hypothesis's score, negated.

    Python sorts from small to large, so negating the score puts the highest
    score first. (A lambda would do this in one line; a named function is
    easier to read.)
    """
    return -hypothesis.score


def stratify(hypotheses, p_error):
    """Block 9: rank tied candidates by how likely their errors are.

    p_error maps each variable name to its prior probability of being wrong,
    estimated from operating statistics. A candidate's score is the product of
    its suspects' probabilities: two independent rare errors happening together
    has the product of their probabilities.
    Python's sort is stable, so equal scores keep their Table 1 order.
    """
    for hypothesis in hypotheses:
        score = 1.0
        for variable in hypothesis.suspects:
            score = score * p_error[variable]
        hypothesis.score = score
    # sorted() returns a new sorted list; key= says what to sort by
    # (like a Comparator in Java, or the compare function in Array.sort).
    return sorted(hypotheses, key=_score_of)


def correct(measured, hypothesis, last_valid=None, table=TABLE_1):
    """Block 10: replace the suspect values.

    A suspect switch is flipped to the value in the chosen set. A suspect
    ammeter takes its last valid reading if one is supplied, otherwise the
    present/absent value from the chosen set.
    Returns a dict of variable name -> corrected value.
    """
    chosen_set = table[hypothesis.set_number - 1]  # back from 1-based to 0-based

    corrected = {}
    for index in range(len(VARIABLES)):
        corrected[VARIABLES[index]] = measured[index]

    for variable in hypothesis.suspects:
        is_ammeter = variable in ANALOG            # "in" tests membership, like contains()
        have_last_reading = (last_valid is not None) and (variable in last_valid)
        if is_ammeter and have_last_reading:
            corrected[variable] = last_valid[variable]
        else:
            position = VARIABLES.index(variable)    # like indexOf in Java and JS
            corrected[variable] = chosen_set[position]
    return corrected


def run(measured, p_error=None, open_circuit=False, last_valid=None):
    """One polling cycle of the algorithm in Fig. 2 of the paper."""
    # Blocks 3-4: if the circuit is open-circuited, the algorithm does not run.
    if open_circuit:
        return Result(blocked=True)

    # Blocks 5-6: an exact match means the data is valid (block 12).
    matched_set = detect(measured)
    if matched_set is not None:
        return Result(valid=True, matched_set=matched_set, distance=0)

    # Blocks 7-9: localise to the nearest set or sets.
    distance, hypotheses = localise(measured)

    # With no error probabilities given, treat every variable as equally likely to fail.
    if p_error is None:
        p_error = {}
        for variable in VARIABLES:
            p_error[variable] = 1.0

    # Block 9: rank the candidates. Block 10: correct with the most probable one.
    ranked = stratify(hypotheses, p_error)
    best = ranked[0]
    corrected = correct(measured, best, last_valid)

    return Result(distance=distance, hypotheses=ranked, corrected=corrected)
