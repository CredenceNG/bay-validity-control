"""The switchgear bay of Fig. 1 in Anishchenko and Sule (1995).

One circuit breaker Q1, a line disconnector QS1, two bus disconnectors QS2 and
QS3 on a double busbar, and three phase ammeters PAa, PAb, PAc on the bay.

Each variable is one bit:
    switches  K = 1 closed, 0 open                       (rule 1 in the paper)
    ammeters  A = 1 if the reading exceeds the dead band  (rule 2 in the paper)

Python notes for a Java / Node reader
-------------------------------------
* A file like this one is a "module". Its top-level names (constants and
  functions) are what other files import, much like exported members in Node.
* A tuple, written ("a", "b"), is a fixed-length list that cannot be changed
  after it is made. Think of an unmodifiable List in Java, or a frozen array
  in JavaScript. We use tuples for reference data that must never change.
* Names starting with an underscore, such as _ROWS, are "private by
  convention": nothing stops other files using them, but they are not meant to.
"""

# The 7 variables, in the order of the rows of Table 1 in the paper.
VARIABLES = ("Aa", "Ab", "Ac", "Q1", "QS1", "QS2", "QS3")
ANALOG = ("Aa", "Ab", "Ac")                 # the three phase ammeters
DISCRETE = ("Q1", "QS1", "QS2", "QS3")      # the four switches

# Table 1, copied from the paper exactly as it is printed: one row per variable,
# one character per set (19 sets, numbered 1 to 19 from left to right).
# Typing it this way makes it easy to check digit by digit against the page.
# A dict is Python's key -> value map (a HashMap in Java, an object or Map in Node).
_ROWS = {
    "Aa":  "1110000000000000000",
    "Ab":  "1110000000000000000",
    "Ac":  "1110000000000000000",
    "Q1":  "1111000011110000111",
    "QS1": "1111111100000000111",
    "QS2": "1011101010101010010",
    "QS3": "1101110011001100100",
}

NUMBER_OF_SETS = 19


def _build_table_1():
    """Turn the paper's layout (a row per variable) into a list of sets.

    The rest of the code wants each set as 7 numbers in VARIABLES order, for
    example set 2 = (1, 1, 1, 1, 1, 0, 1). That means reading the printed table
    column by column: a transpose.
    """
    table = []                                    # will hold 19 sets
    for set_index in range(NUMBER_OF_SETS):       # 0, 1, ... 18 (Python counts from 0)
        one_set = []
        for variable in VARIABLES:                # Aa, Ab, ... QS3, in order
            row_text = _ROWS[variable]            # e.g. "1110000000000000000"
            character = row_text[set_index]       # the digit for this set, as text: "1" or "0"
            one_set.append(int(character))        # convert the text to the number 1 or 0
        table.append(tuple(one_set))              # freeze the set so it cannot change
    return tuple(table)                           # freeze the whole table too


# The finished table: a tuple of 19 sets, each a tuple of 7 numbers.
# TABLE_1[0] is set 1, TABLE_1[1] is set 2, and so on.
TABLE_1 = _build_table_1()


def energised(q1, qs1, qs2, qs3):
    """True if load current can flow through the bay.

    Current needs the breaker Q1 closed, the line disconnector QS1 closed, and
    at least one of the two bus disconnectors (QS2 or QS3) closed.
    Each argument is 1 (closed) or 0 (open).
    """
    breaker_closed = (q1 == 1)
    line_disconnector_closed = (qs1 == 1)
    some_bus_disconnector_closed = (qs2 == 1) or (qs3 == 1)
    return breaker_closed and line_disconnector_closed and some_bus_disconnector_closed


def is_consistent(state):
    """True if one 7-bit set is physically possible ("technologically consistent").

    Rules, as in the paper:
    * The three phases must agree. Open-phase operation is treated as abnormal.
    * If current is flowing, there must be a closed path for it.
    * No current is always possible: the line may simply be unloaded.
    """
    # Unpack the 7 values into named variables. Python lets you assign a whole
    # sequence to several names at once; it is like destructuring in JavaScript:
    #     const [aa, ab, ac, q1, qs1, qs2, qs3] = state;
    aa, ab, ac, q1, qs1, qs2, qs3 = state

    phases_agree = (aa == ab) and (ab == ac)
    if not phases_agree:
        return False

    current_flowing = (aa == 1)
    if current_flowing:
        return energised(q1, qs1, qs2, qs3)

    return True


def all_states():
    """Every possible combination of the 7 bits: 2^7 = 128 (expression 3 in the paper).

    Built by counting from 0 to 127 and writing each number in binary.
    For example 5 = 0000101 gives (0, 0, 0, 0, 1, 0, 1).
    """
    number_of_variables = len(VARIABLES)           # 7
    total = 2 ** number_of_variables               # ** is "to the power of": 128
    states = []
    for number in range(total):                    # 0, 1, ... 127
        bits = []
        # Read the bits from the highest to the lowest, so the first variable
        # is the most significant bit.
        for position in range(number_of_variables - 1, -1, -1):   # 6, 5, ... 0
            bit = (number >> position) & 1          # same bit operators as Java and JS
            bits.append(bit)
        states.append(tuple(bits))
    return states


def consistent_states():
    """The truth table derived from the physics, rather than copied from the paper.

    The tests check that this gives exactly the same 19 sets as TABLE_1, which
    catches any digit typed wrong when copying the table.
    """
    result = []
    for state in all_states():
        if is_consistent(state):
            result.append(state)
    return result


def as_dict(state):
    """Label a 7-bit set with its variable names, e.g. {"Aa": 1, "Ab": 1, ...}."""
    labelled = {}
    for index in range(len(VARIABLES)):
        name = VARIABLES[index]
        labelled[name] = state[index]
    return labelled
