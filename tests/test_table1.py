"""Checks against the 1995 paper and the classical baseline.

Run with:  python -m pytest -q

Python notes for a Java / Node reader
-------------------------------------
* pytest finds every function whose name starts with "test_" and runs it,
  like @Test methods in JUnit or it(...) blocks in Jest.
* "assert condition" fails the test if the condition is false, like
  assertTrue in JUnit or expect(...).toBe(true) in Jest.
"""

import sys
from pathlib import Path

# Make the package in src/ importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bayvalidity.bay import TABLE_1, VARIABLES, all_states, consistent_states  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402
from bayvalidity import lagrange  # noqa: E402

# The worked example of the paper: PAa PAb PAc | Q1 QS1 QS2 QS3.
EXAMPLE = (1, 1, 0, 0, 1, 0, 1)


# --- the 1995 method --------------------------------------------------------------

def test_counts_match_paper():
    """128 combinations, of which 19 are consistent and 109 contradictory."""
    assert len(all_states()) == 128
    assert len(consistent_states()) == 19
    assert 128 - len(consistent_states()) == 109


def test_transcribed_table_equals_derived_table():
    """Table 1 as typed from the paper equals the table derived from the physics.

    This is the check that catches a digit typed wrong in bay._ROWS.
    """
    assert len(set(TABLE_1)) == 19                      # 19 different sets, no duplicates
    assert set(TABLE_1) == set(consistent_states())


def test_consistent_sets_pass_detection():
    """Every set of Table 1, fed in as a reading, is recognised as valid."""
    for index in range(len(TABLE_1)):
        set_number = index + 1
        assert tt.detect(TABLE_1[index]) == set_number


def test_worked_example_ties_sets_2_and_6():
    """The paper's worked example is equally close to set 2 and set 6."""
    distance, hypotheses = tt.localise(EXAMPLE)
    assert distance == 2
    found = set()
    for h in hypotheses:
        found.add((h.set_number, h.suspects))
    assert found == {
        (2, ("Ac", "Q1")),
        (6, ("Aa", "Ab")),
    }


def test_stratification_prefers_signalling_errors():
    """If switch signals fail more often than meters, set 2 (blaming Q1) wins."""
    p = {"Aa": 0.005, "Ab": 0.005, "Ac": 0.005,
         "Q1": 0.02, "QS1": 0.02, "QS2": 0.02, "QS3": 0.02}
    r = tt.run(EXAMPLE, p_error=p)
    assert r.hypotheses[0].set_number == 2
    assert r.corrected["Q1"] == 1
    assert r.corrected["Ac"] == 1


def test_equal_priors_leave_a_tie():
    """With equal error probabilities, the two candidates score the same."""
    p = {}
    for v in VARIABLES:
        p[v] = 0.01
    r = tt.run(EXAMPLE, p_error=p)
    assert r.hypotheses[0].score == r.hypotheses[1].score


def test_open_circuit_blocks_the_algorithm():
    """Blocks 3-4 of the paper: an open circuit stops the run."""
    assert tt.run(EXAMPLE, open_circuit=True).blocked


# --- the classical baseline: normalised Lagrange multipliers ----------------------

def test_lagrange_clean_snapshot_has_no_suspects():
    """Healthy data, loaded and unloaded, raises nothing."""
    assert lagrange.run((400.0, 404.0, 398.0), (1, 1, 0, 1)).suspects == []
    assert lagrange.run((1.0, 2.0, 1.5), (0, 1, 0, 1)).suspects == []


def test_lagrange_finds_dead_meter_on_loaded_line():
    """A meter reading 1 A on a 400 A line is blamed."""
    assert lagrange.run((400.0, 404.0, 1.0), (1, 1, 0, 1)).suspects == ["Ac"]


def test_lagrange_q1_and_qs1_are_a_critical_pair():
    """The line carries load but Q1 and QS1 both say open: their multipliers are equal."""
    res = lagrange.run((400.0, 404.0, 398.0), (0, 0, 0, 1))
    assert res.tied_steps >= 1
