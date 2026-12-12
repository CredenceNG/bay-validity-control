import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bayvalidity.bay import TABLE_1, all_states, consistent_states  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402

EXAMPLE = (1, 1, 0, 0, 1, 0, 1)


def test_counts_match_paper():
    assert len(all_states()) == 128
    assert len(consistent_states()) == 19
    assert 128 - len(consistent_states()) == 109


def test_transcribed_table_equals_derived_table():
    assert len(set(TABLE_1)) == 19
    assert set(TABLE_1) == set(consistent_states())


def test_consistent_sets_pass_detection():
    for j, row in enumerate(TABLE_1, start=1):
        assert tt.detect(row) == j


def test_worked_example_ties_sets_2_and_6():
    d, hyps = tt.localise(EXAMPLE)
    assert d == 2
    assert {(h.set_number, h.suspects) for h in hyps} == {
        (2, ("Ac", "Q1")),
        (6, ("Aa", "Ab")),
    }


def test_stratification_prefers_signalling_errors():
    p = {"Aa": 0.005, "Ab": 0.005, "Ac": 0.005,
         "Q1": 0.02, "QS1": 0.02, "QS2": 0.02, "QS3": 0.02}
    r = tt.run(EXAMPLE, p_error=p)
    assert r.hypotheses[0].set_number == 2
    assert r.corrected["Q1"] == 1 and r.corrected["Ac"] == 1


def test_equal_priors_leave_a_tie():
    r = tt.run(EXAMPLE, p_error={v: 0.01 for v in
                                 ("Aa", "Ab", "Ac", "Q1", "QS1", "QS2", "QS3")})
    assert r.hypotheses[0].score == r.hypotheses[1].score


def test_open_circuit_blocks_the_algorithm():
    assert tt.run(EXAMPLE, open_circuit=True).blocked


# --- classical baseline: normalised Lagrange multipliers -------------------------

from bayvalidity import lagrange  # noqa: E402


def test_lagrange_clean_snapshot_has_no_suspects():
    assert lagrange.run((400.0, 404.0, 398.0), (1, 1, 0, 1)).suspects == []
    assert lagrange.run((1.0, 2.0, 1.5), (0, 1, 0, 1)).suspects == []


def test_lagrange_finds_dead_meter_on_loaded_line():
    assert lagrange.run((400.0, 404.0, 1.0), (1, 1, 0, 1)).suspects == ["Ac"]


def test_lagrange_q1_and_qs1_are_a_critical_pair():
    # line carries load but both Q1 and QS1 say open: their multipliers are equal
    res = lagrange.run((400.0, 404.0, 398.0), (0, 0, 0, 1))
    assert res.tied_steps >= 1
