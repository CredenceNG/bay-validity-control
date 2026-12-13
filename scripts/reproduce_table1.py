"""Reproduce Table 1 and the worked example of Anishchenko and Sule (1995).

Writes results/table1.md and prints the worked example.

Python notes for a Java / Node reader: see the top of scripts/train_gnn.py.
"""

import sys
from pathlib import Path

# Make the package in src/ importable.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayvalidity.bay import TABLE_1, VARIABLES, all_states, consistent_states  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402

WORKED_EXAMPLE = (1, 1, 0, 0, 1, 0, 1)   # PAa PAb PAc | Q1 QS1 QS2 QS3


def table_markdown():
    """Table 1 as a markdown table, laid out as in the paper (a row per variable)."""
    # Header: | Variable | 1 | 2 | ... | 19 |
    set_numbers = []
    for j in range(1, 20):
        set_numbers.append(str(j))
    head = "| Variable | " + " | ".join(set_numbers) + " |"
    sep = "| --- " * 20 + "|"                        # a string times a number repeats it

    lines = [head, sep]
    for i in range(len(VARIABLES)):
        variable = VARIABLES[i]
        values = []
        for one_set in TABLE_1:
            values.append(str(one_set[i]))
        lines.append(f"| {variable} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def main():
    n_all = len(all_states())
    derived = consistent_states()
    # Compare as sets, so the order does not matter (like comparing two HashSets).
    same = set(derived) == set(TABLE_1)

    out = []
    out.append("# Table 1 reproduced\n")
    out.append(f"Combinations: {n_all}. Consistent (derived from the topology): "
               f"{len(derived)}. Contradictory: {n_all - len(derived)}.\n")
    out.append(f"Derived set equals the set transcribed from the paper: **{same}**.\n")
    out.append(table_markdown() + "\n")

    out.append("\n## Worked example\n")
    measured_text = []
    for index in range(len(VARIABLES)):
        measured_text.append(f"{VARIABLES[index]}={WORKED_EXAMPLE[index]}")
    out.append("Measured: " + ", ".join(measured_text) + "\n")

    # Two choices of error priors: all equal, and switches failing more often than meters.
    equal_priors = {}
    for v in VARIABLES:
        equal_priors[v] = 0.01
    signalling_more_likely = {}
    for v in ("Aa", "Ab", "Ac"):
        signalling_more_likely[v] = 0.005
    for v in ("Q1", "QS1", "QS2", "QS3"):
        signalling_more_likely[v] = 0.02
    prior_choices = [
        ("Equal priors", equal_priors),
        ("Signalling errors more likely than measurement errors", signalling_more_likely),
    ]

    for label, p in prior_choices:
        r = tt.run(WORKED_EXAMPLE, p_error=p)
        out.append(f"\n**{label}.** Minimum distance {r.distance}; ranked candidates:\n")
        for h in r.hypotheses:
            out.append(f"- set {h.set_number}: suspects {', '.join(h.suspects)} (score {h.score:.2e})")
        out.append("")

    text = "\n".join(out)
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "table1.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
