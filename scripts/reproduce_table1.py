"""Reproduce Table 1 and the worked example of Anishchenko and Sule (1995).

Writes results/table1.md and prints the worked example.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayvalidity.bay import TABLE_1, VARIABLES, all_states, consistent_states  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402

WORKED_EXAMPLE = (1, 1, 0, 0, 1, 0, 1)   # PAa PAb PAc | Q1 QS1 QS2 QS3


def table_markdown():
    head = "| Variable | " + " | ".join(str(j) for j in range(1, 20)) + " |"
    sep = "| --- " * 20 + "|"
    rows = [
        f"| {v} | " + " | ".join(str(col[i]) for col in TABLE_1) + " |"
        for i, v in enumerate(VARIABLES)
    ]
    return "\n".join([head, sep, *rows])


def main():
    n_all = len(all_states())
    derived = consistent_states()
    same = set(derived) == set(TABLE_1)
    out = []
    out.append("# Table 1 reproduced\n")
    out.append(f"Combinations: {n_all}. Consistent (derived from the topology): "
               f"{len(derived)}. Contradictory: {n_all - len(derived)}.\n")
    out.append(f"Derived set equals the set transcribed from the paper: **{same}**.\n")
    out.append(table_markdown() + "\n")

    out.append("\n## Worked example\n")
    out.append("Measured: " + ", ".join(f"{v}={b}" for v, b in zip(VARIABLES, WORKED_EXAMPLE)) + "\n")
    for label, p in [
        ("Equal priors", {v: 0.01 for v in VARIABLES}),
        ("Signalling errors more likely than measurement errors",
         {**{v: 0.005 for v in ("Aa", "Ab", "Ac")}, **{v: 0.02 for v in ("Q1", "QS1", "QS2", "QS3")}}),
    ]:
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
