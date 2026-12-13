"""Figure: how the GNN splits the worked example as the phase a/b reading grows.

Reads results/sweep.csv (written by train_gnn.py) and writes results/worked_example_sweep.png.

Python notes for a Java / Node reader: matplotlib is Python's standard
plotting library. "fig" is the whole picture and "ax" is the chart area
inside it; each ax.something(...) call adds or styles one part of the chart.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")                 # draw to a file, with no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Colours used in the figure.
INK = "#191919"
INK2 = "#666666"
BLUE = "#257de0"
GRID = "#e6e6e6"


def main():
    # Read the CSV; names=True uses the header row, so columns can be looked up by name.
    d = np.genfromtxt(ROOT / "results" / "sweep.csv", delimiter=",", names=True)

    # The fault probabilities that matter for the two candidate sets, clipped away from 0 and 1.
    p = {}
    for v in ("Aa", "Ab", "Ac", "Q1"):
        p[v] = np.clip(d[f"p_{v}"], 1e-6, 1 - 1e-6)

    # Set 2 says: Ac and Q1 are wrong, Aa and Ab are right.
    log_set2 = np.log(p["Ac"]) + np.log(p["Q1"]) + np.log(1 - p["Aa"]) + np.log(1 - p["Ab"])
    # Set 6 says: Aa and Ab are wrong, Ac and Q1 are right.
    log_set6 = np.log(p["Aa"]) + np.log(p["Ab"]) + np.log(1 - p["Ac"]) + np.log(1 - p["Q1"])
    # Probability of set 2 when the choice is between set 2 and set 6.
    p2 = 1 / (1 + np.exp(log_set6 - log_set2))

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)

    # The truth table's answer: a tie (50 %) at every reading.
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(11, 0.53, "1995 truth table: tie at every reading", color=INK2, fontsize=8)

    # The GNN's answer as the reading grows.
    ax.plot(d["Ia_A"], p2, color=BLUE, lw=2)
    ax.text(700, 0.9, "GNN", color=INK, fontsize=9, ha="right")

    # Shade the simulator's pickup range, where the decision boundary comes from.
    ax.axvspan(12, 50, color="#f2f2f2", zorder=0)
    ax.text(24.5, 0.06, "simulated\npickup range", color=INK2, fontsize=7, ha="center")

    # Axes, labels and title.
    ax.set_xscale("log")
    ax.set_xlim(10, 1200)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Reading on phases a and b (A); phase c reads ~1 A", color=INK, fontsize=8)
    ax.set_ylabel("P(set 2: PAc and Q1 wrong)\nvs set 6: PAa and PAb wrong", color=INK, fontsize=8)
    ax.set_title("Worked example of the 1995 paper, continuous readings (synthetic data)",
                 color=INK, fontsize=9, loc="left")

    # Quiet styling: light grid, no top or right border.
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)

    fig.tight_layout()
    fig.savefig(ROOT / "results" / "worked_example_sweep.png")


if __name__ == "__main__":
    main()
