"""Figure: how the GNN splits the worked example as the phase a/b reading grows.

Reads results/sweep.csv (written by train_gnn.py) and writes results/worked_example_sweep.png.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, BLUE, GRID = "#191919", "#666666", "#257de0", "#e6e6e6"


def main():
    d = np.genfromtxt(ROOT / "results" / "sweep.csv", delimiter=",", names=True)
    p = {v: np.clip(d[f"p_{v}"], 1e-6, 1 - 1e-6) for v in ("Aa", "Ab", "Ac", "Q1")}
    # set 2: Ac and Q1 wrong, Aa and Ab right. Set 6: Aa and Ab wrong, Ac and Q1 right.
    l2 = np.log(p["Ac"]) + np.log(p["Q1"]) + np.log(1 - p["Aa"]) + np.log(1 - p["Ab"])
    l6 = np.log(p["Aa"]) + np.log(p["Ab"]) + np.log(1 - p["Ac"]) + np.log(1 - p["Q1"])
    p2 = 1 / (1 + np.exp(l6 - l2))

    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=200)
    ax.axhline(0.5, color=INK2, lw=1.2, ls=(0, (4, 3)))
    ax.text(11, 0.53, "1995 truth table: tie at every reading", color=INK2, fontsize=8)
    ax.plot(d["Ia_A"], p2, color=BLUE, lw=2)
    ax.text(700, 0.9, "GNN", color=INK, fontsize=9, ha="right")
    ax.axvspan(12, 50, color="#f2f2f2", zorder=0)
    ax.text(24.5, 0.06, "simulated\npickup range", color=INK2, fontsize=7, ha="center")
    ax.set_xscale("log")
    ax.set_xlim(10, 1200)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Reading on phases a and b (A); phase c reads ~1 A", color=INK, fontsize=8)
    ax.set_ylabel("P(set 2: PAc and Q1 wrong)\nvs set 6: PAa and PAb wrong", color=INK, fontsize=8)
    ax.set_title("Worked example of the 1995 paper, continuous readings (synthetic data)",
                 color=INK, fontsize=9, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "worked_example_sweep.png")


if __name__ == "__main__":
    main()
