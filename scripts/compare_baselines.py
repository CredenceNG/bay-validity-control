"""Three-way comparison on the same test set: 1995 truth table, classical
normalised-Lagrange-multiplier test, and the trained GNN.

Needs results/bay_gnn.pt and results/metrics.json from scripts/train_gnn.py.
Writes results/comparison.md and results/comparison.json. Under a minute on a laptop.

Python notes for a Java / Node reader: see the top of scripts/train_gnn.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

# Make the package in src/ and the other scripts importable.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bayvalidity import lagrange  # noqa: E402
from bayvalidity.gnn import BayGNN, features  # noqa: E402
from bayvalidity.simulate import sample, to_bits  # noqa: E402
from train_gnn import WORKED_CASES, WORKED_SWITCHES, baseline, decode, exact_set_accuracy  # noqa: E402

RESULTS = ROOT / "results"


def format_steps(steps):
    """Turn [("Aa", 28.69), ("Ab", 28.62)] into the text "Aa (28.69), Ab (28.62)"."""
    if len(steps) == 0:
        return "nothing"
    parts = []
    for name, value in steps:
        parts.append(f"{name} ({value})")
    return ", ".join(parts)


def main():
    # The error priors saved by train_gnn.py, for the truth table's tie-breaking.
    with open(RESULTS / "metrics.json") as f:
        p_error = json.load(f)["priors"]

    # Load the trained GNN.
    model = BayGNN()
    model.load_state_dict(torch.load(RESULTS / "bay_gnn.pt"))
    model.eval()

    # The same test set as train_gnn.py (same seed).
    r_te, s_te, y_te = sample(20_000, seed=99)
    bits = to_bits(r_te, s_te)

    # --- Method 1: GNN with consistent decoding ---
    with torch.no_grad():
        prob = torch.sigmoid(model(features(r_te, s_te))).numpy()
    gnn_dec, _unused1, _unused2 = decode(prob, bits)

    # --- Method 2: the 1995 truth table ---
    tt_pred, tied = baseline(bits, p_error)
    n_tied_list = []
    for t in tied:
        n_tied_list.append(len(t))
    n_tied = np.array(n_tied_list)

    # --- Method 3: the classical Lagrange test, one snapshot at a time ---
    nlm_masks = []
    nlm_tie_list = []
    for index in range(len(r_te)):
        result = lagrange.run(r_te[index], s_te[index])
        nlm_masks.append(lagrange.mask(result))
        nlm_tie_list.append(result.tied_steps > 0)
    nlm_pred = np.array(nlm_masks)
    nlm_tie = np.array(nlm_tie_list)

    # --- Groups of test cases (a True/False flag per snapshot) ---
    nf = y_te.sum(axis=1)                       # number of faults per snapshot
    sw_fault = y_te[:, 3:]                      # the four switch fault columns
    # A switch signalled open that is really closed, and the reverse.
    open_but_closed = ((sw_fault == 1) & (s_te == 0)).any(axis=1)
    closed_but_open = ((sw_fault == 1) & (s_te == 1)).any(axis=1)
    single = nf == 1
    one_meter_fault = y_te[:, :3].sum(axis=1) == 1
    groups = {
        "all": np.ones(len(y_te), bool),
        "0 faults": nf == 0,
        "1 fault": single,
        "2 faults": nf == 2,
        "1 fault, meter": single & one_meter_fault,
        "1 fault, switch signalled open but closed": single & open_but_closed,
        "1 fault, switch signalled closed but open": single & closed_but_open,
        "truth table tied": n_tied > 1,
        "worked-example bit pattern": (bits == np.array([1, 1, 0, 0, 1, 0, 1])).all(axis=1),
    }

    metrics = {}
    for name in groups:
        m = groups[name]
        metrics[name] = {
            "n": int(m.sum()),
            "truth_table": exact_set_accuracy(tt_pred, y_te, m),
            "lagrange": exact_set_accuracy(nlm_pred, y_te, m),
            "gnn_decoded": exact_set_accuracy(gnn_dec, y_te, m),
        }

    # --- Sensitivity: the Lagrange test with a constant meter error (no share of reading) ---
    const_masks = []
    for index in range(len(r_te)):
        result = lagrange.run(r_te[index], s_te[index], sigma_rel=0.0)
        const_masks.append(lagrange.mask(result))
    const = np.array(const_masks)
    sens = {}
    for name in ("all", "0 faults", "worked-example bit pattern"):
        sens[name] = exact_set_accuracy(const, y_te, groups[name])

    # --- The worked example under both error models ---
    cases = []
    for label, amps in WORKED_CASES:
        res = lagrange.run(amps, WORKED_SWITCHES[0])
        res0 = lagrange.run(amps, WORKED_SWITCHES[0], sigma_rel=0.0)
        cases.append({
            "case": label,
            "readings_A": amps,
            "suspects": res.suspects,
            "steps": res.steps,
            "tied_steps": res.tied_steps,
            "steps_constant_sigma": res0.steps,
        })

    with open(RESULTS / "comparison.json", "w") as f:
        json.dump({
            "metrics": metrics,
            "lagrange_tie_share": float(nlm_tie.mean()),
            "lagrange_constant_sigma": sens,
            "worked_example": cases,
        }, f, indent=2)

    # --- The human-readable results page ---
    lines = [
        "# Three methods on the same bay\n",
        "Test set: the same 20,000 synthetic readings (seed 99) as `gnn_results.md`.",
        "Exact-set accuracy: the share of readings where the method names exactly the",
        "faulty variables. The Lagrange column is the normalised-Lagrange-multiplier test",
        "(Clements and Simoes-Costa 1998; Zhu and Abur 2005) on continuous currents,",
        "threshold 3.0. See `src/bayvalidity/lagrange.py` for the model.\n",
        "| Subset | n | 1995 truth table | Normalised Lagrange multipliers | GNN + consistent decoding |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in metrics:
        m = metrics[name]
        lines.append(f"| {name} | {m['n']} | {m['truth_table']:.3f} | "
                     f"{m['lagrange']:.3f} | {m['gnn_decoded']:.3f} |")

    lines.append(f"\nThe Lagrange test hit an exact tie (Q1 and QS1 share one constraint) in "
                 f"{nlm_tie.mean():.1%} of readings; ties go to Q1.\n")
    lines.append("## The worked example\n")
    lines.append("Signalled Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. The paper's tie is set 2 (PAc and Q1)")
    lines.append("against set 6 (PAa and PAb).\n")
    lines.append("| Case | Ia, Ib, Ic (A) | Blamed, sigma = 2 A + 3 % | Blamed, sigma = 2 A |")
    lines.append("| --- | --- | --- | --- |")
    for c in cases:
        amps_text = []
        for a in c["readings_A"]:
            amps_text.append(str(a))
        lines.append(f"| {c['case']} | {', '.join(amps_text)} | "
                     f"{format_steps(c['steps'])} | {format_steps(c['steps_constant_sigma'])} |")

    lines.append("\n## Sensitivity to the meter error model\n")
    lines.append("The default model gives each meter a standard deviation of 2 A plus 3 % of its")
    lines.append("reading, matching the simulator's noise floor and phase unbalance. With a constant")
    lines.append("2 A instead:\n")
    lines.append("| Subset | sigma = 2 A + 3 % | sigma = 2 A |")
    lines.append("| --- | --- | --- |")
    for name in sens:
        lines.append(f"| {name} | {metrics[name]['lagrange']:.3f} | {sens[name]:.3f} |")
    lines.append("\nIn the worked example the classical test sides with whichever meters the error")
    lines.append("model trusts more. A meter reading near zero gets a small sigma, so under the")
    lines.append("default model it outvotes two meters reading 400 A and the test blames PAa and")
    lines.append("PAb (set 6). With a constant sigma it blames Q1 and PAc (set 2). The tie is")
    lines.append("broken by an assumption, not by evidence the method can weigh.")

    text = "\n".join(lines) + "\n"
    (RESULTS / "comparison.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
