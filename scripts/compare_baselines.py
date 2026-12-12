"""Three-way comparison on the same test set: 1995 truth table, classical
normalised-Lagrange-multiplier test, and the trained GNN.

Needs results/bay_gnn.pt and results/metrics.json from scripts/train_gnn.py.
Writes results/comparison.md and results/comparison.json. Under a minute on a laptop.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from bayvalidity import lagrange  # noqa: E402
from bayvalidity.gnn import BayGNN, features  # noqa: E402
from bayvalidity.simulate import sample, to_bits  # noqa: E402
from train_gnn import WORKED_CASES, WORKED_SWITCHES, baseline, decode  # noqa: E402

RESULTS = ROOT / "results"


def main():
    p_error = json.load(open(RESULTS / "metrics.json"))["priors"]
    model = BayGNN()
    model.load_state_dict(torch.load(RESULTS / "bay_gnn.pt"))
    model.eval()

    r_te, s_te, y_te = sample(20_000, seed=99)
    bits = to_bits(r_te, s_te)
    with torch.no_grad():
        prob = torch.sigmoid(model(features(r_te, s_te))).numpy()
    gnn_dec, _, _ = decode(prob, bits)
    tt_pred, tied = baseline(bits, p_error)
    n_tied = np.array([len(t) for t in tied])

    nlm_res = [lagrange.run(r, s) for r, s in zip(r_te, s_te)]
    nlm_pred = np.array([lagrange.mask(x) for x in nlm_res])
    nlm_tie = np.array([x.tied_steps > 0 for x in nlm_res])

    def exact(pred, m):
        return float((pred[m] == y_te[m]).all(axis=1).mean())

    nf = y_te.sum(axis=1)
    sw_fault = y_te[:, 3:]
    # switch signalled open but really closed, and the reverse
    open_but_closed = ((sw_fault == 1) & (s_te == 0)).any(axis=1)
    closed_but_open = ((sw_fault == 1) & (s_te == 1)).any(axis=1)
    single = nf == 1
    groups = {
        "all": np.ones(len(y_te), bool),
        "0 faults": nf == 0,
        "1 fault": single,
        "2 faults": nf == 2,
        "1 fault, meter": single & (y_te[:, :3].sum(axis=1) == 1),
        "1 fault, switch signalled open but closed": single & open_but_closed,
        "1 fault, switch signalled closed but open": single & closed_but_open,
        "truth table tied": n_tied > 1,
        "worked-example bit pattern": (bits == np.array([1, 1, 0, 0, 1, 0, 1])).all(axis=1),
    }
    metrics = {name: {"n": int(m.sum()), "truth_table": exact(tt_pred, m),
                      "lagrange": exact(nlm_pred, m), "gnn_decoded": exact(gnn_dec, m)}
               for name, m in groups.items()}

    # sensitivity: the same test with a constant meter error (no share of reading)
    const = np.array([lagrange.mask(lagrange.run(r, s, sigma_rel=0.0)) for r, s in zip(r_te, s_te)])
    sens = {name: exact(const, groups[name]) for name in ("all", "0 faults", "worked-example bit pattern")}

    cases = []
    for label, amps in WORKED_CASES:
        res = lagrange.run(amps, WORKED_SWITCHES[0])
        res0 = lagrange.run(amps, WORKED_SWITCHES[0], sigma_rel=0.0)
        cases.append({"case": label, "readings_A": amps, "suspects": res.suspects,
                      "steps": res.steps, "tied_steps": res.tied_steps,
                      "steps_constant_sigma": res0.steps})

    json.dump({"metrics": metrics, "lagrange_tie_share": float(nlm_tie.mean()),
               "lagrange_constant_sigma": sens,
               "worked_example": cases}, open(RESULTS / "comparison.json", "w"), indent=2)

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
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['n']} | {m['truth_table']:.3f} | "
                     f"{m['lagrange']:.3f} | {m['gnn_decoded']:.3f} |")
    lines += [
        f"\nThe Lagrange test hit an exact tie (Q1 and QS1 share one constraint) in "
        f"{nlm_tie.mean():.1%} of readings; ties go to Q1.\n",
        "## The worked example\n",
        "Signalled Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. The paper's tie is set 2 (PAc and Q1)",
        "against set 6 (PAa and PAb).\n",
        "| Case | Ia, Ib, Ic (A) | Blamed, sigma = 2 A + 3 % | Blamed, sigma = 2 A |",
        "| --- | --- | --- | --- |",
    ]
    fmt = lambda st: ", ".join(f"{n} ({v})" for n, v in st) or "nothing"
    for c in cases:
        lines.append(f"| {c['case']} | {', '.join(str(a) for a in c['readings_A'])} | "
                     f"{fmt(c['steps'])} | {fmt(c['steps_constant_sigma'])} |")
    lines += [
        "\n## Sensitivity to the meter error model\n",
        "The default model gives each meter a standard deviation of 2 A plus 3 % of its",
        "reading, matching the simulator's noise floor and phase unbalance. With a constant",
        "2 A instead:\n",
        "| Subset | sigma = 2 A + 3 % | sigma = 2 A |",
        "| --- | --- | --- |",
    ]
    for name, v in sens.items():
        lines.append(f"| {name} | {metrics[name]['lagrange']:.3f} | {v:.3f} |")
    lines += [
        "\nIn the worked example the classical test sides with whichever meters the error",
        "model trusts more. A meter reading near zero gets a small sigma, so under the",
        "default model it outvotes two meters reading 400 A and the test blames PAa and",
        "PAb (set 6). With a constant sigma it blames Q1 and PAc (set 2). The tie is",
        "broken by an assumption, not by evidence the method can weigh.",
    ]
    text = "\n".join(lines) + "\n"
    (RESULTS / "comparison.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
