"""Train the bay GNN on continuous readings and compare it with the 1995 truth table.

Writes results/gnn_results.md, results/metrics.json, results/sweep.csv and
results/bay_gnn.pt. Fixed seeds; runs in two to three minutes on a laptop CPU.

Python notes for a Java / Node reader
-------------------------------------
* A script is run with:  python scripts/train_gnn.py
  The block at the very bottom, "if __name__ == '__main__':", is the entry
  point, like public static void main in Java. It runs only when this file is
  run directly, not when another file imports it.
* f"..." strings fill in values between braces, like template literals in JS:
  f"epoch {ep}" is `epoch ${ep}`. A format after a colon sets the style:
  {acc:.4f} = 4 decimal places, {p:.0%} = a percentage with no decimals.
* 100_000 is just 100000; the underscore makes long numbers readable.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

# Let this script import the package in src/ (the equivalent of setting the classpath).
# Path(__file__) is this file; .parents[1] is two levels up, the repository folder.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayvalidity.bay import TABLE_1, VARIABLES  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402
from bayvalidity.simulate import sample, to_bits  # noqa: E402
from bayvalidity.gnn import BayGNN, features  # noqa: E402

RESULTS = ROOT / "results"            # "/" joins paths, like path.join in Node

# The worked example of the paper: switches as signalled, Q1, QS1, QS2, QS3.
WORKED_SWITCHES = np.array([[0, 1, 0, 1]])
# Three continuous versions of the worked example, all with the same one-bit pattern.
WORKED_CASES = [
    ("A: phases a and b carry a balanced load", (412.0, 405.0, 1.3)),
    ("B: phases a and b read small, unequal values", (17.0, 26.0, 1.1)),
    ("C: balanced but low, near the pickup range", (36.0, 37.0, 1.2)),
]


def train(seed=0, n_train=100_000, n_val=10_000, epochs=15, batch=512):
    """Train a BayGNN on synthetic data. Returns the model and the error priors."""
    torch.manual_seed(seed)

    # Training and validation data, from different seeds so they never overlap.
    r_tr, s_tr, y_tr = sample(n_train, seed=seed + 1)
    r_va, s_va, y_va = sample(n_val, seed=seed + 2)
    x_tr = features(r_tr, s_tr)
    x_va = features(r_va, s_va)
    y_tr = torch.tensor(y_tr, dtype=torch.float32)
    y_va = torch.tensor(y_va, dtype=torch.float32)

    model = BayGNN()
    # The optimiser nudges the weights after each batch (AdamW is a standard choice).
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    # The learning rate shrinks smoothly over the epochs (cosine schedule).
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    # The loss measures how wrong the 7 fault probabilities are, against the true faults.
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        # --- one pass through all the training data ---
        model.train()                                  # training mode
        perm = torch.randperm(n_train)                 # a shuffled order of the samples
        for start in range(0, n_train, batch):         # 0, 512, 1024, ...
            idx = perm[start:start + batch]            # the indexes of this batch
            opt.zero_grad()                            # clear the previous batch's gradients
            predictions = model(x_tr[idx])
            loss = loss_fn(predictions, y_tr[idx])
            loss.backward()                            # work out how each weight should move
            opt.step()                                 # move the weights a little
        sched.step()

        # --- check progress on the validation data ---
        model.eval()                                   # evaluation mode
        with torch.no_grad():                          # no gradients needed just to measure
            said_faulty = model(x_va) > 0              # logit > 0 means probability > 0.5
            truly_faulty = y_va.bool()
            all_seven_right = (said_faulty == truly_faulty).all(dim=1)
            acc = all_seven_right.float().mean().item()
        print(f"epoch {ep + 1:2d}  val exact-set accuracy {acc:.4f}")

    # Priors for the 1995 stratification step: how often each variable was faulty
    # in the training data, standing in for "operating statistics".
    fault_rates = y_tr.mean(dim=0).tolist()           # 7 numbers
    p_error = {}
    for index in range(len(VARIABLES)):
        p_error[VARIABLES[index]] = fault_rates[index]
    return model, p_error


def decode(prob, bits):
    """Pick the most probable fault set whose corrected state is a row of Table 1.

    This is "consistent decoding": the table acts as a hard physical rule, and
    the GNN's probabilities only choose among the 19 physically valid answers.

    prob: (n, 7) fault probabilities from the GNN.  bits: (n, 7) one-bit readings.
    Returns three arrays:
      best:      (n, 7) the chosen fault set (1 = faulty)
      top_two:   (n, 2) the set numbers of the two best rows
      p_best:    (n,)   the best row's probability against the second best
    """
    table = np.array(TABLE_1)                                     # (19, 7)

    # For every snapshot and every row: which variables would have to be wrong
    # for the reading to be that row? XOR (^) is 1 where the bits differ.
    # bits[:, None, :] and table[None, :, :] line the arrays up as (n, 1, 7)
    # and (1, 19, 7), so numpy compares every snapshot with every row.
    masks = bits[:, None, :] ^ table[None, :, :]                  # (n, 19, 7)

    # Log-probabilities of "wrong" and "right" for each variable. Clipping
    # avoids log(0). Working in logs turns products into sums.
    log_wrong = np.log(np.clip(prob, 1e-6, 1 - 1e-6))[:, None, :]
    log_right = np.log(np.clip(1 - prob, 1e-6, 1 - 1e-6))[:, None, :]

    # Score of each row: sum of log P(wrong) over the variables it blames,
    # plus log P(right) over the rest.
    score = (masks * log_wrong + (1 - masks) * log_right).sum(axis=2)   # (n, 19)

    # Order the rows from best to worst for each snapshot.
    order = np.argsort(-score, axis=1)
    rows = np.arange(len(bits))                                   # 0, 1, ... n-1
    best = masks[rows, order[:, 0]]
    s1 = score[rows, order[:, 0]]
    s2 = score[rows, order[:, 1]]
    p_best = 1 / (1 + np.exp(s2 - s1))           # the best row against the runner-up
    top_two = order[:, :2] + 1                   # +1: the paper numbers sets from 1
    return best, top_two, p_best


def baseline(bits, p_error):
    """Run the 1995 algorithm on every snapshot.

    Returns:
      predictions: (n, 7) the fault set it chooses
      tied_sets:   for each snapshot, the list of all nearest fault sets
                   (more than one means the table could not decide on its own)
    """
    preds = []
    tied_sets = []
    for b in bits:
        measured = []
        for value in b:
            measured.append(int(value))
        r = tt.run(tuple(measured), p_error=p_error)

        if r.valid:
            no_faults = np.zeros(7, dtype=int)
            preds.append(no_faults)
            tied_sets.append([no_faults])
            continue                                   # go to the next snapshot

        masks = []
        for h in r.hypotheses:
            flags = []
            for v in VARIABLES:
                flags.append(v in h.suspects)
            masks.append(np.array(flags, dtype=int))
        preds.append(masks[0])                          # the top-ranked hypothesis
        tied_sets.append(masks)
    return np.array(preds), tied_sets


def exact_set_accuracy(predictions, truth, mask):
    """Share of the selected snapshots where all 7 flags are exactly right."""
    selected_predictions = predictions[mask]
    selected_truth = truth[mask]
    all_seven_right = (selected_predictions == selected_truth).all(axis=1)
    return float(all_seven_right.mean())


def main():
    RESULTS.mkdir(exist_ok=True)
    model, p_error = train()
    torch.save(model.state_dict(), RESULTS / "bay_gnn.pt")

    # The test set: fresh data the model has never seen.
    r_te, s_te, y_te = sample(20_000, seed=99)
    bits = to_bits(r_te, s_te)
    with torch.no_grad():
        logits = model(features(r_te, s_te))
        prob = torch.sigmoid(logits).numpy()           # logits -> probabilities
    gnn_pred = (prob > 0.5).astype(int)
    gnn_dec, _unused1, _unused2 = decode(prob, bits)
    tt_pred, tied = baseline(bits, p_error)

    # How many nearest sets each snapshot had in the truth table (more than 1 = tie).
    n_tied_list = []
    for t in tied:
        n_tied_list.append(len(t))
    n_tied = np.array(n_tied_list)

    # "Perfect tie-breaking": would the true answer be among the tied candidates?
    oracle_list = []
    for index in range(len(tied)):
        found = False
        for candidate in tied[index]:
            if (candidate == y_te[index]).all():
                found = True
        oracle_list.append(found)
    oracle = np.array(oracle_list)

    # Groups of test cases to report on. Each is a True/False flag per snapshot.
    nf = y_te.sum(axis=1)                               # number of faults in each snapshot
    groups = {
        "all": np.ones(len(y_te), bool),
        "0 faults": nf == 0,
        "1 fault": nf == 1,
        "2 faults": nf == 2,
        "truth table tied (>1 nearest set)": n_tied > 1,
    }
    example = (bits == np.array([1, 1, 0, 0, 1, 0, 1])).all(axis=1)
    groups["readings with the worked-example bit pattern"] = example

    metrics = {}
    for name in groups:
        m = groups[name]
        metrics[name] = {
            "n": int(m.sum()),
            "truth_table": exact_set_accuracy(tt_pred, y_te, m),
            "truth_table_if_ties_resolved_perfectly": float(oracle[m].mean()),
            "gnn": exact_set_accuracy(gnn_pred, y_te, m),
            "gnn_consistent_decoding": exact_set_accuracy(gnn_dec, y_te, m),
        }

    # The worked example with continuous readings.
    cases = []
    for label, amps in WORKED_CASES:
        rd = np.array([amps])
        with torch.no_grad():
            p = torch.sigmoid(model(features(rd, WORKED_SWITCHES))).numpy()
        b = to_bits(rd, WORKED_SWITCHES)
        best, _unused1, _unused2 = decode(p, b)

        # Weigh the paper's two tied candidates, set 2 and set 6, against each other.
        lp = np.log(np.clip(p[0], 1e-6, 1))
        lq = np.log(np.clip(1 - p[0], 1e-6, 1))
        mask_set2 = b[0] ^ np.array(TABLE_1[1])
        mask_set6 = b[0] ^ np.array(TABLE_1[5])
        s2 = (mask_set2 * lp + (1 - mask_set2) * lq).sum()
        s6 = (mask_set6 * lp + (1 - mask_set6) * lq).sum()

        # Which set number did consistent decoding choose?
        corrected_state = b[0] ^ best[0]
        best_set = None
        for index in range(len(TABLE_1)):
            if (np.array(TABLE_1[index]) == corrected_state).all():
                best_set = index + 1
                break

        fault_probabilities = {}
        for index in range(len(VARIABLES)):
            fault_probabilities[VARIABLES[index]] = round(float(p[0][index]), 3)

        cases.append({
            "case": label,
            "readings_A": amps,
            "p_fault": fault_probabilities,
            "best_consistent_set": best_set,
            "p_set2_vs_set6": round(float(1 / (1 + np.exp(s6 - s2))), 3),
        })

    # Sweep Ia = Ib from just above the dead band to full load, for the figure.
    xs = np.exp(np.linspace(np.log(10.5), np.log(1200), 120))       # 120 points, log-spaced
    rd = np.stack([xs, xs * 1.01, np.full_like(xs, 1.2)], axis=1)     # (120, 3) readings
    switches = np.repeat(WORKED_SWITCHES, len(xs), 0)                 # the same switches 120 times
    with torch.no_grad():
        ps = torch.sigmoid(model(features(rd, switches))).numpy()
    with open(RESULTS / "sweep.csv", "w") as f:        # "with" closes the file automatically
        header_names = []
        for v in VARIABLES:
            header_names.append(f"p_{v}")
        f.write("Ia_A," + ",".join(header_names) + "\n")
        for index in range(len(xs)):
            values = []
            for value in ps[index]:
                values.append(f"{value:.4f}")
            f.write(f"{xs[index]:.2f}," + ",".join(values) + "\n")

    with open(RESULTS / "metrics.json", "w") as f:
        json.dump({"priors": p_error, "metrics": metrics, "worked_example": cases}, f, indent=2)

    # The human-readable results page.
    lines = [
        "# GNN versus the 1995 truth table\n",
        "Test set: 20,000 synthetic readings (seed 99). Exact-set accuracy: the share of",
        "readings where the method names exactly the faulty variables, no more, no fewer.\n",
        "| Subset | n | Truth table + stratification | Truth table, ties resolved perfectly | GNN, threshold 0.5 | GNN + consistent decoding |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name in metrics:
        m = metrics[name]
        lines.append(f"| {name} | {m['n']} | {m['truth_table']:.3f} | "
                     f"{m['truth_table_if_ties_resolved_perfectly']:.3f} | {m['gnn']:.3f} | "
                     f"{m['gnn_consistent_decoding']:.3f} |")
    lines.append("\n## The worked example with continuous readings\n")
    lines.append("Signalled: Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. In one-bit form every case below is")
    lines.append("PAa = 1, PAb = 1, PAc = 0, which the truth table cannot split between")
    lines.append("set 2 (PAc and Q1 wrong) and set 6 (PAa and PAb wrong).\n")
    lines.append("| Case | Ia, Ib, Ic (A) | P(PAa) | P(PAb) | P(PAc) | P(Q1) | Set 2 vs set 6 | Most probable consistent set |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in cases:
        p = c["p_fault"]
        amps_text = []
        for a in c["readings_A"]:
            amps_text.append(str(a))
        lines.append(f"| {c['case']} | {', '.join(amps_text)} | "
                     f"{p['Aa']} | {p['Ab']} | {p['Ac']} | {p['Q1']} | "
                     f"{c['p_set2_vs_set6']:.0%} / {1 - c['p_set2_vs_set6']:.0%} | "
                     f"set {c['best_consistent_set']} |")
    text = "\n".join(lines) + "\n"
    (RESULTS / "gnn_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
