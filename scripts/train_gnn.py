"""Train the bay GNN on continuous readings and compare it with the 1995 truth table.

Writes results/gnn_results.md, results/metrics.json, results/sweep.csv and
results/bay_gnn.pt. Fixed seeds; runs in two to three minutes on a laptop CPU.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bayvalidity.bay import TABLE_1, VARIABLES  # noqa: E402
from bayvalidity import truth_table as tt  # noqa: E402
from bayvalidity.simulate import sample, to_bits  # noqa: E402
from bayvalidity.gnn import BayGNN, features  # noqa: E402

RESULTS = ROOT / "results"
WORKED_SWITCHES = np.array([[0, 1, 0, 1]])        # Q1, QS1, QS2, QS3 as signalled
WORKED_CASES = [
    ("A: phases a and b carry a balanced load", (412.0, 405.0, 1.3)),
    ("B: phases a and b read small, unequal values", (17.0, 26.0, 1.1)),
    ("C: balanced but low, near the pickup range", (36.0, 37.0, 1.2)),
]


def train(seed=0, n_train=100_000, n_val=10_000, epochs=15, batch=512):
    torch.manual_seed(seed)
    r_tr, s_tr, y_tr = sample(n_train, seed=seed + 1)
    r_va, s_va, y_va = sample(n_val, seed=seed + 2)
    x_tr, x_va = features(r_tr, s_tr), features(r_va, s_va)
    y_tr, y_va = torch.tensor(y_tr, dtype=torch.float32), torch.tensor(y_va, dtype=torch.float32)

    model = BayGNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        for i in range(0, n_train, batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(x_tr[idx]), y_tr[idx])
            loss.backward()
            opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            pv = model(x_va) > 0
            acc = (pv == y_va.bool()).all(dim=1).float().mean().item()
        print(f"epoch {ep + 1:2d}  val exact-set accuracy {acc:.4f}")
    # priors for the 1995 stratification step, estimated from "retrospective" training data
    p_error = dict(zip(VARIABLES, y_tr.mean(dim=0).tolist()))
    return model, p_error


def decode(prob, bits):
    """Most probable fault mask whose corrected state is a row of Table 1.

    The table is used here as a hard physical constraint; the GNN supplies the
    probabilities. Returns the mask and, for each reading, the probabilities of
    the two best consistent hypotheses normalised against each other.
    """
    table = np.array(TABLE_1)                                     # (19, 7)
    masks = bits[:, None, :] ^ table[None, :, :]                  # (n, 19, 7)
    lp = np.log(np.clip(prob, 1e-6, 1 - 1e-6))[:, None, :]
    lq = np.log(np.clip(1 - prob, 1e-6, 1 - 1e-6))[:, None, :]
    score = (masks * lp + (1 - masks) * lq).sum(axis=2)           # (n, 19)
    order = np.argsort(-score, axis=1)
    best = masks[np.arange(len(bits)), order[:, 0]]
    s1 = score[np.arange(len(bits)), order[:, 0]]
    s2 = score[np.arange(len(bits)), order[:, 1]]
    p_best = 1 / (1 + np.exp(s2 - s1))
    return best, order[:, :2] + 1, p_best


def baseline(bits, p_error):
    """Return (predicted fault mask, true-set-among-ties flag function inputs)."""
    preds, tied_sets = [], []
    for b in bits:
        r = tt.run(tuple(int(v) for v in b), p_error=p_error)
        if r.valid:
            preds.append(np.zeros(7, dtype=int))
            tied_sets.append([np.zeros(7, dtype=int)])
            continue
        masks = [np.array([v in h.suspects for v in VARIABLES], dtype=int) for h in r.hypotheses]
        preds.append(masks[0])
        tied_sets.append(masks)
    return np.array(preds), tied_sets


def main():
    RESULTS.mkdir(exist_ok=True)
    model, p_error = train()
    torch.save(model.state_dict(), RESULTS / "bay_gnn.pt")

    r_te, s_te, y_te = sample(20_000, seed=99)
    bits = to_bits(r_te, s_te)
    with torch.no_grad():
        prob = torch.sigmoid(model(features(r_te, s_te))).numpy()
    gnn_pred = (prob > 0.5).astype(int)
    gnn_dec, _, _ = decode(prob, bits)
    tt_pred, tied = baseline(bits, p_error)
    n_tied = np.array([len(t) for t in tied])
    oracle = np.array([any((m == y).all() for m in t) for t, y in zip(tied, y_te)])

    def exact(pred, mask):
        return float((pred[mask] == y_te[mask]).all(axis=1).mean())

    nf = y_te.sum(axis=1)
    groups = {"all": np.ones(len(y_te), bool), "0 faults": nf == 0,
              "1 fault": nf == 1, "2 faults": nf == 2,
              "truth table tied (>1 nearest set)": n_tied > 1}
    example = (bits == np.array([1, 1, 0, 0, 1, 0, 1])).all(axis=1)
    groups["readings with the worked-example bit pattern"] = example

    metrics = {}
    for name, m in groups.items():
        metrics[name] = {
            "n": int(m.sum()),
            "truth_table": exact(tt_pred, m),
            "truth_table_if_ties_resolved_perfectly": float(oracle[m].mean()),
            "gnn": exact(gnn_pred, m),
            "gnn_consistent_decoding": exact(gnn_dec, m),
        }

    # the worked example with continuous readings
    cases = []
    for label, amps in WORKED_CASES:
        rd = np.array([amps])
        with torch.no_grad():
            p = torch.sigmoid(model(features(rd, WORKED_SWITCHES))).numpy()
        b = to_bits(rd, WORKED_SWITCHES)
        best, _, _ = decode(p, b)
        # the paper's two tied candidates, weighed against each other
        lp, lq = np.log(np.clip(p[0], 1e-6, 1)), np.log(np.clip(1 - p[0], 1e-6, 1))
        s2, s6 = ((m * lp + (1 - m) * lq).sum() for m in
                  (b[0] ^ np.array(TABLE_1[1]), b[0] ^ np.array(TABLE_1[5])))
        best_set = int(np.where((np.array(TABLE_1) == (b[0] ^ best[0])).all(axis=1))[0][0]) + 1
        cases.append({"case": label, "readings_A": amps,
                      "p_fault": dict(zip(VARIABLES, [round(float(v), 3) for v in p[0]])),
                      "best_consistent_set": best_set,
                      "p_set2_vs_set6": round(float(1 / (1 + np.exp(s6 - s2))), 3)})

    # sweep Ia = Ib from just above the dead band to full load
    xs = np.exp(np.linspace(np.log(10.5), np.log(1200), 120))
    rd = np.stack([xs, xs * 1.01, np.full_like(xs, 1.2)], axis=1)
    with torch.no_grad():
        ps = torch.sigmoid(model(features(rd, np.repeat(WORKED_SWITCHES, len(xs), 0)))).numpy()
    with open(RESULTS / "sweep.csv", "w") as f:
        f.write("Ia_A," + ",".join(f"p_{v}" for v in VARIABLES) + "\n")
        for x, p in zip(xs, ps):
            f.write(f"{x:.2f}," + ",".join(f"{v:.4f}" for v in p) + "\n")

    json.dump({"priors": p_error, "metrics": metrics, "worked_example": cases},
              open(RESULTS / "metrics.json", "w"), indent=2)

    lines = ["# GNN versus the 1995 truth table\n",
             "Test set: 20,000 synthetic readings (seed 99). Exact-set accuracy: the share of",
             "readings where the method names exactly the faulty variables, no more, no fewer.\n",
             "| Subset | n | Truth table + stratification | Truth table, ties resolved perfectly | GNN, threshold 0.5 | GNN + consistent decoding |",
             "| --- | --- | --- | --- | --- | --- |"]
    for name, m in metrics.items():
        lines.append(f"| {name} | {m['n']} | {m['truth_table']:.3f} | "
                     f"{m['truth_table_if_ties_resolved_perfectly']:.3f} | {m['gnn']:.3f} | "
                     f"{m['gnn_consistent_decoding']:.3f} |")
    lines += ["\n## The worked example with continuous readings\n",
              "Signalled: Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. In one-bit form every case below is",
              "PAa = 1, PAb = 1, PAc = 0, which the truth table cannot split between",
              "set 2 (PAc and Q1 wrong) and set 6 (PAa and PAb wrong).\n",
              "| Case | Ia, Ib, Ic (A) | P(PAa) | P(PAb) | P(PAc) | P(Q1) | Set 2 vs set 6 | Most probable consistent set |",
              "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c in cases:
        p = c["p_fault"]
        lines.append(f"| {c['case']} | {', '.join(str(a) for a in c['readings_A'])} | "
                     f"{p['Aa']} | {p['Ab']} | {p['Ac']} | {p['Q1']} | "
                     f"{c['p_set2_vs_set6']:.0%} / {1 - c['p_set2_vs_set6']:.0%} | "
                     f"set {c['best_consistent_set']} |")
    text = "\n".join(lines) + "\n"
    (RESULTS / "gnn_results.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
