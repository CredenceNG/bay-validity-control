# GNN versus the 1995 truth table

Test set: 20,000 synthetic readings (seed 99). Exact-set accuracy: the share of
readings where the method names exactly the faulty variables, no more, no fewer.

| Subset | n | Truth table + stratification | Truth table, ties resolved perfectly | GNN, threshold 0.5 | GNN + consistent decoding |
| --- | --- | --- | --- | --- | --- |
| all | 20000 | 0.533 | 0.560 | 0.552 | 0.554 |
| 0 faults | 6038 | 1.000 | 1.000 | 1.000 | 1.000 |
| 1 fault | 8022 | 0.484 | 0.492 | 0.478 | 0.478 |
| 2 faults | 5940 | 0.125 | 0.203 | 0.196 | 0.203 |
| truth table tied (>1 nearest set) | 978 | 0.441 | 0.983 | 0.680 | 0.717 |
| readings with the worked-example bit pattern | 34 | 0.500 | 1.000 | 0.941 | 0.941 |

## The worked example with continuous readings

Signalled: Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. In one-bit form every case below is
PAa = 1, PAb = 1, PAc = 0, which the truth table cannot split between
set 2 (PAc and Q1 wrong) and set 6 (PAa and PAb wrong).

| Case | Ia, Ib, Ic (A) | P(PAa) | P(PAb) | P(PAc) | P(Q1) | Set 2 vs set 6 | Most probable consistent set |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A: phases a and b carry a balanced load | 412.0, 405.0, 1.3 | 0.0 | 0.0 | 1.0 | 1.0 | 100% / 0% | set 2 |
| B: phases a and b read small, unequal values | 17.0, 26.0, 1.1 | 1.0 | 1.0 | 0.0 | 0.0 | 0% / 100% | set 6 |
| C: balanced but low, near the pickup range | 36.0, 37.0, 1.2 | 0.729 | 0.731 | 0.249 | 0.294 | 2% / 98% | set 6 |
