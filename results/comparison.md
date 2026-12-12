# Three methods on the same bay

Test set: the same 20,000 synthetic readings (seed 99) as `gnn_results.md`.
Exact-set accuracy: the share of readings where the method names exactly the
faulty variables. The Lagrange column is the normalised-Lagrange-multiplier test
(Clements and Simoes-Costa 1998; Zhu and Abur 2005) on continuous currents,
threshold 3.0. See `src/bayvalidity/lagrange.py` for the model.

| Subset | n | 1995 truth table | Normalised Lagrange multipliers | GNN + consistent decoding |
| --- | --- | --- | --- | --- |
| all | 20000 | 0.533 | 0.525 | 0.554 |
| 0 faults | 6038 | 1.000 | 0.994 | 1.000 |
| 1 fault | 8022 | 0.484 | 0.483 | 0.478 |
| 2 faults | 5940 | 0.125 | 0.106 | 0.203 |
| 1 fault, meter | 3460 | 1.000 | 0.998 | 1.000 |
| 1 fault, switch signalled open but closed | 2282 | 0.184 | 0.184 | 0.163 |
| 1 fault, switch signalled closed but open | 2280 | 0.000 | 0.000 | 0.000 |
| truth table tied | 978 | 0.441 | 0.421 | 0.717 |
| worked-example bit pattern | 34 | 0.500 | 0.382 | 0.941 |

The Lagrange test hit an exact tie (Q1 and QS1 share one constraint) in 1.7% of readings; ties go to Q1.

## The worked example

Signalled Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. The paper's tie is set 2 (PAc and Q1)
against set 6 (PAa and PAb).

| Case | Ia, Ib, Ic (A) | Blamed, sigma = 2 A + 3 % | Blamed, sigma = 2 A |
| --- | --- | --- | --- |
| A: phases a and b carry a balanced load | 412.0, 405.0, 1.3 | Aa (28.69), Ab (28.62) | Q1 (236.22), Ac (166.24) |
| B: phases a and b read small, unequal values | 17.0, 26.0, 1.1 | Ab (9.35), Aa (6.77) | Ab (13.0), Aa (8.5) |
| C: balanced but low, near the pickup range | 36.0, 37.0, 1.2 | Ab (11.9), Aa (11.69) | Q1 (21.42), Ac (14.41) |

## Sensitivity to the meter error model

The default model gives each meter a standard deviation of 2 A plus 3 % of its
reading, matching the simulator's noise floor and phase unbalance. With a constant
2 A instead:

| Subset | sigma = 2 A + 3 % | sigma = 2 A |
| --- | --- | --- |
| all | 0.525 | 0.474 |
| 0 faults | 0.994 | 0.908 |
| worked-example bit pattern | 0.382 | 0.441 |

In the worked example the classical test sides with whichever meters the error
model trusts more. A meter reading near zero gets a small sigma, so under the
default model it outvotes two meters reading 400 A and the test blames PAa and
PAb (set 6). With a constant sigma it blames Q1 and PAc (set 2). The tie is
broken by an assumption, not by evidence the method can weigh.
