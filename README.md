# From truth tables to graph neural networks: validating switch states and measurements in a switchgear bay

This repository does two things.

1. It reproduces, in Python, the validity-control method of Anishchenko and Sule (1995): Table 1, detection, localisation to the nearest consistent state, stratification of tied candidates by prior error probabilities, and correction.
2. It trains a small graph neural network on the same switchgear bay, using continuous ammeter readings in place of single bits. On synthetic data, the GNN resolves the paper's ambiguous worked example, which the one-bit method can only report as a tie.

It is a prototype for a PhD proposal on learned validation of telemetry and switch states. The data is synthetic and the model is small. The aim is to show the idea working end to end, not to claim a field result.

**New to substations or graph neural networks?** Start with the [plain-language explainer](EXPLAINER.md), or [open the interactive 3D model of the bay](https://credenceng.github.io/bay-validity-control/).

## The 1995 method

> V. A. Anishchenko and Itopa Malik Sule, "Combined validity control of switching apparatus position signalling and analog variable measurements" (Комбинированный контроль достоверности сигнализации положения коммутационной аппаратуры и измерений аналоговых переменных), *Energetika (Proceedings of CIS Higher Education Institutions and Power Engineering Associations)*, 1995, No. 3–4, pp. 52–56.

The paper's worked case is one bay of a station switchgear: circuit breaker Q1, line disconnector QS1, bus disconnectors QS2 and QS3 on a double busbar, and ammeters PAa, PAb, PAc on the three phases. Each switch is one bit (open or closed). Each current is also one bit: present if it exceeds a dead band α, otherwise absent. Of the 2⁷ = 128 combinations, 19 are technologically consistent. These form Table 1.

- **Detection.** A measured set that matches no row of Table 1 contains an error.
- **Localisation.** The suspect variables are those that differ from the nearest row.
- **Stratification.** If several rows are equally near, the candidates are ranked by prior error probabilities estimated from operating statistics.
- **Correction.** A switch value is flipped. An analog value is replaced by the last valid reading, or by the tabulated value.

`src/bayvalidity/bay.py` derives the 19 consistent states from the topology, using the rule that current needs Q1, QS1 and at least one bus disconnector closed, with open-phase operation excluded. The tests check that this derived table equals the table transcribed from the paper, set for set.

### The worked example

The paper's example reads PAa = 1, PAb = 1, PAc = 0 with Q1 = 0, QS1 = 1, QS2 = 0, QS3 = 1. Two rows are equally near:

- **Set 2.** PAc and Q1 are wrong: the bay is carrying load, phase c's meter has failed, and Q1's signal is stuck on "open".
- **Set 6.** PAa and PAb are wrong: the bay is dead, and two meters are picking up interference.

With equal priors the method can only report a tie. If signalling errors are taken to be more likely than measurement errors, as the paper suggests is common, set 2 is ranked first. Either way the answer comes from the priors, not from the readings, because the one-bit encoding has discarded the information that would separate the two cases. See [`results/table1.md`](results/table1.md).

## The GNN

`src/bayvalidity/gnn.py` represents the bay as its physical graph: five electrical nodes, four switch nodes and three ammeter nodes, with 12 nodes in all. Each node carries its type, its signalled position (for switches), and its reading on a log scale (for ammeters). Six rounds of message passing are followed by a per-device fault probability. The model does not enumerate states, so the same weights could in principle run on a larger graph. The truth table, by contrast, grows as 2^(nK + nA).

An optional decoding step, *consistent decoding*, picks the most probable set of faults whose corrected state is a row of Table 1. Here the table becomes a hard physical constraint, and the GNN supplies the probabilities.

### Synthetic data

`src/bayvalidity/simulate.py` documents every assumption it makes:

- dead band of 10 A, with an interference floor of a few amperes
- balanced loads from 30 A to 1200 A, or an unloaded line
- uniformly random switch positions
- 0, 1 or 2 faults per sample

Every injected fault flips the one-bit value of its variable, so both methods face the same faults. A dead meter on a live phase reads about 0 A. Spurious pickup on a dead phase reads 12 A to 50 A.

### Results

Test set of 20,000 synthetic readings. "Exact-set accuracy" counts a reading as correct only if the method names exactly the faulty variables.

| Subset | n | Truth table + stratification | Truth table, ties resolved perfectly | GNN + consistent decoding |
| --- | --- | --- | --- | --- |
| all | 20,000 | 0.533 | 0.560 | 0.554 |
| 1 fault | 8,022 | 0.484 | 0.492 | 0.478 |
| 2 faults | 5,940 | 0.125 | 0.203 | 0.203 |
| truth table tied (more than one nearest set) | 978 | 0.441 | 0.983 | 0.717 |
| the worked example's bit pattern | 34 | 0.500 | 1.000 | 0.941 |

Full table: [`results/gnn_results.md`](results/gnn_results.md).

**How to read this.**

- **Most errors are invisible to both methods.** In this bay, 16 of the 19 consistent states have no current. A single switch error on a dead or unloaded bay therefore turns one consistent state into another, and no method that sees only these seven variables can detect it. This is why single-fault accuracy is below 0.5 for every method, including the perfect tie-breaker. It is the paper's own closing point: earthing switches, voltmeters and wattmeters are needed to see more.
- **Where the information exists, the GNN recovers it.** On readings where the truth table is tied, the GNN names the right faults 72 % of the time, against 44 % for stratification by priors. Overall it comes within one point of the best that perfect tie-breaking could achieve, without being told which cases are ties.

![GNN probability of set 2 versus set 6 as the phase a and b reading increases](results/worked_example_sweep.png)

**The worked example, resolved.** All three readings below are the same bit pattern to the 1995 method.

| Ia, Ib, Ic (A) | GNN: set 2 vs set 6 |
| --- | --- |
| 412, 405, 1.3: balanced load on a and b | 100 % / 0 %: PAc and Q1 are wrong |
| 17, 26, 1.1: small, unequal readings | 0 % / 100 %: PAa and PAb are wrong |
| 36, 37, 1.2: inside the simulated pickup range | 2 % / 98 % |

## The classical baseline: normalised Lagrange multipliers

The established way to catch breaker status errors is topology-error identification inside state estimation: each signalled status becomes a constraint, and a status is blamed when its normalised Lagrange multiplier is the largest test value above 3.0 (Clements and Simões-Costa, 1998; tested at substation level by Zhu and Abur, PSERC report 05-57, 2005). [`src/bayvalidity/lagrange.py`](src/bayvalidity/lagrange.py) cuts that method down to this bay and runs it on the same continuous currents the GNN sees.

| Subset | n | 1995 truth table | Normalised Lagrange multipliers | GNN + consistent decoding |
| --- | --- | --- | --- | --- |
| All | 20,000 | 0.533 | 0.525 | 0.554 |
| 1 fault | 8,022 | 0.484 | 0.483 | 0.478 |
| 2 faults | 5,940 | 0.125 | 0.106 | 0.203 |
| Switch signalled closed but really open (1 fault) | 2,280 | 0.000 | 0.000 | 0.000 |
| Truth table tied | 978 | 0.441 | 0.421 | 0.717 |
| Worked-example bit pattern | 34 | 0.500 | 0.382 | 0.941 |

What this shows:

- **On single faults the three methods are level.** Continuous readings alone do not help the classical test; it scores the same as the 1995 table.
- **Some errors are invisible to every method.** A switch signalled closed that is really open leaves the line dead, which an unloaded line also does. No method scores above zero there. Only extra measurements, such as the voltmeters the paper proposes, can change that.
- **The bay is too sparse for the classical test.** With no voltage measurements, a closed switch gives the estimator no constraint, and Q1 and QS1 give the same one. They form a "critical pair" in Zhu and Abur's sense: detectable, never separable.
- **The classical test breaks the worked-example tie through its error model.** With each meter's error set to 2 A plus 3 % of its reading, a meter reading near zero outvotes two meters reading 400 A, and the test blames PAa and PAb. With a constant 2 A it blames Q1 and PAc instead, but false alarms on healthy readings rise from 0.6 % to 9 %. The answer comes from an assumption. The GNN learns the trade-off from data, with the caveat on the simulator below.

Full results and the sensitivity check: [`results/comparison.md`](results/comparison.md).

## Limitations

- **The decision boundary comes from the simulator.** The GNN switches from set 6 to set 2 at about 50 A, which is exactly where the simulated pickup range ends. It has learned what the simulator encodes. The result shows that magnitudes carry the missing information. It does not show where the boundary lies in a real substation, which needs real or physically modelled interference and failure data.
- **The priors are artificial.** All seven variables fail at the same rate here, so stratification has nothing to work with. Real operating statistics would favour one side, as the paper notes.
- **One bay, one fixed topology.** The claimed advantage over the table, scaling with the graph and following topology changes, is not yet tested.

## Next steps

1. Rebuild the bay in pandapower and generate the readings from load flow, not from a hand-written model.
2. Extend to several bays and a bus coupler. Measure how the truth table grows, and test whether the GNN trained on one layout transfers to another.
3. Add the extra variables the paper proposes (voltmeters, earthing switches, power meters) and measure how much of the invisible-error region they recover.
4. Replace random faults with adversarial ones (false-data injection), and compare with published GNN detectors.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q                      # Table 1, the worked example, the baseline
python scripts/reproduce_table1.py       # writes results/table1.md
python scripts/train_gnn.py              # trains (2-3 min on CPU), writes results/
python scripts/plot_sweep.py             # writes results/worked_example_sweep.png
python scripts/compare_baselines.py      # truth table vs Lagrange vs GNN, writes results/comparison.md
```

Seeds are fixed. Results may differ slightly across PyTorch versions and hardware.

## Layout

```
src/bayvalidity/bay.py          topology, consistency rule, Table 1 as transcribed
src/bayvalidity/truth_table.py  the 1995 algorithm (Fig. 2 of the paper)
src/bayvalidity/simulate.py     synthetic continuous readings with injected faults
src/bayvalidity/gnn.py          the message-passing GNN
src/bayvalidity/lagrange.py     classical baseline: normalised Lagrange multipliers
scripts/                        reproduction, training, figure
figures/bay_3d.png              still of the 3D model of the bay, used in the explainer
docs/index.html                 interactive 3D model of the bay (served by GitHub Pages)
tests/                          checks against the paper
results/                        generated outputs and trained weights
```

## Licence

MIT. See [LICENSE](LICENSE).
