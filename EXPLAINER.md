# What this repository shows, in plain terms

This page is for readers who are not specialists in substations or in machine learning. The [README](README.md) has the technical detail.

## The problem: the control room cannot see the equipment

A substation is controlled from a room that never sees the equipment directly. It sees signals. Each circuit breaker and disconnector reports "open" or "closed". Each meter reports a current. Operators and automatic systems act on those signals.

Signals can be wrong. An auxiliary contact sticks and a closed breaker reports "open". A current transformer fails and reads zero on a phase that is carrying load. Interference makes a meter on a dead circuit show a small current. Acting on a wrong signal can mean switching the wrong equipment, or missing a real fault.

The question is how to tell, from the signals alone, which of them to trust.

## What "bay" means here

A substation is built from repeated units called bays. A bay is the group of equipment that connects one circuit to the substation's busbars, the common conductors every circuit draws from. That circuit might be an outgoing line, a transformer or a bus coupler. A substation has many bays side by side, all hanging off the same busbars.

The bay in the 1995 paper (its Fig. 1) connects an outgoing line to a double busbar. It contains:

- **circuit breaker Q1**, which switches the load current on and off and interrupts faults;
- **bus disconnectors QS2 and QS3**, which choose whether the line is fed from busbar 1 or busbar 2;
- **line disconnector QS1**, which isolates the line side for maintenance;
- **current transformers feeding ammeters PAa, PAb and PAc**, one on each of the three phases.

![3D model of the line bay in service: busbar gantry with busbars 1 and 2, bus disconnectors QS2 (open) and QS3 (closed), circuit breaker Q1, current transformers, line disconnector QS1, line gantry, and a panel with the ammeters and position lamps](figures/bay_3d.png)

*The bay in service, drawn as a 3D model for this repository. Red shows load current flowing from busbar 2 out to the line on all three phases. The blue dashed lines are the signal wiring the validity check depends on. The paper gives only the single-line diagram, so the outdoor layout shown here is illustrative.*

**[Open the interactive version](https://credenceng.github.io/bay-validity-control/)** to watch the bay go through a full switching sequence, and to inject signal faults and see the 1995 check catch them. Press both fault buttons while the bay is in service and the check reports the tie from the paper's worked example.

The paper's Russian term is *ячейка распределительного устройства*, literally a "cell" of the switchgear. "Bay" is the usual English word, used in IEC 61850 and in substation engineering generally. Other names for the same thing include "feeder", "line position" and, for indoor metal-clad switchgear, "cubicle". This bay is a line bay, because its circuit is an outgoing line. Extending the work to "several bays" means several such units sharing the same double busbar.

## The 1995 answer: check the signals against the physics

The key idea in Anishchenko and Sule (1995) is that the signals are not independent. They have to agree with one another, because they describe one electrical circuit.

Take the switchgear bay in the paper: one circuit breaker, three disconnectors and three phase ammeters. Current can flow only if the breaker, the line disconnector and at least one bus disconnector are all closed. So if the ammeters show current while the breaker reports "open", something is wrong. Either the breaker signal is wrong, or the readings are.

The method turns every signal into one bit: switch open or closed, current present or absent. It then lists every combination of bits that is physically possible. For this bay, 19 of the 128 combinations are possible. That list is the paper's Table 1, a truth table. The checking then works in three steps:

1. **Detect.** If the observed bits match no row of the table, at least one signal is wrong.
2. **Localise.** Find the possible row that differs from the observation in the fewest signals. Those differing signals are the suspects.
3. **Correct.** Replace each suspect with the value from that row, so that clean data can keep flowing to the control system while the operators are told what looks faulty.

The first half of this repository rebuilds that method in Python. It checks that the table worked out from the circuit matches the table printed in the paper, row for row.

## Where the method gets stuck

The paper's own worked example shows the method's limit. The ammeters on phases a and b show current, and phase c shows none. The breaker reports "open", the line disconnector "closed", and of the bus disconnectors QS3 "closed" and QS2 "open".

Two explanations fit equally well, each needing two signals to be wrong:

- **The bay is carrying load.** The phase c meter has failed, and the breaker's "open" signal is false.
- **The bay is dead.** The breaker really is open, and the meters on phases a and b are picking up interference.

At the level of bits, these two cases look identical. The paper's way out is to fall back on experience: if signalling faults are known to be more common than meter faults, suspect the breaker first. That is a reasonable guess. But it gives the same answer every time this pattern appears, whatever is actually happening in the bay.

## What is lost, and how to get it back

The tie exists because reducing each current to "present or absent" throws information away. Consider what the actual readings would look like in each case:

- **Real load.** Phases a and b read hundreds of amperes, and nearly equal values, as a balanced three-phase load does.
- **Interference.** The readings are small, just over the threshold, and unrelated to each other.

A person looking at the numbers would tell these apart at once. The second half of this repository asks whether a model can learn to do it, so that the method does not have to fall back on a fixed guess.

## The graph neural network

A graph neural network (GNN) is a machine-learning model built on a network of connected parts, here the electrical diagram itself. Each breaker, disconnector, meter and connection point is a node, and the wires are the links between nodes. Each part exchanges information with its neighbours over several rounds, so every part comes to "know" what the rest of the bay is reporting. The model then gives each signal a probability of being wrong.

It is trained on simulated examples. These are many random bay states with realistic noise, some of them with deliberately wrong signals, labelled with which signals were wrong. It sees the actual current values, not just the bits.

The GNN does not replace the physics. A final step accepts only explanations that leave the bay in one of the 19 physically possible states. The table provides the rules, and the model judges which explanation the evidence favours.

## What happened

![As the reading on phases a and b grows, the GNN moves from blaming the meters to blaming the breaker signal and the phase c meter](results/worked_example_sweep.png)

For the same pattern of bits:

| Readings on phases a, b, c | GNN's conclusion |
| --- | --- |
| 412 A, 405 A, 1 A | Real load: the phase c meter and the breaker signal are wrong |
| 17 A, 26 A, 1 A | Dead bay: the meters on phases a and b are picking up interference |

The truth table gives the same answer to both, because to it they are the same observation.

Across 20,000 simulated test cases, among those where the truth table faced a tie, the GNN named the faulty signals correctly 72 % of the time. Breaking the ties with fixed probabilities managed 44 %.

## What this does not show

- **The data is simulated.** The model learned the boundary between "interference" and "real load" that the simulation built in, which sits at 50 A. Real interference and real meter failures would need to be measured or carefully modelled.
- **Many errors are invisible to any method.** In this bay, a wrong switch signal on a bay that carries no current produces another perfectly possible state. Nothing that sees only these seven signals can catch it. The 1995 paper itself ends on this point: more signals must be monitored, such as voltages, earthing switches and power meters.
- **It is one bay.** The claimed advantages over the table, scaling to large substations and coping when the circuit is reconfigured, are the next things to test.

## Why it matters

The same problem now appears at a much larger scale. Microgrids and data-centre power systems are full of switches and sensors, reconfigure often, and are increasingly controlled from remote software, where signals can be delayed, lost or deliberately falsified. A truth table for such a system would be enormous and would have to be rebuilt every time the layout changed. This prototype is a first, small step towards the PhD research: a validator that keeps the physical rules of the 1995 method, uses the full measurements, and follows a changing network.
