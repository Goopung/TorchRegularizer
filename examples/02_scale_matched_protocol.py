"""The scale-matched protocol from start to finish.

    python examples/02_scale_matched_protocol.py

1. tune uniform DropConnect by a sweep over keep rates;
2. train the gate (Targeted Dropout) at several targeted fractions and pick the budget-matched operating point;
3. train the scale-matched uniform control of the gate;
4. split the advantage of the gate into structure gain and scale cost;
5. estimate the structural room on the tuned baseline and the alignment of the gate;
6. check the room by retraining with the oracle gate.

A real study uses a validation split for steps 1 and 2 and a test split for step 4.
"""
from __future__ import annotations

from _toy import NOTICE, make_data, network, risk, tr, train

from torchregularizer import analysis as A

SEEDS = range(3)
KEEP_RATES = [0.5, 0.7, 0.9, 1.0]
FRACTIONS = [0.25, 0.5, 0.75]            # gamma of Targeted Dropout; each targeted weight is dropped with alpha = 0.5


def main() -> None:
    print(NOTICE)
    train_data, held_out = make_data()

    def fit(gate_for, seed):
        return train(tr.convert(network(seed), gate_for), train_data)

    # 1. the tuned uniform baseline
    landscape = A.keep_rate_sweep(
        lambda keep: [risk(fit(tr.FixedGate(keep), s), held_out) for s in SEEDS], KEEP_RATES)
    print("\n1. uniform DropConnect over keep rates\n" + str(landscape))

    # 2. the gate at the budget-matched operating point
    runs = {gamma: [fit(tr.TargetedDropout(gamma, 0.5), s) for s in SEEDS] for gamma in FRACTIONS}
    scales = {gamma: sum(A.mean_keep(m) for m in models) / len(models) for gamma, models in runs.items()}
    print("\n2. mean keep rate of the gate after training, by targeted fraction")
    for gamma, scale in scales.items():
        print(f"   gamma = {gamma:.2f}   mean keep {scale:.3f}")
    try:
        gamma = A.budget_matched(scales, landscape.best_keep)
    except ValueError:                      # no fraction keeps as little as the tuned rate
        gamma = max(scales)
    gated = runs[gamma]
    print(f"   operating point: gamma = {gamma:.2f}")

    # 3. the scale-matched control
    control = A.ScaleMatchedControl.from_models(gated)
    matched = [train(control.build(network(s)), train_data) for s in SEEDS]
    tuned = [fit(tr.FixedGate(landscape.best_keep), s) for s in SEEDS]
    print(f"\n3. {control}")

    # 4. structure and scale
    report = A.decompose_gain([risk(m, held_out) for m in gated], [risk(m, held_out) for m in matched],
                              [risk(m, held_out) for m in tuned], paired=True)
    print("\n4. decomposition of the gain\n" + str(report))

    # 5. room and alignment
    room = A.estimate_room(tuned[0], [held_out])
    print("\n5. structural room of the held-out data (tuned baseline, seed 0)\n" + str(room))
    print("\n   alignment of the gate (seed 0)\n" + str(A.estimate_alignment(gated[0], [held_out])))

    # 6. the oracle check: the same initial weights, the gate fixed at the estimated optimum
    oracle_gate = room.curvature.oracle_gate()
    oracle = train(tr.convert(network(0), lambda name, layer: tr.FixedGate(oracle_gate[name])), train_data)
    gain = risk(tuned[0], held_out) - risk(oracle, held_out)
    print(f"\n6. oracle check: uniform gate {risk(tuned[0], held_out):.4f}, oracle gate {risk(oracle, held_out):.4f}, "
          f"realised gain {gain:+.4f}")
    print(f"   predicted by the quadratic model: feasible {room.feasible:.4f}, held out {room.held_out:.4f}")


if __name__ == "__main__":
    main()
