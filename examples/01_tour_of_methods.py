"""Train the same small network with every gate of the library and compare what the gates did.

    python examples/01_tour_of_methods.py
"""
from __future__ import annotations

from _toy import NOTICE, make_data, network, risk, tr, train

import torch

GATES = {
    "no regularization": tr.NoDrop(),
    "Dropout": tr.Dropout(0.2),
    "DropConnect": tr.DropConnect(0.2),
    "DropConnect (original)": tr.DropConnect(0.2, mode="original"),
    "Gaussian Dropout": tr.GaussianDropout(0.2),
    "Standout": tr.Standout(torch.nn.ReLU()),
    "Concrete Dropout": tr.ConcreteDropout(*tr.concrete_regularizers(512, classification=True)),
    "Variational Dropout": tr.VariationalDropout(),
    "Guided Dropout": tr.GuidedDropout(p=0.2),
    "Targeted Dropout": tr.TargetedDropout(gamma=0.5, alpha=0.5),
    "SoftDropConnect": tr.SoftDropConnect(0.5),
    "Dynamic DropConnect": tr.DynamicDropConnect(),
    "L0 gate": tr.L0Gate(),
    "Free gate": tr.FreeGate(0.8),
}


def main() -> None:
    print(NOTICE)
    train_data, held_out = make_data()
    print(f"\n{'method':<24} {'mean keep':>9} {'held-out loss':>14} {'gate parameters':>16}  folds")
    for name, gate in GATES.items():
        torch.manual_seed(0)
        model = tr.convert(network(), gate)
        # a KL or L0 term is weighted by one over the size of the training set
        weight = 1.0 / 512 if isinstance(gate, (tr.VariationalDropout, tr.L0Gate)) else 1.0
        train(model, train_data, penalty_weight=weight)
        keep = tr.analysis.mean_keep(model, data=[held_out])
        try:
            folded = tr.fold(model)
            same = torch.allclose(folded(held_out[0]), model(held_out[0]), atol=1e-5)
            folds = "yes" if same else "differs"
        except ValueError:
            folds = "no (the gate depends on the input or is random at inference)"
        gate_parameters = sum(p.numel() for p in tr.gate_parameters(model))
        print(f"{name:<24} {keep:>9.3f} {risk(model, held_out):>14.4f} {gate_parameters:>16d}  {folds}")
    print("\nmean keep is the equivalent keep probability E[m]^2 / E[m^2] for masks that are not Bernoulli")
    print("Variational Dropout and the L0 gate weight their penalty by 1 / N; with N = 512 examples and no "
          "annealing\nthe prior dominates and most weights are pruned, which is what these methods do on so "
          "little data")


if __name__ == "__main__":
    main()
