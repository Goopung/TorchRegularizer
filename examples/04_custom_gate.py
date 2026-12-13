"""Write a gate of your own and put it through the same analysis as the built-in ones.

    python examples/04_custom_gate.py
"""
from __future__ import annotations

from _toy import NOTICE, make_data, network, risk, tr, train

import torch
from torch import nn

from torchregularizer import analysis as A


@tr.register
class TemperatureGate(tr.MaskGenerator):
    """Keep probability from the weight magnitude, with a learned bias and temperature per layer.

    ``kappa = sigmoid((|w| / mean|w| - 1) / temperature + bias)``; the mask is
    sampled with a straight-through gradient, so that the two gate parameters
    are trained by the task loss.
    """

    info = tr.MethodInfo(
        name="temperature_gate", title="Temperature gate", family="adaptive", distribution="bernoulli",
        granularity="connection", scaling="expectation", source="an example of this library", status="generic",
    )

    def __init__(self, init_keep: float = 0.8) -> None:
        super().__init__("expectation")
        self.bias = nn.Parameter(torch.logit(torch.tensor(init_keep)))
        self.log_temperature = nn.Parameter(torch.zeros(()))

    def keep_probability(self, weight):
        size = weight.detach().abs()
        return torch.sigmoid((size / size.mean() - 1.0) / self.log_temperature.exp() + self.bias)

    def sample(self, weight):
        return tr.straight_through(self.keep_probability(weight))


def main() -> None:
    print(NOTICE)
    train_data, held_out = make_data()
    model = train(tr.convert(network(), tr.create("temperature_gate", init_keep=0.8)), train_data)
    print(f"\n{tr.info('temperature_gate').title}: {len(tr.gate_parameters(model))} gate parameters, "
          f"held-out loss {risk(model, held_out):.4f}\n")
    print(A.keep_statistics(model))

    # the same control and the same measurements as for any built-in gate
    control = A.ScaleMatchedControl.from_model(model)
    matched = train(control.build(network()), train_data)
    print(f"\nscale-matched control at keep {control.keep:.3f}: held-out loss {risk(matched, held_out):.4f}")
    print(f"structure gain {risk(matched, held_out) - risk(model, held_out):+.4f} (one seed)\n")
    print(A.estimate_alignment(model, [held_out]))

    folded = tr.fold(model)
    same = torch.allclose(folded(held_out[0]), model(held_out[0]), atol=1e-5)
    print(f"\nfolded into plain layers: {'same outputs' if same else 'outputs differ'}")


if __name__ == "__main__":
    main()
