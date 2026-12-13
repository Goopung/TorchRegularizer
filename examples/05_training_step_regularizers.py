"""Regularizers that are not layers: where each one goes in a training step.

    python examples/05_training_step_regularizers.py

The same small network is trained eight times.  Each run changes one thing in
the training step: the objective, the optimizer, a projection after the update,
or the moment at which training stops.
"""
from __future__ import annotations

from _toy import NOTICE, make_data, network, risk, tr

import torch
from torch import nn

from torchregularizer import data, losses, optim, penalties

STEPS = 300


def plain(model, x, y):
    return nn.functional.cross_entropy(model(x), y)


def mixup(model, x, y, mix=data.Mixup(alpha=0.4)):
    mixed, index, lam = mix(x)                                  # the batch mixed with a shuffled copy of itself
    return data.mixed_loss(nn.functional.cross_entropy, model(mixed), y, index, lam)


def smooth(model, x, y, vat=losses.VATLoss(eps=1.0, xi=1e-2)):
    # the paper's xi = 1e-6 is too small for single precision on a network this small; see the method card
    logits = model(x)
    return nn.functional.cross_entropy(logits, y) + vat(model, x, logits)


def flooded(model, x, y):
    return losses.flooding(plain(model, x, y), level=0.05)      # the training loss floats around 0.05


def input_gradient(model, x, y):
    x = x.detach().requires_grad_(True)                         # the penalty differentiates with respect to x
    per_example = nn.functional.cross_entropy(model(x), y, reduction="none")
    return per_example.mean() + 0.1 * penalties.input_gradient_penalty(per_example, x)


def fit(train_data, validation, objective=plain, *, sam=False, max_norm=None, patience=None):
    x, y = train_data
    model = network()
    base = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    sharp = optim.SAM(base, rho=0.05) if sam else None          # wraps the optimizer
    constraint = penalties.MaxNorm(model, max_norm=max_norm) if max_norm else None
    stopper = optim.EarlyStopping(patience=patience) if patience else None
    model.train()
    steps = 0
    for steps in range(1, STEPS + 1):

        def closure():
            base.zero_grad()
            loss = objective(model, x, y)
            loss.backward()
            return loss

        if sharp is not None:
            sharp.step(closure)                                 # the gradient at w, then at w + e(w)
        else:
            closure()
            base.step()
        if constraint is not None:
            constraint.step()                                   # project the weights after the update
        if stopper is not None and steps % 10 == 0:
            stop = stopper.step(risk(model.eval(), validation), model)
            model.train()
            if stop:
                break
    if stopper is not None:
        stopper.restore(model)                                  # the weights at the best validation loss
    return model.eval(), steps


def main() -> None:
    print(NOTICE)
    (x, y), held_out = make_data()
    train_data, validation = (x[:384], y[:384]), (x[384:], y[384:])
    runs = {
        "SGD with momentum": {},
        "mixup": {"objective": mixup},
        "virtual adversarial training": {"objective": smooth},
        "flooding": {"objective": flooded},
        "input-gradient penalty": {"objective": input_gradient},
        "SAM": {"sam": True},
        "max-norm constraint": {"max_norm": 1.5},
        "early stopping": {"patience": 3},
    }
    print(f"\n{'what changes':<30} {'steps':>5} {'training loss':>14} {'held-out loss':>14}")
    for name, options in runs.items():
        torch.manual_seed(0)
        model, steps = fit(train_data, validation, **options)
        print(f"{name:<30} {steps:>5d} {risk(model, train_data):>14.4f} {risk(model, held_out):>14.4f}")
    print("\nevery run trains on 384 examples; only early stopping looks at the other 128, every 10 steps")
    print("no value was tuned: the table shows where each method plugs in, not which one is better")
    print(f"methods of this kind in the library: {len(tr.available('loss'))} losses, "
          f"{len(tr.available('penalty'))} penalties and constraints, {len(tr.available('optimization'))} "
          f"for the optimizer, {len(tr.available('data'))} on the data")


if __name__ == "__main__":
    main()
