"""A small synthetic classification problem shared by the examples.

The labels come from a random teacher network, so the problem has structure to
learn, and everything runs in seconds on a CPU.  Nothing here is data: the
numbers that the examples print show how the tools are used and what their
reports look like.
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    import torchregularizer as tr
except ImportError:                                   # run from the project folder without installing
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    import torchregularizer as tr

import torch
from torch import nn

NOTICE = "synthetic data (labels from a random teacher network); the numbers only illustrate the tools"


def make_data(seed: int = 0, n: int = 512, features: int = 20, classes: int = 4):
    """Training and held-out examples of the toy problem."""
    generator = torch.Generator().manual_seed(seed)
    teacher = nn.Sequential(nn.Linear(features, 16), nn.Tanh(), nn.Linear(16, classes))
    with torch.no_grad():
        for parameter in teacher.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.5)

    def sample():
        inputs = torch.randn(n, features, generator=generator)
        with torch.no_grad():
            return inputs, teacher(inputs).argmax(-1)

    return sample(), sample()


def network(seed: int = 0, features: int = 20, hidden: int = 64, classes: int = 4) -> nn.Sequential:
    """A two-layer perceptron; the same seed gives the same initial weights."""
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(features, hidden), nn.ReLU(), nn.Linear(hidden, classes))


def train(model: nn.Module, data, steps: int = 200, lr: float = 3e-3, penalty_weight: float = 1.0) -> nn.Module:
    """Full-batch AdamW with a separate group for gate parameters; returns the model in evaluation mode."""
    x, y = data
    optimizer = torch.optim.AdamW(tr.param_groups(model, gate_lr=1e-3), lr=lr, weight_decay=0.01)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        loss = nn.functional.cross_entropy(model(x), y) + penalty_weight * tr.penalty(model)
        loss.backward()
        optimizer.step()
    return model.eval()


def risk(model: nn.Module, data) -> float:
    """Cross-entropy on ``data``."""
    x, y = data
    with torch.no_grad():
        return nn.functional.cross_entropy(model(x), y).item()
