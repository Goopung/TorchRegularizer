"""Shared set-up of the test suite.

Run the suite from the project root with::

    python -m unittest discover -s tests

The tests import the package from ``src`` when that folder is next to
``tests``, so no installation is needed.  Set ``TORCHREGULARIZER_TEST_INSTALLED=1``
(or run a copy of this folder that has no ``src`` beside it) to test an
installed package instead.
"""
from __future__ import annotations

import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC = os.path.join(ROOT, "src")
if os.path.isdir(os.path.join(_SRC, "torchregularizer")) and os.environ.get("TORCHREGULARIZER_TEST_INSTALLED") != "1":
    sys.path.insert(0, _SRC)

import torch  # noqa: E402
from torch import nn  # noqa: E402

import torchregularizer as tr  # noqa: E402

__all__ = ["ROOT", "tr", "torch", "nn", "TestCase", "mlp", "batch", "mean_output"]


def _strict(name: str) -> None:
    """Make ``float(t)`` and ``int(t)`` fail for tensors that require a gradient.

    PyTorch warns about this conversion only once per process, so a warning
    filter would catch the first place and hide the others.  Raising here makes
    the suite find every such conversion, in the library and in the tests.
    """
    original = getattr(torch.Tensor, name)

    def convert(self):
        if self.requires_grad:
            raise AssertionError(f"{name} of a tensor that requires grad; detach it or use .item()")
        return original(self)

    setattr(torch.Tensor, name, convert)


_strict("__float__")
_strict("__int__")


class TestCase(unittest.TestCase):
    """Base class: a fixed seed before every test and a tensor comparison."""

    def setUp(self) -> None:
        torch.manual_seed(1234)

    def assertClose(self, a, b, atol: float = 1e-6, rtol: float = 0.0, msg: str = "") -> None:
        a = torch.as_tensor(a, dtype=torch.float64)
        b = torch.as_tensor(b, dtype=torch.float64)
        if a.shape != b.shape:
            a, b = torch.broadcast_tensors(a, b)
        if not torch.allclose(a, b, atol=atol, rtol=rtol, equal_nan=True):
            gap = float((a - b).abs().max()) if a.numel() else 0.0
            self.fail(f"tensors differ (largest gap {gap:.3g}, atol {atol:g}, rtol {rtol:g}) {msg}")


def mlp(d_in: int = 6, hidden: int = 8, d_out: int = 3, bias: bool = True) -> nn.Sequential:
    """A two-layer perceptron with the layers named ``0`` and ``2``."""
    return nn.Sequential(nn.Linear(d_in, hidden, bias=bias), nn.ReLU(), nn.Linear(hidden, d_out, bias=bias))


def batch(n: int = 16, d_in: int = 6, classes: int = 3):
    """Synthetic inputs and labels (random numbers, not data)."""
    return torch.randn(n, d_in), torch.randint(0, classes, (n,))


@torch.no_grad()
def mean_output(module: nn.Module, x: torch.Tensor, passes: int) -> torch.Tensor:
    """Average of ``passes`` forward passes in the current mode."""
    total = torch.zeros_like(module(x))
    for _ in range(passes):
        total += module(x)
    return total / passes
