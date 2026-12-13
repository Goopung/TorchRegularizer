"""Standout: adaptive dropout whose keep probability depends on the input (Ba & Frey, 2013)."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer
from ..core.registry import register

__all__ = ["Standout"]


@register
class Standout(Regularizer):
    """Standout in the weight-tied form that the paper uses for its experiments.

    The module *replaces the activation function* of a layer.  It receives the
    pre-activations ``z = W a + b`` and returns::

        training :  m * g(z),   m ~ Bernoulli(k),   k = sigmoid(alpha * z + beta)
        inference:  k * g(z)

    so a unit that responds strongly to the input is kept more often.  The keep
    probability shares the weights of the layer (the paper's second algorithm,
    "used for the experiments in the rest of the paper") and is treated as a
    constant in the backward pass: the paper's learning rule drops the
    derivative of the probability with respect to the weights (its Eq. 4).

    Parameters
    ----------
    activation:
        The activation ``g`` of the layer; the paper uses rectified linear units.
    alpha, beta:
        Sensitivity and shift of the keep probability.  The paper searches both
        in ``{-2, -1.5, ..., 2}`` and reports ``alpha = 1`` with ``beta = 0``
        (MNIST) or ``beta = 1`` (NORB) as best.

    Example
    -------
    ``nn.Sequential(nn.Linear(784, 1000), Standout(nn.ReLU()), nn.Linear(1000, 10))``
    """

    info = MethodInfo(
        name="standout", title="Standout", family="adaptive", distribution="bernoulli", granularity="unit",
        scaling="expectation: no rescaling in training, activations multiplied by the keep probability at inference",
        source="Ba and Frey, NeurIPS 2013 (Algorithm 1 and its weight-tied variant; Eq. 3-4)",
        status="paper",
        notes="Only the weight-tied variant; the variant with a separately trained standout network is not "
              "implemented. The paper prints the test-time rule without alpha and beta; they are included here "
              "for consistency with its Algorithm 1.",
    )
    input_dependent = True
    scaling = "expectation"

    def __init__(self, activation: Optional[Callable[[Tensor], Tensor]] = None, alpha: float = 1.0,
                 beta: float = 0.0) -> None:
        super().__init__()
        self.activation = activation if activation is not None else nn.ReLU()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.last_keep: Optional[Tensor] = None

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        if feature_dim != -1:
            raise NotImplementedError("Standout is implemented for fully connected layers (units on the last axis)")

    def fixed_input(self, x: Tensor) -> Tensor:
        """With the gate replaced by a constant, the activation function of the layer remains."""
        return self.activation(x)

    def probability(self, pre_activation: Tensor) -> Tensor:
        """Keep probability of every unit for the given pre-activations (no gradient)."""
        return torch.sigmoid(self.alpha * pre_activation.detach() + self.beta)

    def keep_probability(self) -> Optional[Tensor]:
        """Keep probability of each unit averaged over the last batch, or ``None`` before the first call."""
        return self.last_keep

    def forward(self, pre_activation: Tensor) -> Tensor:
        keep = self.probability(pre_activation)
        with torch.no_grad():
            dims = tuple(range(keep.ndim - 1))
            self.last_keep = keep.mean(dim=dims) if dims else keep
        out = self.activation(pre_activation)
        if self.training:
            return out * torch.bernoulli(keep)
        return out * keep

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:g}, beta={self.beta:g}"
