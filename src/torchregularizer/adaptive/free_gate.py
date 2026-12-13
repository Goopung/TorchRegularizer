"""A gate with one free keep probability per connection, and the relaxed Bernoulli sample.

One affine layer with weights ``W`` (``d_out x d_in``) and one logit ``phi_ij``
per connection::

    kappa_ij = sigmoid(phi_ij)

    training :  M_ij ~ Bernoulli(kappa_ij),  M^ = M + kappa - stopgrad(kappa),  z = (M^ * W) x + b
    inference:  z = (kappa * W) x + b

The gate is not rescaled during training and the bias is not masked.  With a
constant ``kappa`` the layer is DropConnect in the same convention
(:class:`~torchregularizer.core.mask_generator.FixedGate`).
"""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.mask_generator import MaskGenerator, straight_through
from ..core.registry import register

__all__ = ["FreeGate", "relaxed_bernoulli"]


def relaxed_bernoulli(keep: Tensor, temperature: float, eps: float = 1e-7) -> Tensor:
    """Concrete (relaxed Bernoulli) sample with success probability ``keep``.

    ``sigmoid((logit(keep) + logit(u)) / temperature)`` with ``u`` uniform
    (Maddison et al., 2017; Jang et al., 2017).  Differentiable in ``keep``.
    """
    u = torch.rand_like(keep).clamp(eps, 1.0 - eps)
    k = keep.clamp(eps, 1.0 - eps)
    logit = torch.log(k) - torch.log1p(-k) + torch.log(u) - torch.log1p(-u)
    return torch.sigmoid(logit / temperature)


@register
class FreeGate(MaskGenerator):
    """An unconstrained gate: one free logit per connection, trained through the mask.

    A control for learned gates: it asks whether a constrained family is needed
    or any learnable gate would do.  ``kappa_ij = sigmoid(phi_ij)`` with a
    straight-through Bernoulli mask.  The initial keep probability is a choice
    of the caller.
    """

    info = MethodInfo(
        name="free_gate", title="Free gate", family="adaptive", distribution="bernoulli",
        granularity="connection",
        scaling="expectation: straight-through mask in training, kappa * W at inference",
        source="a generic construction: one logit per connection with the straight-through estimator of "
               "Bengio, Leonard, Courville, arXiv:1308.3432",
        status="generic",
        notes="Not a published method of its own; it serves as a control for learned gates.",
    )

    def __init__(self, init_keep: float = 0.5) -> None:
        super().__init__("expectation")
        if not 0.0 < init_keep < 1.0:
            raise ValueError("init_keep must lie strictly between 0 and 1")
        self.init_keep = float(init_keep)
        self.logit: Optional[Tensor] = None

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        value = math.log(self.init_keep) - math.log1p(-self.init_keep)
        self.logit = nn.Parameter(torch.full_like(weight.detach(), value))

    def keep_probability(self, weight: Tensor) -> Tensor:
        if self.logit is None:
            raise RuntimeError("the gate is not attached to a layer yet")
        return torch.sigmoid(self.logit)

    def sample(self, weight: Tensor) -> Tensor:
        return straight_through(self.keep_probability(weight))

    def extra_repr(self) -> str:
        return f"init_keep={self.init_keep:g}"
