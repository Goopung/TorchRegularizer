"""Gaussian noise on activations and on weights."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, Regularizer
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["GaussianActivationNoise", "GaussianWeightNoise"]


@register
class GaussianActivationNoise(Regularizer):
    """Additive Gaussian noise on activations: ``x + std * eps`` during training.

    Training with input noise is the classical noise regularizer (for small
    noise it acts like a Tikhonov penalty; Bishop, 1995).  With
    ``relative=True`` the noise is scaled by the detached magnitude of each
    activation, ``x + std * |x| * eps``.
    """

    info = MethodInfo(
        name="gaussian_activation_noise", title="Gaussian Activation Noise", family="stochastic",
        distribution="gaussian", granularity="unit", scaling="none needed: the noise has mean zero",
        source="classical; see Bishop, Neural Computation 7(1), 1995, for the link to Tikhonov regularization",
        status="generic",
        notes="Additive noise has no keep probability, so this method does not enter scale-matched comparisons.",
    )
    distribution = "gaussian"
    scaling = "none"

    def __init__(self, std: float = 0.1, relative: bool = False) -> None:
        super().__init__()
        if std < 0:
            raise ValueError("std must not be negative")
        self.std = float(std)
        self.relative = bool(relative)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.std == 0.0:
            return x
        noise = torch.randn_like(x) * self.std
        if self.relative:
            noise = noise * x.detach().abs()
        return x + noise

    def extra_repr(self) -> str:
        return f"std={self.std:g}, relative={self.relative}"


@register
class GaussianWeightNoise(MaskGenerator):
    """Gaussian noise on the weights during training.

    ``relative=False`` (default) adds ``std * eps`` to every weight, the weight
    noise of classical work on noisy training.  ``relative=True`` multiplies
    every weight by ``1 + std * eps``, a Gaussian version of DropConnect.
    Inference uses the weights as they are.

    The equivalent keep probability, ``E[M]^2 / E[M^2]`` for the multiplier
    ``M`` of a weight, is ``w^2 / (w^2 + std^2)`` for additive noise and
    ``1 / (1 + std^2)`` for relative noise.
    """

    info = MethodInfo(
        name="gaussian_weight_noise", title="Gaussian Weight Noise", family="stochastic",
        distribution="gaussian", granularity="connection", scaling="none needed: the noise has mean zero",
        source="classical; see An, Neural Computation 8(3), 1996, on noise in the weights",
        status="generic",
    )
    distribution = "gaussian"

    def __init__(self, std: float = 0.01, relative: bool = False) -> None:
        super().__init__("inverted")
        if std < 0:
            raise ValueError("std must not be negative")
        self.std = float(std)
        self.relative = bool(relative)

    def keep_probability(self, weight: Tensor) -> Tensor:
        if self.relative:
            return weight.new_tensor(1.0 / (1.0 + self.std ** 2))
        squared = weight.detach().pow(2)
        return squared / (squared + self.std ** 2).clamp_min(torch.finfo(weight.dtype).tiny)

    def sample(self, weight: Tensor) -> Tensor:
        if not self.relative:
            raise RuntimeError("additive weight noise is not a multiplicative mask; use the layer's forward")
        return 1.0 + self.std * torch.randn_like(weight)

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        if self.training and self.std > 0.0:
            noise = self.std * torch.randn_like(weight)
            weight = weight * (1.0 + noise) if self.relative else weight + noise
        out = op(x, weight, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return f"std={self.std:g}, relative={self.relative}"
