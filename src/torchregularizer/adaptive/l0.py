"""Hard-concrete gates for L0 regularization (Louizos, Welling, Kingma, ICLR 2018)."""
from __future__ import annotations

import math
from typing import Optional

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, equivalent_keep
from ..core.mask_generator import MaskGenerator
from ..core.registry import register

__all__ = ["L0Gate"]


@register
class L0Gate(MaskGenerator):
    """Stochastic gates in ``[0, 1]`` that can be exactly zero, with a differentiable expected L0 norm.

    One gate is drawn per mini-batch from the hard-concrete distribution::

        u ~ Uniform(0, 1)
        s = sigmoid((log u - log(1 - u) + log_alpha) / beta)
        z = min(1, max(0, s * (zeta - gamma) + gamma))

    and at inference the gate is ``min(1, max(0, sigmoid(log_alpha) * (zeta - gamma) + gamma))``.
    The auxiliary loss is the expected number of non-zero weights,
    ``sum_g |g| * sigmoid(log_alpha_g - beta * log(-gamma / zeta))``, times ``penalty_weight``.

    Parameters
    ----------
    granularity:
        ``"unit"`` (default): one gate per input unit, shared by all weights that
        leave it, which is what the dense layer of the reference code does and
        what prunes whole units.  ``"connection"``: one gate per weight.
    droprate_init:
        The gates start with ``sigmoid(log_alpha) = 1 - droprate_init``
        (0.5 by default in the reference code).
    penalty_weight:
        Coefficient ``lambda`` of the expected L0 norm (1 in the reference code).
    weight_decay:
        Coefficient of an L2 penalty on the weights that is counted only for
        gates that are open: ``0.5 * weight_decay * w^2`` times the probability
        that the gate is open.
    beta, gamma, zeta:
        Temperature and stretch limits; the paper uses 2/3, -0.1 and 1.1.

    Notes
    -----
    :func:`torchregularizer.penalty` returns the sum over the layer.  The
    reference code divides the sum over all layers by the size of the training
    set before adding it to the mean cross-entropy.
    """

    info = MethodInfo(
        name="l0", title="L0 regularization (hard concrete)", family="adaptive", distribution="hard-concrete",
        granularity="unit or connection",
        scaling="deterministic gate at inference, clamp(sigmoid(log_alpha) * (zeta - gamma) + gamma, 0, 1), "
                "not the exact expectation",
        source="Louizos, Welling, Kingma, ICLR 2018; l0_layers.py of AMLab-Amsterdam/L0_regularization",
        status="paper+code",
        notes="For convolutions the unit-level gate acts on input channels; the reference code gates output "
              "feature maps. The keep probability reported for the analysis tools is E[z]^2 / E[z^2], computed "
              "by quadrature.",
    )
    distribution = "hard-concrete"

    def __init__(self, granularity: str = "unit", droprate_init: float = 0.5, penalty_weight: float = 1.0,
                 weight_decay: float = 0.0, beta: float = 2.0 / 3.0, gamma: float = -0.1, zeta: float = 1.1,
                 eps: float = 1e-6) -> None:
        super().__init__("expectation")
        if granularity not in ("unit", "connection"):
            raise ValueError("granularity must be 'unit' or 'connection'")
        if not 0.0 < droprate_init < 1.0:
            raise ValueError("droprate_init must lie strictly between 0 and 1")
        if not (gamma < 0.0 < 1.0 < zeta):
            raise ValueError("the stretch limits must satisfy gamma < 0 and zeta > 1")
        self.granularity = granularity
        self.droprate_init = float(droprate_init)
        self.penalty_weight = float(penalty_weight)
        self.weight_decay = float(weight_decay)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.zeta = float(zeta)
        self.eps = float(eps)
        self.log_alpha: Optional[Tensor] = None

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        if self.granularity == "unit":
            shape = (weight.shape[1],) + (1,) * (weight.ndim - 2)
        else:
            shape = tuple(weight.shape)
        mean = math.log(1.0 - self.droprate_init) - math.log(self.droprate_init)
        init = torch.randn(shape, dtype=weight.dtype, device=weight.device) * 1e-2 + mean
        self.log_alpha = nn.Parameter(init)

    def _stretch(self, s: Tensor) -> Tensor:
        return (s * (self.zeta - self.gamma) + self.gamma).clamp(0.0, 1.0)

    def sample(self, weight: Tensor) -> Tensor:
        u = torch.empty_like(self.log_alpha).uniform_(self.eps, 1.0 - self.eps)
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + self.log_alpha) / self.beta)
        return self._stretch(s)

    def expected(self, weight: Tensor) -> Tensor:
        return self._stretch(torch.sigmoid(self.log_alpha))

    def open_probability(self) -> Tensor:
        """Probability that each gate is non-zero."""
        return torch.sigmoid(self.log_alpha - self.beta * math.log(-self.gamma / self.zeta))

    def keep_probability(self, weight: Tensor) -> Tensor:
        points = 64
        u = (torch.arange(points, dtype=weight.dtype, device=weight.device) + 0.5) / points
        logit = torch.log(u) - torch.log1p(-u)
        s = torch.sigmoid((logit + self.log_alpha.detach().unsqueeze(-1)) / self.beta)
        z = self._stretch(s)
        return equivalent_keep(z.mean(dim=-1), z.pow(2).mean(dim=-1))

    def penalty(self, weight: Tensor) -> Tensor:
        open_prob = self.open_probability()
        if self.granularity == "unit":
            group = weight.numel() / weight.shape[1]
            cost = torch.full_like(open_prob, self.penalty_weight * group)
            if self.weight_decay:
                dims = [d for d in range(weight.ndim) if d != 1]
                squared = weight.pow(2).sum(dim=dims).reshape(open_prob.shape)
                cost = cost + 0.5 * self.weight_decay * squared
        else:
            cost = torch.full_like(open_prob, self.penalty_weight)
            if self.weight_decay:
                cost = cost + 0.5 * self.weight_decay * weight.pow(2)
        return (open_prob * cost).sum()

    def extra_repr(self) -> str:
        return (f"granularity={self.granularity!r}, penalty_weight={self.penalty_weight:g}, "
                f"weight_decay={self.weight_decay:g}, "
                f"beta={self.beta:g}, gamma={self.gamma:g}, zeta={self.zeta:g}")
