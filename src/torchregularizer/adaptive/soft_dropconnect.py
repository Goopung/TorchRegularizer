"""SoftDropConnect: connections are attenuated by continuous factors (Lyu, Whitlow, Wang, 2022)."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, check_probability
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["SoftDropConnect"]

_VARIANTS = {"sdc": (0.0, 1.0), "strong": (0.0, 0.5), "weak": (0.5, 1.0)}


@register
class SoftDropConnect(MaskGenerator):
    """DropConnect with a uniform random factor in place of the zero.

    The preprint and the authors' code define two different masks, and only the
    code is a complete specification.

    ``definition="code"`` (default)
        Each weight is selected with probability ``p``.  A selected weight is
        multiplied by ``u ~ Uniform[low, high)``, the others keep the factor 1,
        and all weights are divided by the mean factor
        ``c = 1 - p + p * (low + high) / 2``, so the expected weight is unchanged.
        With ``u = 0`` this is DropConnect with inverted scaling.
    ``definition="paper"``
        Eq. 8 of the preprint read literally: every weight is multiplied by
        ``z ~ Uniform(low, high)`` and the result is divided by ``1 - p``.  The
        mean factor is then ``(low + high) / (2 * (1 - p))``, which is one only
        for particular ``p``; evaluation mode uses this mean.

    Parameters
    ----------
    p:
        Probability that a weight is modulated (``definition="code"``), or the
        rate in the divisor of Eq. 8 (``definition="paper"``).
    low, high:
        Range of the uniform factor.  The paper's variants are SDC ``(0, 1)``,
        SDC-S ``(0, 0.5)`` and SDC-W ``(0.5, 1)``; ``variant`` selects one by
        name (``"sdc"``, ``"strong"``, ``"weak"``).
    sample_at_inference:
        The authors use the method to quantify uncertainty and keep the noise on
        at test time, averaging many passes.  Set this to ``True`` for that
        behaviour, or use :func:`torchregularizer.mc_predict`.  The default is a
        deterministic evaluation mode.

    Notes
    -----
    One mask per forward pass is shared by the mini-batch and the bias is not
    touched, as in the authors' code.  The keep probability reported for the
    analysis tools is the variance-matched one, ``E[m]^2 / E[m^2]``; it is the
    same for every connection.
    """

    info = MethodInfo(
        name="soft_dropconnect", title="SoftDropConnect", family="adaptive", distribution="uniform",
        granularity="connection",
        scaling="code definition: divided by the mean factor, so the expected weight is unchanged",
        source="Lyu, Whitlow, Wang, arXiv:2201.08418v2, 2022 (Eq. 8); layer code of the authors' repository",
        status="paper+code",
        notes="Paper and code disagree on the mask; both are available.",
    )
    distribution = "uniform"

    def __init__(self, p: float = 0.5, low: float = 0.0, high: float = 1.0, *, variant: Optional[str] = None,
                 definition: str = "code", sample_at_inference: bool = False) -> None:
        super().__init__("inverted")
        if variant is not None:
            if variant not in _VARIANTS:
                raise ValueError(f"variant must be one of {sorted(_VARIANTS)}")
            low, high = _VARIANTS[variant]
        if definition not in ("code", "paper"):
            raise ValueError("definition must be 'code' or 'paper'")
        if not 0.0 <= low < high <= 1.0:
            raise ValueError("the factor range must satisfy 0 <= low < high <= 1")
        self.p = check_probability(p, allow_one=definition == "code")
        self.low = float(low)
        self.high = float(high)
        self.definition = definition
        self.sample_at_inference = bool(sample_at_inference)

    @property
    def foldable(self) -> bool:  # type: ignore[override]
        """The gate can be folded into the weight unless it keeps sampling at inference."""
        return not self.sample_at_inference

    # ------------------------------------------------------------------ moments
    @property
    def mean_factor(self) -> float:
        """Mean of the factor of a weight before normalisation."""
        mid = 0.5 * (self.low + self.high)
        return 1.0 - self.p + self.p * mid if self.definition == "code" else mid

    def moments(self):
        """Mean and variance of the multiplier of a weight during training."""
        mid = 0.5 * (self.low + self.high)
        var_u = (self.high - self.low) ** 2 / 12.0
        if self.definition == "code":
            c = self.mean_factor
            return 1.0, (self.p * var_u + self.p * (1.0 - self.p) * (1.0 - mid) ** 2) / c ** 2
        scale = 1.0 / (1.0 - self.p)
        return mid * scale, var_u * scale ** 2

    def keep_probability(self, weight: Tensor) -> Tensor:
        mean, variance = self.moments()
        return weight.new_tensor(mean ** 2 / (mean ** 2 + variance))

    def sample(self, weight: Tensor) -> Tensor:
        u = torch.rand_like(weight) * (self.high - self.low) + self.low
        if self.definition == "paper":
            return u / (1.0 - self.p)
        selected = torch.rand_like(weight) < self.p
        return torch.where(selected, u, torch.ones_like(u)) / self.mean_factor

    def expected(self, weight: Tensor) -> Tensor:
        return weight.new_tensor(self.moments()[0])

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        noisy = self.training or self.sample_at_inference
        mask = self.sample(weight) if noisy else self.expected(weight)
        out = op(x, weight * mask, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return (f"p={self.p:g}, range=({self.low:g}, {self.high:g}), definition={self.definition!r}, "
                f"sample_at_inference={self.sample_at_inference}")
