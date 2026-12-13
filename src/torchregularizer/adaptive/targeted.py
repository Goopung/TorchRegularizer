"""Targeted Dropout: dropout aimed at the weights a later pruning step would remove (Gomez et al., 2019)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, check_probability
from ..core.mask_generator import MaskGenerator
from ..core.registry import register

__all__ = ["TargetedDropout"]


@register
class TargetedDropout(MaskGenerator):
    """Dropout restricted to the lowest-magnitude weights or units of a layer.

    The fraction ``gamma`` of lowest magnitude is *targeted*, and each targeted
    element is dropped independently with probability ``alpha`` during training.
    The network thus learns not to rely on what magnitude pruning would remove.

    ``level="weight"``
        Rank the incoming weights of every output unit by absolute value and
        target the lowest ``gamma`` of each (Eq. 2 of the paper).
    ``level="unit"``
        Rank output units by the L2 norm of their incoming weights and target
        the lowest ``gamma`` of them; a dropped unit loses all its weights (Eq. 1).

    Parameters
    ----------
    gamma:
        Targeting proportion.
    alpha:
        Drop rate inside the targeted set.  ``gamma`` and ``alpha`` are plain
        attributes and can be ramped with a schedule, as the paper does.
    inference:
        ``"keep"`` (default) uses all weights at inference.  ``"prune"`` removes
        the whole targeted set, which is the pruning the method prepares for.

    Notes
    -----
    The equations of the paper show no rescaling of the kept weights, and none
    is applied.  The paper does not state a test-time rule; its experiments
    prune after training.
    """

    info = MethodInfo(
        name="targeted_dropout", title="Targeted Dropout", family="adaptive", distribution="bernoulli",
        granularity="connection or unit", scaling="none (as in the equations of the paper)",
        source="Gomez, Zhang, Kamalakara, Madaan, Swersky, Gal, Hinton, arXiv:1905.13678, 2019 (Eq. 1-2)",
        status="paper",
        notes="The paper's text speaks of the lowest gamma of all weights while its only formula ranks within "
              "each output unit; the formula is followed.",
    )

    def __init__(self, gamma: float = 0.5, alpha: float = 0.5, level: str = "weight",
                 inference: str = "keep") -> None:
        super().__init__("expectation")
        if level not in ("weight", "unit"):
            raise ValueError("level must be 'weight' or 'unit'")
        if inference not in ("keep", "prune"):
            raise ValueError("inference must be 'keep' or 'prune'")
        self.gamma = check_probability(gamma, "gamma")
        self.alpha = check_probability(alpha, "alpha")
        self.level = level
        self.inference = inference
        self.granularity = "connection" if level == "weight" else "unit"

    @torch.no_grad()
    def targeted(self, weight: Tensor) -> Tensor:
        """Boolean mask of the targeted elements, with the shape of the weight."""
        flat = weight.detach().reshape(weight.shape[0], -1)
        if self.level == "weight":
            k = int(self.gamma * flat.shape[1])
            chosen = torch.zeros_like(flat, dtype=torch.bool)
            if k > 0:
                index = flat.abs().topk(k, dim=1, largest=False).indices
                chosen.scatter_(1, index, True)
            return chosen.reshape(weight.shape)
        k = int(self.gamma * flat.shape[0])
        rows = torch.zeros(flat.shape[0], dtype=torch.bool, device=weight.device)
        if k > 0:
            rows[flat.norm(dim=1).topk(k, largest=False).indices] = True
        return rows.reshape((-1,) + (1,) * (weight.ndim - 1)).expand(weight.shape)

    def keep_probability(self, weight: Tensor) -> Tensor:
        keep = torch.ones_like(weight)
        keep[self.targeted(weight)] = 1.0 - self.alpha
        return keep

    def sample(self, weight: Tensor) -> Tensor:
        target = self.targeted(weight)
        if self.level == "weight":
            drop = torch.rand_like(weight) < self.alpha
        else:
            shape = (weight.shape[0],) + (1,) * (weight.ndim - 1)
            drop = (torch.rand(shape, device=weight.device) < self.alpha).expand(weight.shape)
        return (~(target & drop)).to(weight.dtype)

    def expected(self, weight: Tensor) -> Tensor:
        if self.inference == "prune":
            return (~self.targeted(weight)).to(weight.dtype)
        return weight.new_ones(())

    def extra_repr(self) -> str:
        return f"gamma={self.gamma:g}, alpha={self.alpha:g}, level={self.level!r}, inference={self.inference!r}"
