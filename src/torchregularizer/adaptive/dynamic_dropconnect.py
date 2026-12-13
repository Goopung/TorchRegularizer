"""Dynamic DropConnect: drop rates set by the gradient of every edge (Yang & Chen, PAKDD 2025)."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, check_probability
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["DynamicDropConnect"]


@register
class DynamicDropConnect(MaskGenerator):
    """DropConnect whose drop probability is higher for edges with a small gradient.

    For the gradient matrix ``G`` of the layer (Algorithm 1 of the paper)::

        v = |G|,   z = (v - mean(v)) / spread(v)
        q = 1 - sigmoid(z)   if 1 - sigmoid(z) >= tau,  else 0
        P = min(1, p + p_grad * q)                      drop probability of the edge

    so edges whose gradient magnitude is above the layer mean are dropped with
    the base rate ``p`` and the others more often.  The sampled mask is rescaled
    by the realised keep fraction of the layer, and inference uses the weights
    as they are.

    The paper does not say which gradient is meant.  The authors' code uses the
    gradient that the *previous* mini-batch left on the weight and leaves the
    first step unmasked; this implementation does the same and records the
    gradient itself, with a hook on the effective weight, so it does not depend
    on when the training loop calls ``zero_grad``.

    Parameters
    ----------
    p:
        Base drop probability.  The paper prints no value; the authors' scripts
        default to 0.3.
    p_grad:
        Weight ``p_g`` of the gradient-dependent part (0.5 in the scripts).
    tau:
        Threshold on ``1 - sigmoid(z)`` (0.5 in the paper).
    spread:
        ``"std"`` (default) divides by the standard deviation, as the text of
        the paper says and its code does; ``"variance"`` divides by the variance,
        which is what line 7 of Algorithm 1 prints.
    drop:
        ``"small"`` (the method) or ``"large"`` (the paper's "drop big gradient"
        ablation).
    dense_gradients:
        ``True`` (default) lets every weight receive the gradient of its masked
        value, as in the authors' code, which masks the weights outside the
        autograd graph.  ``False`` puts the mask into the graph; dropped edges
        then get no gradient and are dropped even more often at the next step.
    """

    info = MethodInfo(
        name="dynamic_dropconnect", title="Dynamic DropConnect", family="adaptive", distribution="bernoulli",
        granularity="connection",
        scaling="inverted with one factor per layer, the realised keep fraction of the sampled mask",
        source="Yang and Chen, PAKDD 2025, LNCS pp. 110-121, arXiv:2502.19948 (Algorithm 1); "
               "the authors' code for what the paper leaves open",
        status="paper+code",
        notes="p and p_g are not printed in the paper; the defaults are those of the authors' scripts. "
              "With a non-uniform drop probability the single layer-wide scale does not make every weight "
              "unbiased; that is the method as published.",
    )

    def __init__(self, p: float = 0.3, p_grad: float = 0.5, tau: float = 0.5, *, spread: str = "std",
                 drop: str = "small", dense_gradients: bool = True, eps: float = 1e-9) -> None:
        super().__init__("inverted")
        if spread not in ("std", "variance"):
            raise ValueError("spread must be 'std' or 'variance'")
        if drop not in ("small", "large"):
            raise ValueError("drop must be 'small' or 'large'")
        self.p = check_probability(p)
        self.p_grad = float(p_grad)
        if self.p_grad < 0:
            raise ValueError("p_grad must not be negative")
        self.tau = float(tau)
        self.spread = spread
        self.drop = drop
        self.dense_gradients = bool(dense_gradients)
        self.eps = float(eps)

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        self.register_buffer("last_grad", torch.zeros_like(weight.detach()))
        self.register_buffer("has_grad", torch.zeros((), dtype=torch.bool, device=weight.device))

    # ----------------------------------------------------------------- gradient
    def _store(self, grad: Tensor) -> None:
        self.last_grad.copy_(grad.detach())
        self.has_grad.fill_(True)

    def observe(self, grad: Tensor) -> None:
        """Set the gradient used for the next mask by hand (for tests and custom loops)."""
        self._store(grad)

    @torch.no_grad()
    def drop_probability(self, weight: Tensor) -> Tensor:
        """Drop probability of every edge; zero before the first gradient has been seen."""
        if not bool(self.has_grad):
            return torch.zeros_like(weight)
        v = self.last_grad.abs().to(weight.dtype)
        spread = v.std() if self.spread == "std" else v.var(unbiased=False)
        z = (v - v.mean()) / (spread + self.eps)
        s = torch.sigmoid(z) if self.drop == "large" else 1.0 - torch.sigmoid(z)
        q = torch.where(s >= self.tau, s, torch.zeros_like(s))
        return (self.p + self.p_grad * q).clamp(max=1.0)

    def keep_probability(self, weight: Tensor) -> Tensor:
        return 1.0 - self.drop_probability(weight)

    def sample(self, weight: Tensor) -> Tensor:
        keep = (torch.rand_like(weight) >= self.drop_probability(weight)).to(weight.dtype)
        return keep / (keep.mean() + self.eps)

    def expected(self, weight: Tensor) -> Tensor:
        return weight.new_ones(())

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        if not self.training:
            out = op(x, weight, bias)
            return out if activation is None else activation(out)
        masked = weight * self.sample(weight)
        effective = weight + (masked - weight).detach() if self.dense_gradients else masked
        if effective.requires_grad:
            effective.register_hook(self._store)
        out = op(x, effective, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return (f"p={self.p:g}, p_grad={self.p_grad:g}, tau={self.tau:g}, spread={self.spread!r}, "
                f"drop={self.drop!r}, dense_gradients={self.dense_gradients}")
