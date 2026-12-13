"""Dropout whose mask law is computed from the data or from the position of a unit:
evolutional (multinomial) dropout, nested dropout, and the blended dropout of Xu et al. (2025)."""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["evolutional_dropout", "EvolutionalDropout", "nested_dropout", "NestedDropout", "LayerAdaptiveDropout"]


# ---------------------------------------------------------------------- evolutional dropout
def evolutional_dropout(x: Tensor, p: float = 0.5, training: bool = True, *, feature_dim: int = -1,
                        data_dependent: bool = True) -> Tensor:
    """Multinomial dropout with sampling probabilities computed from the mini-batch (Li et al., 2016).

    For ``d`` features, ``k = d * (1 - p)`` draws are made from a multinomial
    law with probabilities ``q_i``, and feature ``i`` is multiplied by
    ``m_i / (k * q_i)`` with ``m_i`` the number of times it was drawn (the
    paper's Definition 1).  Evolutional dropout sets
    ``q_i = sqrt(mean_j x_ji^2) / sum_i' sqrt(mean_j x_ji'^2)`` from the second
    moments of the features in the mini-batch (Eq. 10), so features with a
    larger second moment are kept more often.  ``data_dependent=False`` uses
    ``q_i = 1 / d``, plain multinomial dropout.

    Every example draws its own counts.  The scaling makes the output unbiased,
    so the function is the identity when ``training`` is false.  The
    probabilities are treated as constants in the backward pass.
    """
    check_probability(p, "p")
    if not training or p == 0.0:
        return x
    dim = feature_dim % x.ndim
    moved = x.movedim(dim, -1)
    features = moved.shape[-1]
    draws = max(1, int(round(features * (1.0 - p))))
    with torch.no_grad():
        if data_dependent:
            root = moved.reshape(-1, features).pow(2).mean(dim=0).sqrt()
            total = root.sum()
            if not bool(total > 0):
                return x
            probabilities = root / total
        else:
            probabilities = moved.new_full((features,), 1.0 / features)
        rows = x.shape[0] if dim == 1 and x.ndim > 2 else moved.reshape(-1, features).shape[0]
        index = torch.multinomial(probabilities.expand(rows, features), draws, replacement=True)
        counts = torch.zeros(rows, features, dtype=x.dtype, device=x.device)
        counts.scatter_add_(1, index, torch.ones_like(index, dtype=x.dtype))
        scale = counts / (draws * probabilities.clamp_min(torch.finfo(x.dtype).tiny))
    if dim == 1 and x.ndim > 2:
        return x * scale.reshape((rows, features) + (1,) * (x.ndim - 2))
    return (moved * scale.reshape(moved.shape)).movedim(-1, dim)


@register
class EvolutionalDropout(Regularizer):
    """:func:`evolutional_dropout` as a module.  The paper uses ``k = 0.5 d``, that is ``p = 0.5``."""

    info = MethodInfo(
        name="evolutional_dropout", title="Evolutional (multinomial) dropout", family="adaptive",
        distribution="multinomial", granularity="unit",
        scaling="counts divided by k times the sampling probability in training; identity at inference",
        source="Li, Gong, Yang, NIPS 2016, arXiv:1602.02220 (Definition 1, Eq. 8-10)",
        status="paper",
        notes="The paper does not say whether gradients flow through the sampling probabilities (they are "
              "constants here) or how feature maps are treated: with feature_dim=1 one set of counts is "
              "drawn per example and channel, shared by all positions. A feature that is zero throughout "
              "the mini-batch is never drawn and stays zero.",
    )
    distribution = "multinomial"
    input_dependent = True

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, feature_dim: int = -1,
                 data_dependent: bool = True) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.feature_dim = int(feature_dim)
        self.data_dependent = bool(data_dependent)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        self.feature_dim = int(feature_dim)

    def forward(self, x: Tensor) -> Tensor:
        return evolutional_dropout(x, self.p, self.training, feature_dim=self.feature_dim,
                                   data_dependent=self.data_dependent)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, data_dependent={self.data_dependent}"


# --------------------------------------------------------------------------- nested dropout
def nested_dropout(x: Tensor, rho: float = 0.9, training: bool = True, *, feature_dim: int = -1,
                   fixed: int = 0) -> Tensor:
    """Nested dropout: keep a random prefix of the units and drop the rest (Rippel et al., ICML 2014).

    For every example an index ``b`` is drawn from the geometric law
    ``P(b) = rho^(b - 1) * (1 - rho)``, ``b = 1, 2, ...``, and the units
    ``b + 1, ..., K`` are set to zero, so that earlier units carry more of the
    information and the representation becomes ordered.  A draw beyond ``K``
    keeps all units.  Nothing is rescaled, and nothing is dropped when
    ``training`` is false.

    ``fixed`` units at the start are always kept and the index is drawn for
    the units after them.  This is the forward half of the paper's unit
    sweeping, which also stops the gradient of the units it has fixed; the
    paper gives no rule for when a unit has converged.
    """
    check_probability(rho, "rho", allow_one=False)
    if rho == 0.0:
        raise ValueError("rho must be positive")
    if not training:
        return x
    dim = feature_dim % x.ndim
    units = x.shape[dim]
    if not 0 <= fixed <= units:
        raise ValueError("fixed must lie between 0 and the number of units")
    u = torch.rand(x.shape[0], device=x.device).clamp_min(torch.finfo(torch.float32).tiny)
    prefix = fixed + torch.floor(torch.log(u) / math.log(rho)).to(torch.long) + 1
    keep = torch.arange(units, device=x.device).unsqueeze(0) < prefix.unsqueeze(1)
    shape = [x.shape[0]] + [1] * (x.ndim - 1)
    shape[dim] = units
    return x * keep.reshape(shape).to(x.dtype)


@register
class NestedDropout(Regularizer):
    """:func:`nested_dropout` as a module; the expected number of kept units is ``1 / (1 - rho)``."""

    info = MethodInfo(
        name="nested_dropout", title="Nested dropout", family="adaptive", distribution="geometric prefix",
        granularity="unit, ordered", scaling="none; nothing is dropped at inference",
        source="Rippel, Gelbart, Adams, ICML 2014, arXiv:1402.0915 (Sec. 2 and 4.1)",
        status="paper",
        notes="Unit sweeping is implemented only as the fixed= argument; stopping the gradients of converged "
              "units is left to the caller. The paper does not say whether the geometric law is truncated at "
              "the number of units (here a larger draw keeps all units) and quotes geometric rates of 0.9 "
              "and 0.97 without saying that they are rho; the default 0.9 is this library's choice.",
    )
    distribution = "geometric"

    def __init__(self, rho: float = 0.9, *, feature_dim: int = -1, fixed: int = 0) -> None:
        super().__init__()
        self.rho = check_probability(rho, "rho", allow_one=False)
        if self.rho == 0.0:
            raise ValueError("rho must be positive")
        self.feature_dim = int(feature_dim)
        self.fixed = int(fixed)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        self.feature_dim = int(feature_dim)

    def forward(self, x: Tensor) -> Tensor:
        return nested_dropout(x, self.rho, self.training, feature_dim=self.feature_dim, fixed=self.fixed)

    def extra_repr(self) -> str:
        return f"rho={self.rho:g}, fixed={self.fixed}"


# ------------------------------------------------ adaptive dropout across layers (Xu et al.)
@register
class LayerAdaptiveDropout(Regularizer):
    """Dropout blended with the identity: ``f(x) = w * x + (1 - w) * dropout(x, p)`` (Xu et al., CVPR 2025).

    The blend keeps a share ``w`` of the clean feature, which reduces the
    mismatch between training and inference and lets dropout be used in every
    block of a super-resolution network instead of before the last convolution
    only (the paper's Eq. 1).  ``w = 1`` switches the dropout off.

    ``mode``
        ``"fixed"``: ``w`` is the number given (the paper's explicit variant;
        anneal it block by block with a schedule on the attribute ``w``).
        ``"value"``: ``w`` is computed per example from the feature map by a
        small network, global average pooling, linear, activation, linear,
        sigmoid, and has shape ``batch x 1``.
        ``"vector"``: the same network with one output per channel,
        ``batch x channels``.

    ``p`` is 0.5 in the paper, and its sweep of a fixed ``w`` finds 0.7 and 0.8
    best for its two CNN models.  Whole channels are dropped for inputs with
    spatial dimensions (``channel_wise=True``).  In evaluation mode the module
    is the identity.
    """

    info = MethodInfo(
        name="adaptive_dropout_sr", title="Adaptive Dropout across layers (super-resolution)", family="adaptive",
        distribution="bernoulli, blended with the identity", granularity="channel or unit",
        scaling="inverted dropout inside the blend; identity at inference",
        source="Xu, Yu, Tan, Zou, Zhao, CVPR 2025, arXiv:2506.12738 (Eq. 1, Sec. 3-4, Algorithm 1)",
        status="paper",
        notes="The paper does not state the inference rule, whether its dropout is rescaled (its variance "
              "argument implies inverted scaling), the width of the network that computes w, or which blocks "
              "use the value and the vector form. Its text and its Algorithm 1 disagree on whether the "
              "annealing sets w to 0 or to 1, and its equation uses ReLU where its figure shows LeakyReLU; "
              "ReLU is the default here.",
    )

    def __init__(self, p: Optional[float] = None, w: float = 0.7, *, keep: Optional[float] = None,
                 mode: str = "fixed", channels: Optional[int] = None, hidden: Optional[int] = None,
                 channel_wise: bool = True, activation: Optional[nn.Module] = None) -> None:
        super().__init__()
        if mode not in ("fixed", "value", "vector"):
            raise ValueError("mode must be 'fixed', 'value' or 'vector'")
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.w = check_probability(w, "w")
        self.mode = mode
        self.channel_wise = bool(channel_wise)
        self.last_w: Optional[Tensor] = None
        if mode != "fixed":
            if channels is None:
                raise ValueError("mode='value' and mode='vector' need channels=")
            width = int(hidden) if hidden is not None else max(1, int(channels) // 4)
            self.gate = nn.Sequential(nn.Linear(int(channels), width),
                                      activation if activation is not None else nn.ReLU(),
                                      nn.Linear(width, int(channels) if mode == "vector" else 1))

    def weight(self, x: Tensor) -> Tensor:
        """The blend weight ``w`` for the batch ``x``, broadcastable against it."""
        if self.mode == "fixed":
            return x.new_tensor(self.w)
        pooled = x.flatten(2).mean(dim=2) if x.ndim > 2 else x
        w = torch.sigmoid(self.gate(pooled))
        return w.reshape(w.shape + (1,) * (x.ndim - 2))

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        w = self.weight(x)
        self.last_w = w.detach()
        if self.channel_wise and x.ndim > 2:
            dropped = F.dropout(x.new_ones(x.shape[:2] + (1,) * (x.ndim - 2)), self.p, True) * x
        else:
            dropped = F.dropout(x, self.p, True)
        return w * x + (1.0 - w) * dropped

    def extra_repr(self) -> str:
        return f"p={self.p:g}, mode={self.mode!r}" + (f", w={self.w:g}" if self.mode == "fixed" else "")
