"""Classical dropout on activations."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from ..core.base import MethodInfo, Regularizer, resolve_drop_rate
from ..core.registry import register

__all__ = ["Dropout", "GaussianDropout", "SpatialDropout", "AlphaDropout", "FeatureAlphaDropout"]


@register
class Dropout(Regularizer):
    """Bernoulli dropout of units (Srivastava et al., 2014).

    Parameters
    ----------
    p, keep:
        Drop probability, or keep probability; give one of them.
    scaling:
        ``"inverted"`` (default) divides by the keep probability during training
        and is the identity at inference, exactly as ``torch.nn.Dropout``.
        ``"expectation"`` is the convention of the paper: no rescaling during
        training, outputs multiplied by the keep probability at inference.
    """

    info = MethodInfo(
        name="dropout", title="Dropout", family="stochastic", distribution="bernoulli", granularity="unit",
        scaling="inverted (as torch.nn.Dropout), or expectation as in the paper",
        source="Srivastava et al., JMLR 15, 2014",
        status="native",
    )

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None,
                 scaling: str = "inverted") -> None:
        super().__init__()
        if scaling not in ("inverted", "expectation"):
            raise ValueError(f"scaling must be 'inverted' or 'expectation', got {scaling!r}")
        self.p = resolve_drop_rate(p, keep)
        self.scaling = scaling

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def inference_scale(self) -> Optional[Tensor]:
        return torch.tensor(1.0 - self.p) if self.scaling == "expectation" else None

    def forward(self, x: Tensor) -> Tensor:
        if self.scaling == "inverted":
            return F.dropout(x, self.p, self.training)
        keep = 1.0 - self.p
        if not self.training:
            return x * keep
        if self.p == 0.0:
            return x
        return x * torch.empty_like(x).bernoulli_(keep)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, scaling={self.scaling!r}"


@register
class GaussianDropout(Regularizer):
    """Multiplicative Gaussian noise ``N(1, alpha)`` with ``alpha = p / (1 - p)``.

    The Gaussian counterpart of dropout discussed by Srivastava et al. (2014):
    the mean and the variance of the noise equal those of inverted Bernoulli
    dropout with drop probability ``p``.  The mean is one, so inference is the
    identity.
    """

    info = MethodInfo(
        name="gaussian_dropout", title="Gaussian Dropout", family="stochastic", distribution="gaussian",
        granularity="unit", scaling="none needed: the noise has mean one",
        source="Srivastava et al., JMLR 15, 2014 (multiplicative Gaussian noise)",
        status="generic",
        notes="The keep probability reported is the variance-matched one, 1 / (1 + alpha) = 1 - p.",
    )
    distribution = "gaussian"
    scaling = "none"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep)
        if self.p >= 1.0:
            raise ValueError("p must be smaller than 1 for Gaussian dropout")

    @property
    def alpha(self) -> float:
        """Variance of the noise."""
        return self.p / (1.0 - self.p)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        return x * (1.0 + self.alpha ** 0.5 * torch.randn_like(x))

    def extra_repr(self) -> str:
        return f"p={self.p:g} (alpha={self.alpha:g})"


@register
class SpatialDropout(Regularizer):
    """Dropout of whole feature maps (Tompson et al., 2015).

    A thin layer over ``torch.nn.functional.dropout1d/2d/3d``; ``dims`` is the
    number of spatial dimensions and the channel axis is 1.
    """

    info = MethodInfo(
        name="spatial_dropout", title="Spatial Dropout", family="stochastic", distribution="bernoulli",
        granularity="channel", scaling="inverted (PyTorch)",
        source="Tompson et al., CVPR 2015",
        status="native",
    )
    scaling = "inverted"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, dims: int = 2) -> None:
        super().__init__()
        if dims not in (1, 2, 3):
            raise ValueError("dims must be 1, 2 or 3")
        self.p = resolve_drop_rate(p, keep)
        self.dims = dims

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        fn = (F.dropout1d, F.dropout2d, F.dropout3d)[self.dims - 1]
        return fn(x, self.p, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, dims={self.dims}"


@register
class AlphaDropout(Regularizer):
    """Dropout that keeps the mean and variance of SELU activations (Klambauer et al., 2017).

    A thin layer over ``torch.nn.functional.alpha_dropout``.
    """

    info = MethodInfo(
        name="alpha_dropout", title="Alpha Dropout", family="stochastic", distribution="bernoulli",
        granularity="unit", scaling="affine correction that preserves mean and variance (PyTorch)",
        source="Klambauer et al., NeurIPS 2017",
        status="native",
    )
    scaling = "affine"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return F.alpha_dropout(x, self.p, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p:g}"


@register
class FeatureAlphaDropout(AlphaDropout):
    """Alpha dropout of whole feature maps; a thin layer over ``F.feature_alpha_dropout``."""

    info = MethodInfo(
        name="feature_alpha_dropout", title="Feature Alpha Dropout", family="stochastic",
        distribution="bernoulli", granularity="channel",
        scaling="affine correction that preserves mean and variance (PyTorch)",
        source="Klambauer et al., NeurIPS 2017, applied to channels as in PyTorch",
        status="native",
    )

    def forward(self, x: Tensor) -> Tensor:
        return F.feature_alpha_dropout(x, self.p, self.training)
