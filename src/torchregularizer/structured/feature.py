"""Dropout that picks what to remove from the values of a feature map: MaxDropout and Spectral Dropout."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["max_dropout", "MaxDropout", "dct_matrix", "dct", "idct", "spectral_dropout", "SpectralDropout"]


# ------------------------------------------------------------------------------- MaxDropout
def max_dropout(x: Tensor, p: float = 0.3, training: bool = True, *, mode: str = "code") -> Tensor:
    """MaxDropout: zero the largest activations of a tensor (Santos et al., 2020).

    ``mode="code"`` follows the authors' implementation: the tensor is
    normalised to [0, 1] by its minimum and maximum over the whole mini-batch
    and every element whose normalised value exceeds ``1 - p`` is set to zero.

    ``mode="paper"`` follows Algorithm 1 of the paper as printed: a rate is
    drawn from ``U(0, p)``, the tensor is divided by its L2 norm, and the
    elements above ``(1 - rate)`` times the maximum are set to zero.

    Nothing is rescaled, and the function is the identity when ``training`` is
    false.  ``p`` is a threshold on the normalised value, not the fraction of
    units that are dropped.
    """
    check_probability(p, "p")
    if mode not in ("code", "paper"):
        raise ValueError("mode must be 'code' or 'paper'")
    if not training or p == 0.0:
        return x
    with torch.no_grad():
        if mode == "code":
            low, high = x.min(), x.max()
            if bool(high == low):
                return x
            drop = (x - low) / (high - low) > (1.0 - p)
        else:
            rate = float(torch.rand(())) * p
            normalised = x / x.norm().clamp_min(torch.finfo(x.dtype).tiny)
            drop = normalised > (1.0 - rate) * normalised.max()
    return x.masked_fill(drop, 0.0)


@register
class MaxDropout(Regularizer):
    """:func:`max_dropout` as a module.  The authors' code uses ``p = 0.3``."""

    info = MethodInfo(
        name="max_dropout", title="MaxDropout", family="structured", distribution="threshold on the activations",
        granularity="unit", scaling="none; identity at inference",
        source="Santos, Colombo, Roder, Papa, arXiv:2007.13723 (Algorithm 1); authors' code "
               "(cfsantos/MaxDropout-torch)",
        status="paper+code",
        notes="The paper and its code differ. The paper normalises by the L2 norm and draws the rate from "
              "U(0, r); the code normalises by minimum and maximum and uses a fixed rate (0.3). The default "
              "follows the code; mode='paper' follows the algorithm box. "
              "The paper's text contradicts itself about which side of the threshold is kept; the largest "
              "values are removed, the stated intent. The paper does not give its rate.",
    )
    input_dependent = True

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, mode: str = "code") -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.3)
        self.mode = mode
        max_dropout(torch.zeros(1), self.p, False, mode=mode)

    def forward(self, x: Tensor) -> Tensor:
        return max_dropout(x, self.p, self.training, mode=self.mode)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, mode={self.mode!r}"


# -------------------------------------------------------------------------- Spectral Dropout
@lru_cache(maxsize=64)
def _dct_matrix(n: int) -> Tensor:
    k = torch.arange(n, dtype=torch.float64).unsqueeze(1)
    i = torch.arange(n, dtype=torch.float64).unsqueeze(0)
    matrix = torch.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n)) * math.sqrt(2.0 / n)
    matrix[0] = matrix[0] / math.sqrt(2.0)
    return matrix


def dct_matrix(n: int, dtype: torch.dtype = torch.float32, device=None) -> Tensor:
    """The orthonormal DCT-II matrix ``C`` of size ``n``: ``C @ x`` transforms, ``C.T @ y`` inverts."""
    if n < 1:
        raise ValueError("n must be positive")
    cached = _dct_matrix(int(n))
    matrix = cached.to(dtype=dtype, device=device)
    return matrix.clone() if matrix is cached else matrix       # never hand out the cached tensor itself


def _along(x: Tensor, matrix: Tensor, dim: int) -> Tensor:
    return (x.movedim(dim, -1) @ matrix.t()).movedim(-1, dim)


def dct(x: Tensor, dim: int = -1) -> Tensor:
    """Orthonormal DCT-II of ``x`` along ``dim``."""
    return _along(x, dct_matrix(x.shape[dim], x.dtype, x.device), dim)


def idct(x: Tensor, dim: int = -1) -> Tensor:
    """Inverse of :func:`dct` along ``dim``."""
    return _along(x, dct_matrix(x.shape[dim], x.dtype, x.device).t(), dim)


def spectral_dropout(x: Tensor, p: float = 0.2, training: bool = True, *, threshold: Optional[float] = None,
                     retain: Optional[float] = None, transform: str = "channel", magnitude: bool = True,
                     scaling: str = "inverted") -> Tensor:
    """Spectral Dropout: prune weak coefficients of the activations in a DCT basis (Khan et al., 2019).

    The activations are transformed, ``A = T^-1(M * T(A'))`` (the paper's
    Eq. 7): coefficients that do not exceed the threshold are removed, and the
    others are kept with probability ``1 - p`` (Eq. 8-9).  The paper drops
    20 per cent of the surviving coefficients.

    Parameters
    ----------
    threshold, retain:
        Give one of them.  ``threshold`` is the fixed ``tau`` of the paper,
        which tunes it on validation data and does not report its value.
        ``retain`` is the adaptive version: the fraction ``eta`` of the
        coefficients of every example that is kept (Eq. 10), the threshold
        being set per example.
    transform:
        ``"channel"``: 1-D transform over the channel vector at every position;
        ``"channel2d"``: that vector reshaped to a square and transformed in
        2-D, the version used in the paper's experiments (the number of
        channels must be a perfect square); ``"spatial"``: 2-D transform of
        every channel over the last two dimensions.
    magnitude:
        Compare the absolute value of a coefficient with the threshold (the
        paper's prose) instead of its signed value (the equation as printed).
    scaling:
        ``"inverted"`` divides the kept coefficients by ``1 - p`` in training;
        ``"none"`` leaves them as they are.

    The thresholding is applied in training and at inference; the random part
    only in training.
    """
    check_probability(p, "p")
    if (threshold is None) == (retain is None):
        raise ValueError("give exactly one of threshold= and retain=")
    if retain is not None and not 0.0 < retain <= 1.0:
        raise ValueError("retain must lie in (0, 1]")
    if scaling not in ("inverted", "none"):
        raise ValueError("scaling must be 'inverted' or 'none'")
    if transform == "channel":
        if x.ndim < 2:
            raise ValueError("expected an input with a channel dimension")
        coefficients = dct(x, 1)
    elif transform == "channel2d":
        if x.ndim < 2:
            raise ValueError("expected an input with a channel dimension")
        side = math.isqrt(x.shape[1])
        if side * side != x.shape[1]:
            raise ValueError("transform='channel2d' needs a number of channels that is a perfect square")
        moved = x.movedim(1, -1)
        coefficients = dct(dct(moved.reshape(moved.shape[:-1] + (side, side)), -1), -2)
    elif transform == "spatial":
        if x.ndim < 4:
            raise ValueError("transform='spatial' needs an input of shape batch x channels x height x width")
        coefficients = dct(dct(x, -1), -2)
    else:
        raise ValueError("transform must be 'channel', 'channel2d' or 'spatial'")

    with torch.no_grad():
        score = coefficients.abs() if magnitude else coefficients
        if threshold is not None:
            mask = score > threshold
        else:
            flat = score.flatten(1)
            count = max(1, int(round(retain * flat.shape[1])))
            kth = flat.kthvalue(flat.shape[1] - count + 1, dim=1).values
            mask = score >= kth.reshape((-1,) + (1,) * (score.ndim - 1))
        mask = mask.to(coefficients.dtype)
        if training and p > 0.0:
            keep = 1.0 - p
            mask = mask * torch.empty_like(mask).bernoulli_(keep)
            if scaling == "inverted" and keep > 0.0:
                mask = mask / keep
    coefficients = coefficients * mask

    if transform == "channel":
        return idct(coefficients, 1)
    if transform == "channel2d":
        restored = idct(idct(coefficients, -2), -1)
        return restored.reshape(restored.shape[:-2] + (x.shape[1],)).movedim(-1, 1)
    return idct(idct(coefficients, -2), -1)


@register
class SpectralDropout(Regularizer):
    """:func:`spectral_dropout` as a module: ``SpectralDropout(retain=0.9)`` after a convolution.

    One of ``threshold`` and ``retain`` is required; the paper reports no value
    of either.  The paper places the layer after intermediate convolutions.
    """

    info = MethodInfo(
        name="spectral_dropout", title="Spectral Dropout", family="structured",
        distribution="threshold plus bernoulli", granularity="DCT coefficient of the activations",
        scaling="inverted in training; the threshold alone at inference",
        source="Khan, Hayat, Porikli, Neural Networks 110 (2019), arXiv:1711.08591 (Eq. 7-10)",
        status="paper",
        notes="The paper does not say whether the random part is rescaled or applied in a single test pass; "
              "inverted scaling and thresholding alone at inference are this library's choices. The "
              "threshold is compared with the magnitude of a coefficient, as the prose says; the equation "
              "as printed has no absolute value. The paper computes the transform with fixed convolutions; "
              "here it is a matrix product with the same orthonormal DCT-II basis. Its values of the "
              "threshold are not reported.",
    )
    input_dependent = True

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, threshold: Optional[float] = None,
                 retain: Optional[float] = None, transform: str = "channel", magnitude: bool = True,
                 scaling: str = "inverted") -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.2)
        self.threshold, self.retain = threshold, retain
        self.transform, self.magnitude, self.scaling = transform, bool(magnitude), scaling
        if (threshold is None) == (retain is None):
            raise ValueError("give exactly one of threshold= and retain=")
        if transform not in ("channel", "channel2d", "spatial"):
            raise ValueError("transform must be 'channel', 'channel2d' or 'spatial'")
        if scaling not in ("inverted", "none"):
            raise ValueError("scaling must be 'inverted' or 'none'")

    def forward(self, x: Tensor) -> Tensor:
        return spectral_dropout(x, self.p, self.training, threshold=self.threshold, retain=self.retain,
                                transform=self.transform, magnitude=self.magnitude, scaling=self.scaling)

    def extra_repr(self) -> str:
        chosen = f"threshold={self.threshold:g}" if self.threshold is not None else f"retain={self.retain:g}"
        return f"p={self.p:g}, {chosen}, transform={self.transform!r}"
