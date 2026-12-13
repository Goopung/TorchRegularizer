"""Fast dropout: propagate the mean and variance of dropout noise instead of sampling it.

Wang & Manning (ICML 2013) observe that the input of a unit under dropout is a
sum of many independent terms and therefore close to Gaussian.  Its mean and
variance can be computed in closed form and pushed through the network, which
replaces the sampling of masks by one deterministic pass.  The same pass is
used at test time.

Tensors travel through such a network as a pair ``(mean, variance)``; the
variance is per unit, correlations between units are neglected as in the paper.
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, resolve_drop_rate
from ..core.registry import register

__all__ = ["FastDropoutLinear", "fast_relu", "fast_sigmoid", "expected_log_sigmoid", "sample_gaussian"]

Moments = Tuple[Tensor, Tensor]
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def _std(variance: Tensor) -> Tensor:
    return variance.clamp_min(torch.finfo(variance.dtype).tiny).sqrt()


def fast_relu(mean: Tensor, variance: Tensor) -> Moments:
    """Mean and variance of ``relu(X)`` for ``X ~ N(mean, variance)``.

    The mean, ``Phi(r) * mean + s * phi(r)`` with ``r = mean / s``, is given in
    the paper (Sec. 4.1).  The paper does not print the variance; the second
    moment used here, ``(mean^2 + s^2) * Phi(r) + mean * s * phi(r)``, is the
    standard result for a rectified Gaussian.
    """
    std = _std(variance)
    r = mean / std
    cdf = 0.5 * (1.0 + torch.erf(r / math.sqrt(2.0)))
    pdf = torch.exp(-0.5 * r * r) / _SQRT_2PI
    out_mean = cdf * mean + std * pdf
    second = (mean * mean + variance) * cdf + mean * std * pdf
    return out_mean, (second - out_mean * out_mean).clamp_min(0.0)


def fast_sigmoid(mean: Tensor, variance: Tensor) -> Moments:
    """Approximate mean and variance of ``sigmoid(X)`` for ``X ~ N(mean, variance)``.

    Mean: ``sigmoid(mean / sqrt(1 + pi * s^2 / 8))`` (the paper's Eq. 7).
    Variance: ``E[sigmoid(a * (X - b))] - E[sigmoid(X)]^2`` with
    ``a = 4 - 2 * sqrt(2)`` and ``b = -log(sqrt(2) - 1)`` (Sec. 4.1), where the
    first expectation is again taken with Eq. 7.
    """
    out_mean = torch.sigmoid(mean / torch.sqrt(1.0 + math.pi / 8.0 * variance))
    a = 4.0 - 2.0 * math.sqrt(2.0)
    b = -math.log(math.sqrt(2.0) - 1.0)
    second = torch.sigmoid(a * (mean - b) / torch.sqrt(1.0 + math.pi / 8.0 * a * a * variance))
    return out_mean, (second - out_mean * out_mean).clamp_min(0.0)


def expected_log_sigmoid(mean: Tensor, variance: Tensor) -> Tensor:
    """Approximation of ``E[log sigmoid(X)]`` for ``X ~ N(mean, variance)`` (the paper's Eq. 8).

    ``sqrt(1 + pi * s^2 / 8) * log sigmoid(mean / sqrt(1 + pi * s^2 / 8))``; its
    negative, with the sign of ``X`` set by the label, is the fast-dropout loss
    of logistic regression.
    """
    scale = torch.sqrt(1.0 + math.pi / 8.0 * variance)
    return scale * F.logsigmoid(mean / scale)


def sample_gaussian(mean: Tensor, variance: Tensor, samples: int = 1) -> Tensor:
    """Draw ``samples`` values of ``N(mean, variance)``; the result has a leading sample dimension.

    The paper samples the Gaussian input of a softmax output layer, for which
    no closed form is used: average the loss over the samples.
    """
    std = _std(variance)
    noise = torch.randn((samples,) + tuple(mean.shape), dtype=mean.dtype, device=mean.device)
    return mean + std * noise


@register
class FastDropoutLinear(nn.Module):
    """A linear layer that propagates the moments of dropout on its inputs (Wang & Manning, 2013).

    With keep probability ``k = 1 - p`` and inputs of mean ``nu`` and variance
    ``tau^2`` the layer returns (the paper's Sec. 4.2)::

        mean_i     = k * sum_j w_ij nu_j + b_i
        variance_i = sum_j w_ij^2 * (k * (1 - k) * nu_j^2 + k * tau_j^2)

    Call it with a tensor (zero variance, for the input layer) or with a pair
    ``(mean, variance)``; it returns a pair.  Chain it with :func:`fast_relu` or
    :func:`fast_sigmoid`::

        l1, l2 = FastDropoutLinear(784, 1200, p=0.2), FastDropoutLinear(1200, 10, p=0.5)
        mean, variance = l2(fast_relu(*l1(x)))
        logits = sample_gaussian(mean, variance, samples=10)        # for a softmax loss

    The layer behaves identically in training and evaluation mode: the paper
    uses the same deterministic pass at test time.  Weights are not rescaled.
    The layer has its own parameters and is not an ``nn.Linear``, so
    :func:`torchregularizer.convert` leaves it alone.
    """

    info = MethodInfo(
        name="fast_dropout", title="Fast dropout", family="stochastic",
        distribution="gaussian approximation of bernoulli dropout", granularity="unit",
        scaling="the mean carries the keep probability; the same deterministic pass at inference",
        source="Wang and Manning, ICML 2013, PMLR 28(2):118-126 (Eq. 3, 7, 8, Sec. 4)",
        status="paper",
        notes="The variance of a rectified unit is not printed in the paper; the standard formula for a "
              "rectified Gaussian is used. Covariances between units are neglected, as in the paper. The "
              "paper writes p for the keep probability; here p is the drop probability. The sampling-based "
              "gradient of the paper's Eq. 5 is not implemented.",
    )
    #: A layer of its own that returns a pair of moments: not a mask on the input of another layer.
    usable_as_gate = False

    def __init__(self, in_features: int, out_features: int, bias: bool = True, p: Optional[float] = None, *,
                 keep: Optional[float] = None, propagate_variance: bool = True) -> None:
        super().__init__()
        self.in_features, self.out_features = int(in_features), int(out_features)
        self.weight = nn.Parameter(torch.empty(self.out_features, self.in_features))
        self.bias = nn.Parameter(torch.empty(self.out_features)) if bias else None
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.propagate_variance = bool(propagate_variance)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """The initialisation of ``nn.Linear``."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5.0))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features) if self.in_features > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, inputs, variance: Optional[Tensor] = None) -> Moments:  # type: ignore[override]
        if isinstance(inputs, tuple):
            inputs, variance = inputs
        keep = 1.0 - self.p
        mean = F.linear(keep * inputs, self.weight, self.bias)
        spread = keep * (1.0 - keep) * inputs * inputs
        if variance is not None and self.propagate_variance:
            spread = spread + keep * variance
        return mean, F.linear(spread, self.weight * self.weight)

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, "
                f"bias={self.bias is not None}, p={self.p:g}")
