"""Variational Dropout with one noise level per weight.

Sparse Variational Dropout of Molchanov, Ashukha and Vetrov (ICML 2017), which
extends the variational dropout of Kingma, Salimans and Welling (NeurIPS 2015)
to unbounded noise levels.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["VariationalDropout", "kl_molchanov", "kl_kingma"]

_K1, _K2, _K3 = 0.63576, 1.87320, 1.48695
_C1, _C2, _C3 = 1.16145124, -1.50204118, 0.58629921


def kl_molchanov(log_alpha: Tensor) -> Tensor:
    """KL divergence to the log-uniform prior, per weight (the approximation of Molchanov et al., 2017).

    ``-KL ~ k1 * sigmoid(k2 + k3 * log_alpha) - 0.5 * log(1 + 1 / alpha) - k1``
    with ``k1 = 0.63576``, ``k2 = 1.87320``, ``k3 = 1.48695``, so the divergence
    goes to zero as ``alpha`` grows.
    """
    neg = _K1 * torch.sigmoid(_K2 + _K3 * log_alpha) - 0.5 * torch.log1p(torch.exp(-log_alpha)) - _K1
    return -neg


def kl_kingma(log_alpha: Tensor) -> Tensor:
    """KL divergence up to a constant, per weight (the approximation of Kingma et al., 2015).

    ``-KL ~ const + 0.5 * log_alpha + c1 * alpha + c2 * alpha^2 + c3 * alpha^3``.
    The paper constrains ``alpha <= 1`` when it uses this polynomial.
    """
    alpha = torch.exp(log_alpha)
    return -(0.5 * log_alpha + _C1 * alpha + _C2 * alpha.pow(2) + _C3 * alpha.pow(3))


@register
class VariationalDropout(MaskGenerator):
    """Gaussian noise on every weight with a learned variance (sparse variational dropout).

    The weights are ``w = theta + sigma * eps`` (additive reparameterisation),
    which is multiplicative noise ``N(1, alpha)`` with ``alpha = sigma^2 / theta^2``.
    Training uses the local reparameterisation trick: the pre-activation is
    sampled directly from ``N(theta x, sigma^2 x^2)``.  The auxiliary loss is the
    KL divergence to a log-uniform prior, which drives ``alpha`` of unneeded
    weights to infinity; at inference weights with ``log alpha`` at or above
    ``threshold`` are removed and the others are used without noise.

    Parameters
    ----------
    init_log_sigma2:
        Initial ``log sigma^2`` (``-10`` in the authors' code).
    threshold:
        Pruning threshold on ``log alpha`` at inference (3 in the paper, a
        binary dropout rate above 0.95).  ``None`` keeps all weights.
    clip:
        ``log alpha`` is clamped to ``[clip[0], clip[1]]`` (``(-8, 8)`` in the
        authors' Theano code, ``(-10, 10)`` in their PyTorch tutorial).
    kl:
        ``"molchanov"`` (default) or ``"kingma"``; the polynomial of Kingma et
        al. is only valid for ``alpha <= 1``, so use it with ``clip=(-8, 0)``.
    local_reparameterization:
        Sample pre-activations (default) or sample one weight noise per batch.

    Notes
    -----
    :func:`torchregularizer.penalty` returns the *sum* of the KL divergence over
    the weights.  The objective of the paper is, per example,
    ``cross_entropy + beta_t * KL / N`` with ``N`` the size of the training set
    and ``beta_t`` a warm-up weight that grows from 0 to 1 (the authors' LeNet
    script: 0 for 5 epochs, then linear to 1 at epoch 20).

    The keep probability reported for the analysis tools is the variance-matched
    one, ``1 / (1 + alpha)``.
    """

    info = MethodInfo(
        name="variational_dropout", title="Variational Dropout", family="adaptive", distribution="gaussian",
        granularity="connection",
        scaling="none in training (the noise has mean one); weights with log alpha >= threshold are pruned "
                "at inference",
        source="Molchanov, Ashukha, Vetrov, ICML 2017 (local reparameterisation: Eq. 17-18); Kingma, "
               "Salimans, Welling, NeurIPS 2015; code of bayesgroup/variational-dropout-sparsifies-dnn and "
               "the authors' PyTorch tutorial",
        status="paper+code",
        notes="The per-layer and per-unit variants of Kingma et al. (types A and B with a shared alpha) are "
              "not implemented.",
    )
    distribution = "gaussian"

    def __init__(self, init_log_sigma2: float = -10.0, threshold: Optional[float] = 3.0,
                 clip: Tuple[float, float] = (-8.0, 8.0), kl: str = "molchanov",
                 local_reparameterization: bool = True, eps: float = 1e-8) -> None:
        super().__init__("inverted")
        if kl not in ("molchanov", "kingma"):
            raise ValueError("kl must be 'molchanov' or 'kingma'")
        if clip[0] >= clip[1]:
            raise ValueError("clip must be an increasing pair")
        self.init_log_sigma2 = float(init_log_sigma2)
        self.threshold = None if threshold is None else float(threshold)
        self.clip = (float(clip[0]), float(clip[1]))
        self.kl = kl
        self.local_reparameterization = bool(local_reparameterization)
        self.eps = float(eps)
        self.log_sigma2: Optional[Tensor] = None

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        self.log_sigma2 = nn.Parameter(torch.full_like(weight.detach(), self.init_log_sigma2))

    def log_alpha(self, weight: Tensor) -> Tensor:
        """``log alpha = log sigma^2 - log theta^2``, clamped."""
        if self.log_sigma2 is None:
            raise RuntimeError("the gate is not attached to a layer yet")
        value = self.log_sigma2 - torch.log(weight.pow(2) + 1e-16)
        return value.clamp(self.clip[0], self.clip[1])

    def keep_probability(self, weight: Tensor) -> Tensor:
        return torch.sigmoid(-self.log_alpha(weight))

    def sample(self, weight: Tensor) -> Tensor:
        sigma = torch.exp(0.5 * self.log_sigma2)
        return 1.0 + sigma * torch.randn_like(weight) / weight.detach().abs().clamp_min(1e-16)

    def expected(self, weight: Tensor) -> Tensor:
        if self.threshold is None:
            return weight.new_ones(())
        return (self.log_alpha(weight) < self.threshold).to(weight.dtype)

    def sparsity(self, weight: Tensor) -> float:
        """Fraction of weights that are pruned at inference."""
        return float(1.0 - self.expected(weight).expand(weight.shape).mean())

    def penalty(self, weight: Tensor) -> Tensor:
        log_alpha = self.log_alpha(weight)
        per_weight = kl_molchanov(log_alpha) if self.kl == "molchanov" else kl_kingma(log_alpha)
        return per_weight.sum()

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        if not self.training:
            out = op(x, weight * self.expected(weight), bias)
        elif self.local_reparameterization:
            mean = op(x, weight, bias)
            variance = op(x * x, torch.exp(self.log_sigma2), None)
            out = mean + torch.sqrt(variance + self.eps) * torch.randn_like(mean)
        else:
            noisy = weight + torch.exp(0.5 * self.log_sigma2) * torch.randn_like(weight)
            out = op(x, noisy, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return (f"threshold={self.threshold}, clip={self.clip}, kl={self.kl!r}, "
                f"local_reparameterization={self.local_reparameterization}")
