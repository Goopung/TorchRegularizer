"""Regularizers of the representation: VICReg and DeCov.

Both act on a batch of feature vectors ``n x d`` and penalise statistics of the
batch: correlated features (DeCov, VICReg) and collapsed features (VICReg).
"""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register

__all__ = ["decov_loss", "DeCov", "vicreg_loss", "VICReg", "variance_term", "covariance_term"]


def _vectors(features: Tensor, name: str) -> Tensor:
    if features.ndim != 2:
        raise ValueError(f"{name} expects a batch of vectors n x d; pool or flatten the features first")
    return features


# ----------------------------------------------------------------------------------- DeCov
def decov_loss(features: Tensor) -> Tensor:
    """DeCov: half the sum of the squared off-diagonal covariances of the features.

    ``C = (1/N) * sum_n (h_n - mean)(h_n - mean)^T`` over the mini-batch and
    ``loss = 0.5 * (|C|_F^2 - |diag(C)|_2^2)`` (Cogswell et al., ICLR 2016,
    Eq. 1-2).  Add it to the task loss with a weight; the paper finds the
    weight by grid search (0.1 on CIFAR-100) and applies the loss to a fully
    connected hidden layer.
    """
    h = _vectors(features, "decov_loss")
    centred = h - h.mean(dim=0, keepdim=True)
    covariance = centred.t() @ centred / h.shape[0]
    return 0.5 * (covariance.pow(2).sum() - covariance.diagonal().pow(2).sum())


@register
class DeCov(nn.Module):
    """:func:`decov_loss` as a module."""

    info = MethodInfo(
        name="decov", title="DeCov", family="loss", distribution="none",
        granularity="covariance of the features of one layer", scaling="not applicable",
        source="Cogswell, Ahmed, Girshick, Zitnick, Batra, ICLR 2016, arXiv:1511.06068 (Eq. 1-2)",
        status="paper",
        notes="The covariance uses the denominator N of the paper. The paper applies the loss to vectors "
              "only; feature maps must be pooled or flattened by the caller.",
    )

    def forward(self, features: Tensor) -> Tensor:
        return decov_loss(features)


# ---------------------------------------------------------------------------------- VICReg
def variance_term(z: Tensor, gamma: float = 1.0, eps: float = 1e-4) -> Tensor:
    """Hinge on the standard deviation of every dimension: ``mean_j max(0, gamma - sqrt(Var(z_j) + eps))``."""
    z = _vectors(z, "variance_term")
    std = torch.sqrt(z.var(dim=0) + eps)
    return F.relu(gamma - std).mean()


def covariance_term(z: Tensor) -> Tensor:
    """Sum of the squared off-diagonal entries of the covariance matrix, divided by the dimension."""
    z = _vectors(z, "covariance_term")
    n, d = z.shape
    centred = z - z.mean(dim=0, keepdim=True)
    covariance = centred.t() @ centred / (n - 1)
    return (covariance.pow(2).sum() - covariance.diagonal().pow(2).sum()) / d


def vicreg_loss(z1: Tensor, z2: Tensor, sim_coeff: float = 25.0, std_coeff: float = 25.0, cov_coeff: float = 1.0,
                *, gamma: float = 1.0, eps: float = 1e-4, convention: str = "algorithm",
                return_parts: bool = False):
    """VICReg: invariance, variance and covariance terms on two batches of embeddings (Bardes et al., ICLR 2022).

    ``z1`` and ``z2`` are the embeddings ``n x d`` of two views of the same
    batch.  The loss is ``sim_coeff * s + std_coeff * v + cov_coeff * c`` with
    the variance term ``v = v(z1) + v(z2)`` (Eq. 1-2), the covariance term
    ``c = c(z1) + c(z2)`` (Eq. 3-4) and the invariance term ``s`` (Eq. 5).  The
    coefficients default to the paper's 25, 25 and 1.

    The paper and the authors' code normalise differently; ``convention`` says
    which to follow:

    ``"algorithm"`` (default)
        The pseudo-code of the paper (its Algorithm 1): the invariance term is
        the mean squared error, averaged over the batch *and* the dimension.
    ``"equation"``
        Eq. 5 as written: squared Euclidean distance, averaged over the batch
        only.  This is ``d`` times the term of the pseudo-code, so the default
        coefficients do not carry over.
    ``"code"``
        The authors' repository: as ``"algorithm"``, with each of the two
        variance terms halved.
    """
    if convention not in ("algorithm", "equation", "code"):
        raise ValueError("convention must be 'algorithm', 'equation' or 'code'")
    z1, z2 = _vectors(z1, "vicreg_loss"), _vectors(z2, "vicreg_loss")
    if z1.shape != z2.shape:
        raise ValueError("the two batches of embeddings need the same shape")
    if z1.shape[0] < 2:
        raise ValueError("the variance and covariance terms need at least two examples")
    if convention == "equation":
        invariance = (z1 - z2).pow(2).sum(dim=1).mean()
    else:
        invariance = F.mse_loss(z1, z2)
    variance = variance_term(z1, gamma, eps) + variance_term(z2, gamma, eps)
    if convention == "code":
        variance = 0.5 * variance
    covariance = covariance_term(z1) + covariance_term(z2)
    total = sim_coeff * invariance + std_coeff * variance + cov_coeff * covariance
    return (total, invariance, variance, covariance) if return_parts else total


@register
class VICReg(nn.Module):
    """:func:`vicreg_loss` as a module."""

    info = MethodInfo(
        name="vicreg", title="VICReg", family="loss", distribution="none",
        granularity="two batches of embeddings", scaling="not applicable",
        source="Bardes, Ponce, LeCun, ICLR 2022, arXiv:2105.04906 (Eq. 1-6, Algorithm 1)",
        status="paper+code",
        notes="Eq. 5 sums the invariance term over the dimension, the paper's pseudo-code and the authors' "
              "code average over it, and the code also halves the variance terms; convention= selects one of "
              "the three, the default follows the pseudo-code. The variance uses the n - 1 denominator, as "
              "the covariance of Eq. 3 does. In the authors' distributed code the variance and covariance "
              "terms are computed over the embeddings of all devices; here they use the batch that is passed.",
    )

    def __init__(self, sim_coeff: float = 25.0, std_coeff: float = 25.0, cov_coeff: float = 1.0, *,
                 gamma: float = 1.0, eps: float = 1e-4, convention: str = "algorithm") -> None:
        super().__init__()
        if convention not in ("algorithm", "equation", "code"):
            raise ValueError("convention must be 'algorithm', 'equation' or 'code'")
        self.sim_coeff, self.std_coeff, self.cov_coeff = float(sim_coeff), float(std_coeff), float(cov_coeff)
        self.gamma, self.eps = float(gamma), float(eps)
        self.convention = convention

    def forward(self, z1: Tensor, z2: Tensor) -> Tensor:
        return vicreg_loss(z1, z2, self.sim_coeff, self.std_coeff, self.cov_coeff, gamma=self.gamma, eps=self.eps,
                           convention=self.convention)

    def parts(self, z1: Tensor, z2: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """``(total, invariance, variance, covariance)`` for logging."""
        return vicreg_loss(z1, z2, self.sim_coeff, self.std_coeff, self.cov_coeff, gamma=self.gamma, eps=self.eps,
                           convention=self.convention, return_parts=True)

    def extra_repr(self) -> str:
        return (f"sim={self.sim_coeff:g}, std={self.std_coeff:g}, cov={self.cov_coeff:g}, "
                f"convention={self.convention!r}")
