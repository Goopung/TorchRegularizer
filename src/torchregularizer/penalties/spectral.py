"""Penalties and constraints on the singular values of the weights.

Two kinds of tools live here.  A *penalty* is a scalar added to the loss
(spectral norm regularization, the orthogonality regularizers).  A *constraint*
changes the weights in place after every optimizer step (max-norm, the Parseval
retraction, the projection of the spectral norms); its functions end with an
underscore, and each has a small class with a ``step()`` method to call after
``optimizer.step()``.

A weight with more than two dimensions is read as the matrix
``out x (in * kernel size)``, one row per output unit or filter.  Do not confuse
spectral norm *regularization* (a penalty on the largest singular value) with
spectral *normalization* (Miyato et al., 2018), which divides the weight by it
and is part of PyTorch (``torch.nn.utils.parametrizations.spectral_norm``).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register
from . import Selector, Source, _selected, _tensors, _zero

__all__ = ["spectral_norm_penalty", "SpectralNormPenalty", "spectral_projection_", "spectral_radius_schedule",
           "SpectralProjection", "max_norm_", "MaxNorm", "parseval_retraction_", "Parseval", "simplex_projection",
           "orthogonality", "OrthogonalityPenalty", "BigGANOrthogonality"]


def _matrix(weight: Tensor) -> Tensor:
    return weight.reshape(weight.shape[0], -1)


def _weights(source: Source, include: Selector, exclude: Selector) -> List[Tensor]:
    return [t for t in _tensors(source, include, exclude, True) if t.ndim >= 2]


# ------------------------------------------------------------ spectral norm regularization
def spectral_norm_penalty(source: Source, *, include: Selector = None, exclude: Selector = None) -> Tensor:
    """Sum of the squared spectral norms of the selected weights, computed exactly.

    ``loss + 0.5 * lam * spectral_norm_penalty(model)`` is the objective of
    Yoshida & Miyato (arXiv:1705.10941, Eq. 1; ``lam = 0.01`` in the paper).
    This function takes a singular value decomposition of every weight;
    :class:`SpectralNormPenalty` uses the paper's power iteration instead.
    """
    weights = _weights(source, include, exclude)
    if not weights:
        return _zero(source)
    return torch.stack([torch.linalg.matrix_norm(_matrix(w), ord=2).pow(2) for w in weights]).sum()


@register
class SpectralNormPenalty(nn.Module):
    """Spectral norm regularization with one power iteration per call (Yoshida & Miyato, 2017).

    ``penalty = SpectralNormPenalty(model)`` once, then ``loss + 0.5 * lam * penalty()``
    at every step.  For every selected weight the module keeps the estimate of
    the leading right singular vector from the previous call, improves it by
    ``iterations`` power iterations and returns the sum of ``(u^T W v)^2`` with
    ``u`` and ``v`` treated as constants.  The gradient of half that value is
    ``sigma * u v^T``, the term the paper's Algorithm 1 adds to the gradient.
    """

    info = MethodInfo(
        name="spectral_norm_penalty", title="Spectral norm regularization", family="penalty",
        distribution="none", granularity="largest singular value of each weight", scaling="not applicable",
        source="Yoshida and Miyato, arXiv:1705.10941 (Eq. 1, Algorithm 1)",
        status="paper",
        notes="The power iteration is written with normalised vectors; the algorithm box of the paper does not "
              "show the normalisation. Biases are not penalised, as in the paper. The factor lam / 2 is left "
              "to the caller.",
    )

    def __init__(self, model: nn.Module, iterations: int = 1, *, include: Selector = None,
                 exclude: Selector = None) -> None:
        super().__init__()
        if iterations < 1:
            raise ValueError("iterations must be at least 1")
        self._model = [model]
        self.iterations = int(iterations)
        self.names = [name for name, param in _selected(model, include, exclude, True) if param.ndim >= 2]
        params = dict(model.named_parameters())
        for index, name in enumerate(self.names):
            weight = _matrix(params[name])
            vector = torch.randn(weight.shape[1], dtype=weight.dtype, device=weight.device)
            self.register_buffer(f"v{index}", vector / vector.norm())

    def forward(self) -> Tensor:
        params = dict(self._model[0].named_parameters())
        if not self.names:
            return _zero(self._model[0])
        total = []
        for index, name in enumerate(self.names):
            weight = _matrix(params[name])
            v = getattr(self, f"v{index}")
            with torch.no_grad():
                matrix = weight.detach()
                for _ in range(self.iterations):
                    u = matrix @ v
                    u = u / u.norm().clamp_min(torch.finfo(u.dtype).tiny)
                    v = matrix.t() @ u
                    v = v / v.norm().clamp_min(torch.finfo(v.dtype).tiny)
                if self.training:
                    getattr(self, f"v{index}").copy_(v)
            total.append((u @ (weight @ v)).pow(2))
        return torch.stack(total).sum()

    def extra_repr(self) -> str:
        return f"weights={len(self.names)}, iterations={self.iterations}"


# ------------------------------------------------------------------ constraints (in place)
@torch.no_grad()
def spectral_projection_(source: Source, max_norm: float = 1.0, *, include: Selector = None,
                         exclude: Selector = None) -> None:
    """Clip the singular values of every selected weight at ``max_norm``, in place.

    The projection onto the constraint ``|W|_2 <= tau`` that Bietti et al.
    (ICML 2019, Algorithm 1) apply after every gradient step, with a singular
    value decomposition of each weight.
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    for weight in _weights(source, include, exclude):
        u, s, vh = torch.linalg.svd(_matrix(weight), full_matrices=False)
        if bool((s > max_norm).any()):
            weight.copy_(((u * s.clamp(max=max_norm)) @ vh).reshape(weight.shape))


def spectral_radius_schedule(tau: float, step: float, kappa: float) -> float:
    """The decaying radius ``tau * (1 + exp(-step / kappa))`` of the projection of Bietti et al.

    ``step`` and ``kappa`` are in the same unit; the paper uses ``kappa`` of 2
    epochs for regularization and 50 epochs for robustness.
    """
    return tau * (1.0 + math.exp(-step / kappa))


@torch.no_grad()
def max_norm_(source: Source, max_norm: float = 3.0, *, include: Selector = None,
              exclude: Selector = None) -> None:
    """Max-norm constraint: rescale the incoming weight vector of every unit to norm at most ``max_norm``.

    ``w <- max_norm * w / |w|_2`` whenever ``|w|_2 > max_norm``, for every row
    of every selected weight (Srivastava et al., JMLR 2014, Sec. 5.1).  Call it
    after every optimizer step.  The paper reports typical values of 3 to 4.
    """
    if max_norm <= 0:
        raise ValueError("max_norm must be positive")
    for weight in _weights(source, include, exclude):
        weight.copy_(torch.renorm(weight, p=2, dim=0, maxnorm=max_norm))


@torch.no_grad()
def parseval_retraction_(source: Source, beta: float = 0.0003, *, row_fraction: float = 1.0,
                         include: Selector = None, exclude: Selector = None) -> None:
    """One step of the Parseval retraction ``W <- (1 + beta) W - beta W W^T W``, in place.

    This is one gradient step on ``(beta / 2) |W W^T - I|^2``, which pulls the
    rows of ``W`` towards orthonormality (Cisse et al., ICML 2017, Eq. 10-11).
    Call it after every optimizer step.  With ``row_fraction < 1`` a random
    subset of the rows is updated, ``W_S <- (1 + beta) W_S - beta W_S W_S^T W_S``;
    the paper reports that 30 per cent of the rows works well.  The paper uses
    ``beta = 0.0003`` on CIFAR and ``0.0001`` on SVHN.
    """
    if not 0.0 < row_fraction <= 1.0:
        raise ValueError("row_fraction must lie in (0, 1]")
    for weight in _weights(source, include, exclude):
        matrix = _matrix(weight)
        rows = matrix.shape[0]
        if row_fraction < 1.0:
            count = max(1, int(round(row_fraction * rows)))
            index = torch.randperm(rows, device=matrix.device)[:count]
            subset = matrix[index]
            matrix = matrix.clone()
            matrix[index] = (1.0 + beta) * subset - beta * (subset @ subset.t() @ subset)
        else:
            matrix = (1.0 + beta) * matrix - beta * (matrix @ matrix.t() @ matrix)
        weight.copy_(matrix.reshape(weight.shape))


def simplex_projection(values: Tensor) -> Tensor:
    """Euclidean projection of a vector onto the probability simplex.

    Parseval networks combine the inputs of an aggregation layer convexly and
    project the combination weights back onto the simplex after every step
    (Cisse et al., Eq. 12-13).
    """
    if values.ndim != 1:
        raise ValueError("expected a vector")
    ordered, _ = torch.sort(values, descending=True)
    cumulative = torch.cumsum(ordered, dim=0)
    positions = torch.arange(1, values.numel() + 1, dtype=values.dtype, device=values.device)
    valid = (1.0 + positions * ordered) > cumulative
    k = int(valid.nonzero().max()) + 1
    tau = (cumulative[k - 1] - 1.0) / k
    return torch.clamp(values - tau, min=0.0)


class _Constraint:
    """A constraint with the model it acts on; call :meth:`step` after ``optimizer.step()``."""

    def __init__(self, model: nn.Module, *, include: Selector = None, exclude: Selector = None) -> None:
        self.model = model
        self.include = include
        self.exclude = exclude

    def step(self) -> None:
        raise NotImplementedError

    def __call__(self) -> None:
        self.step()


@register
class MaxNorm(_Constraint):
    """:func:`max_norm_` with its model: ``MaxNorm(model, 3.0).step()`` after every optimizer step."""

    info = MethodInfo(
        name="max_norm", title="Max-norm constraint", family="penalty", distribution="none",
        granularity="incoming weight vector of a unit", scaling="not applicable",
        source="Srivastava, Hinton, Krizhevsky, Sutskever, Salakhutdinov, JMLR 15 (2014), Sec. 5.1 and "
               "Appendix A.3",
        status="paper",
        notes="For a convolution the incoming vector of a filter is the whole filter; the paper says only "
              "that convolutional weights were constrained too. Biases are not constrained.",
    )

    def __init__(self, model: nn.Module, max_norm: float = 3.0, *, include: Selector = None,
                 exclude: Selector = None) -> None:
        super().__init__(model, include=include, exclude=exclude)
        self.max_norm = float(max_norm)

    def step(self) -> None:
        max_norm_(self.model, self.max_norm, include=self.include, exclude=self.exclude)


@register
class Parseval(_Constraint):
    """:func:`parseval_retraction_` with its model: ``Parseval(model).step()`` after every optimizer step."""

    info = MethodInfo(
        name="parseval", title="Parseval networks (orthonormality retraction)", family="penalty",
        distribution="none", granularity="rows of each weight matrix", scaling="not applicable",
        source="Cisse, Bojanowski, Grave, Dauphin, Usunier, ICML 2017, arXiv:1704.08847 (Eq. 10-13, Algorithm 1)",
        status="paper",
        notes="Only the weight retraction and the simplex projection (simplex_projection) are provided. The "
              "rescaling of convolution outputs by the kernel size and the convex aggregation layers are "
              "architectural parts of Parseval networks and are left to the model. The paper applies the "
              "retraction to hidden layers only; use exclude= for the output layer. The row subset is drawn "
              "anew at every call.",
    )

    def __init__(self, model: nn.Module, beta: float = 0.0003, *, row_fraction: float = 1.0,
                 include: Selector = None, exclude: Selector = None) -> None:
        super().__init__(model, include=include, exclude=exclude)
        self.beta = float(beta)
        self.row_fraction = float(row_fraction)

    def step(self) -> None:
        parseval_retraction_(self.model, self.beta, row_fraction=self.row_fraction, include=self.include,
                             exclude=self.exclude)


@register
class SpectralProjection(_Constraint):
    """:func:`spectral_projection_` with its model and the decaying radius of the paper.

    ``SpectralProjection(model, tau=0.8, kappa=...)``; call ``step()`` after
    every optimizer step.  With ``kappa`` the radius at step ``t`` is
    ``tau * (1 + exp(-t / kappa))`` (``kappa`` in the unit of your steps),
    without it the radius is ``tau`` throughout.  The paper searches ``tau``
    from 0.5 to 1.4.
    """

    info = MethodInfo(
        name="spectral_projection", title="Spectral norm constraint (projection)", family="penalty",
        distribution="none", granularity="singular values of each weight", scaling="not applicable",
        source="Bietti, Mialon, Chen, Mairal, ICML 2019, arXiv:1810.00363 (Sec. 2, Algorithm 1)",
        status="paper",
        notes="A convolution is projected through its filter matrix out x (in * kernel size); the paper "
              "speaks of a reshaped filter matrix without giving the shape. This bounds the norm of that "
              "matrix, not the operator norm of the convolution.",
    )

    def __init__(self, model: nn.Module, tau: float = 1.0, *, kappa: Optional[float] = None,
                 include: Selector = None, exclude: Selector = None) -> None:
        super().__init__(model, include=include, exclude=exclude)
        self.tau = float(tau)
        self.kappa = kappa
        self.steps = 0

    def radius(self) -> float:
        if self.kappa is None:
            return self.tau
        return spectral_radius_schedule(self.tau, self.steps, float(self.kappa))

    def step(self) -> None:
        self.steps += 1
        spectral_projection_(self.model, self.radius(), include=self.include, exclude=self.exclude)


# --------------------------------------------------------------- orthogonality regularizers
def _power_norm(matrix: Tensor, iterations: int) -> Tensor:
    """Estimate of the spectral norm of a symmetric matrix from products with a random vector."""
    v = torch.randn(matrix.shape[0], dtype=matrix.dtype, device=matrix.device)
    tiny = torch.finfo(matrix.dtype).tiny
    u = matrix @ v
    for _ in range(iterations - 1):
        v = matrix @ u
        v = v / v.norm().clamp_min(tiny).detach()
        u = matrix @ v
    w = matrix @ u
    return w.norm() / u.norm().clamp_min(tiny)


def orthogonality(source: Source, mode: str = "so", *, include: Selector = None, exclude: Selector = None,
                  iterations: int = 1) -> Tensor:
    """Orthogonality regularizers of the filters of the selected weights, summed over the weights.

    With ``G`` the Gram matrix of the filters (``W W^T`` for ``W`` of shape
    ``out x fan_in``, one row per filter):

    ``"so"``
        soft orthogonality ``|G - I|_F^2`` (Bansal et al., NeurIPS 2018, Eq. 1).
    ``"dso"``
        double soft orthogonality: ``"so"`` plus the same term for the Gram
        matrix of the columns, ``|W^T W - I|_F^2`` (Eq. 2).
    ``"mc"``
        mutual coherence, the largest absolute entry of ``G - I`` (Eq. 4).
    ``"srip"``
        spectral restricted isometry property, the spectral norm of ``G - I``
        (Eq. 6), estimated as in Eq. 7 from a random vector ``v``:
        ``u = (G - I) v``, ``|(G - I) u| / |u|``.  ``iterations`` repeats the
        pair of products.
    ``"off_diagonal"``
        ``|G * (1 - I)|_F^2``: the off-diagonal part only, which leaves the
        norms of the filters free (Brock et al., ICLR 2019, Eq. 3).
    ``"l1"``
        the sum of the absolute entries of ``G - I`` (Brock et al., ICLR 2017,
        Eq. 6).

    Bansal et al. decay the coefficient during training, from 0.1-0.2 to zero.
    """
    if mode not in ("so", "dso", "mc", "srip", "off_diagonal", "l1"):
        raise ValueError("mode must be 'so', 'dso', 'mc', 'srip', 'off_diagonal' or 'l1'")
    if iterations < 1:
        raise ValueError("iterations must be at least 1")
    weights = _weights(source, include, exclude)
    if not weights:
        return _zero(source)
    total = []
    for weight in weights:
        flat = _matrix(weight)
        gram = flat @ flat.t()
        eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        residual = gram - eye
        if mode == "so":
            total.append(residual.pow(2).sum())
        elif mode == "dso":
            other = flat.t() @ flat
            other = other - torch.eye(other.shape[0], dtype=other.dtype, device=other.device)
            total.append(residual.pow(2).sum() + other.pow(2).sum())
        elif mode == "mc":
            total.append(residual.abs().max())
        elif mode == "srip":
            total.append(_power_norm(residual, iterations))
        elif mode == "off_diagonal":
            total.append((gram * (1.0 - eye)).pow(2).sum())
        else:
            total.append(residual.abs().sum())
    return torch.stack(total).sum()


class _Orthogonality(nn.Module):
    mode = "so"

    def __init__(self, mode: Optional[str] = None, *, include: Selector = None, exclude: Selector = None,
                 iterations: int = 1) -> None:
        super().__init__()
        if mode is not None:
            self.mode = mode
        self.include = include
        self.exclude = exclude
        self.iterations = int(iterations)

    def forward(self, source: Source) -> Tensor:
        return orthogonality(source, self.mode, include=self.include, exclude=self.exclude,
                             iterations=self.iterations)

    def extra_repr(self) -> str:
        return f"mode={self.mode!r}"


@register
class OrthogonalityPenalty(_Orthogonality):
    """:func:`orthogonality` as a module: ``OrthogonalityPenalty("srip")(model)``."""

    info = MethodInfo(
        name="orthogonality", title="Orthogonality regularizers (SO, DSO, MC, SRIP)", family="penalty",
        distribution="none", granularity="Gram matrix of the filters of each weight", scaling="not applicable",
        source="Bansal, Chen, Wang, NeurIPS 2018, arXiv:1810.09102 (Eq. 1-2, 4, 6-7)",
        status="paper",
        notes="The paper writes the kernel with the filters as columns; the Gram matrix of the filters is the "
              "same. Its norm in the mutual-coherence term is not defined; the largest absolute entry is used. "
              "For SRIP the random vector is drawn anew at every call, and the gradient flows through both "
              "products; the paper does not say whether the vector is kept between steps.",
    )


@register
class BigGANOrthogonality(_Orthogonality):
    """The orthogonal regularization of BigGAN: ``BigGANOrthogonality()(generator)``.

    Penalises the off-diagonal entries of the Gram matrix of the filters, so
    that filters are pushed apart but their norms are left free.  The paper
    uses the coefficient ``1e-4`` on the generator.
    """

    info = MethodInfo(
        name="biggan_orthogonality", title="Orthogonal regularization (off-diagonal, BigGAN)", family="penalty",
        distribution="none", granularity="Gram matrix of the filters of each weight", scaling="not applicable",
        source="Brock, Donahue, Simonyan, ICLR 2019, arXiv:1809.11096 (Eq. 3)",
        status="paper",
        notes="The paper does not say how a kernel is reshaped or which Gram matrix is meant; the Gram matrix "
              "of the filters is used, following the paper's description of the term as the pairwise "
              "similarity between filters.",
    )
    mode = "off_diagonal"

    def __init__(self, *, include: Selector = None, exclude: Selector = None) -> None:
        super().__init__(None, include=include, exclude=exclude)
