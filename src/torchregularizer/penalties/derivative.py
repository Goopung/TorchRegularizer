"""Penalties on derivatives of the network: Jacobian, input gradient, Hessian, and bounds of the RKHS norm.

These penalties differentiate through a gradient (double backpropagation), so
they cost one or more extra backward passes per step.  The per-example
quantities assume that the output of an example depends on that example only;
batch normalisation in training mode breaks this assumption slightly, because
it couples the examples of a mini-batch.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Union

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register

__all__ = ["jacobian_penalty", "JacobianRegularizer", "input_gradient_penalty", "InputGradientPenalty",
           "hessian_penalty", "HessianPenalty", "perturbation_penalty", "RKHSLowerBound"]


def _reduce(values: Tensor, reduction: str) -> Tensor:
    if reduction == "none":
        return values
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    if reduction == "max":
        return values.max()
    raise ValueError("reduction must be 'mean', 'sum', 'max' or 'none'")


# -------------------------------------------------------------------------------- Jacobian
def jacobian_penalty(outputs: Tensor, inputs: Tensor, n_proj: int = 1, *, reduction: str = "mean",
                     create_graph: bool = True) -> Tensor:
    """Squared Frobenius norm of the input-output Jacobian of every example.

    ``inputs`` must require a gradient and ``outputs = model(inputs)`` must be
    the logits ``batch x C`` (other shapes are flattened per example)::

        x.requires_grad_(True)
        logits = model(x)
        loss = F.cross_entropy(logits, y) + 0.5 * lam * jacobian_penalty(logits, x)

    Parameters
    ----------
    n_proj:
        Number of random projections of the estimator of Hoffman, Roberts and
        Yaida (arXiv:1908.02729, Eq. 7 and Algorithm 1): with ``v`` uniform on
        the unit sphere, ``C * |v^T J|^2`` is an unbiased estimate of
        ``|J|_F^2`` at the cost of one backward pass.  ``-1`` computes the norm
        exactly with ``C`` backward passes.
    reduction:
        ``"mean"`` over the batch, as in the paper's Eq. 5 (which multiplies the
        mean by ``lam / 2``; the paper uses ``lam = 0.01`` on MNIST and
        CIFAR-10); ``"max"`` for the largest value of the batch, the
        gradient-norm bound of Bietti et al. (2019); ``"sum"``; ``"none"``.
    create_graph:
        Keep the graph of the gradient so that the penalty can be trained;
        ``False`` to measure it only.
    """
    if n_proj == 0 or n_proj < -1:
        raise ValueError("n_proj must be a positive number of projections or -1 for the exact norm")
    flat = outputs.flatten(1)
    batch, classes = flat.shape
    total = flat.new_zeros(batch)
    if n_proj == -1:
        for c in range(classes):
            gradient, = torch.autograd.grad(flat[:, c].sum(), inputs, create_graph=create_graph, retain_graph=True)
            total = total + gradient.flatten(1).pow(2).sum(dim=1)
    else:
        for _ in range(n_proj):
            v = torch.randn_like(flat)
            v = v / v.norm(dim=1, keepdim=True).clamp_min(torch.finfo(flat.dtype).tiny)
            gradient, = torch.autograd.grad((flat * v).sum(), inputs, create_graph=create_graph, retain_graph=True)
            total = total + classes * gradient.flatten(1).pow(2).sum(dim=1) / n_proj
    return _reduce(total, reduction)


@register
class JacobianRegularizer(nn.Module):
    """:func:`jacobian_penalty` as a module: ``JacobianRegularizer(n_proj=1)(logits, x)``."""

    info = MethodInfo(
        name="jacobian", title="Jacobian regularization", family="penalty", distribution="none",
        granularity="input-output Jacobian of the logits", scaling="not applicable",
        source="Hoffman, Roberts, Yaida, arXiv:1908.02729 (Eq. 3, 5, 7, Algorithm 1)",
        status="paper",
        notes="The estimate carries the factor C of Eq. 7 and Algorithm 1 (Eq. 8 as printed omits it). The "
              "factor lam / 2 of Eq. 5 is left to the caller. The paper states the number of projections "
              "only for its cost measurements (one).",
    )

    def __init__(self, n_proj: int = 1, reduction: str = "mean") -> None:
        super().__init__()
        self.n_proj = int(n_proj)
        self.reduction = reduction

    def forward(self, outputs: Tensor, inputs: Tensor) -> Tensor:
        return jacobian_penalty(outputs, inputs, self.n_proj, reduction=self.reduction)

    def extra_repr(self) -> str:
        return f"n_proj={self.n_proj}, reduction={self.reduction!r}"


# -------------------------------------------------------------------------- input gradient
def input_gradient_penalty(losses: Tensor, inputs: Tensor, *, reduction: str = "mean",
                           create_graph: bool = True) -> Tensor:
    """Squared norm of the gradient of the loss of every example with respect to its input.

    ``losses`` holds one loss per example (``reduction="none"`` of the
    criterion); a scalar is taken as their *sum*.  The result is
    ``|d loss_n / d x_n|_2^2`` reduced over the batch: ``"mean"``, or ``"sum"``
    as in Eq. 6 of Ross & Doshi-Velez (AAAI 2018), ``"max"`` or ``"none"``.
    This is double backpropagation (Drucker & Le Cun, 1992) with the
    cross-entropy as the energy.
    """
    gradient, = torch.autograd.grad(losses.sum(), inputs, create_graph=create_graph, retain_graph=True)
    return _reduce(gradient.flatten(1).pow(2).sum(dim=1), reduction)


@register
class InputGradientPenalty(nn.Module):
    """:func:`input_gradient_penalty` as a module: ``InputGradientPenalty()(per_example_losses, x)``."""

    info = MethodInfo(
        name="input_gradient", title="Input gradient regularization (double backpropagation)", family="penalty",
        distribution="none", granularity="gradient of the loss with respect to the input",
        scaling="not applicable",
        source="Ross and Doshi-Velez, AAAI 2018, arXiv:1711.09404 (Eq. 6), which attributes the idea to Drucker "
               "and Le Cun (1992)",
        status="paper",
        notes="Eq. 6 sums over the examples; the default here averages. The paper gives no value of the "
              "coefficient: it is chosen on validation data.",
    )

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction

    def forward(self, losses: Tensor, inputs: Tensor) -> Tensor:
        return input_gradient_penalty(losses, inputs, reduction=self.reduction)


# ---------------------------------------------------------------------------------- Hessian
def hessian_penalty(fn: Callable[[Tensor], Union[Tensor, Sequence[Tensor]]], z: Tensor, *, k: int = 2,
                    epsilon: float = 0.1, reduction: str = "max",
                    fn_z: Union[None, Tensor, Sequence[Tensor]] = None) -> Tensor:
    """The Hessian Penalty: variance of second directional derivatives along random sign vectors.

    For a scalar function with Hessian ``H`` in ``z``, ``Var_v(v^T H v)`` over
    Rademacher vectors ``v`` equals twice the sum of the squared off-diagonal
    entries of ``H`` (Peebles et al., ECCV 2020, Theorem 1), so minimising it
    makes the input dimensions act independently.  ``v^T H v`` is estimated by
    the second central difference
    ``(fn(z + eps v) - 2 fn(z) + fn(z - eps v)) / eps^2`` (Eq. 5) and the
    variance by the unbiased sample variance over ``k`` vectors.

    Parameters
    ----------
    fn:
        The function; it may return one tensor or several (intermediate
        activations), whose penalties are summed, as the authors' code does.
    k, epsilon:
        2 and 0.1 in the paper.
    reduction:
        ``"max"`` over the output elements (the paper's Eq. 3 and pseudo-code)
        or ``"mean"`` (used for BigGAN in the paper's appendix).
    fn_z:
        ``fn(z)`` if it has been computed already.

    The paper adds the penalty to the generator loss with a weight of 0.025 to
    0.1 that is warmed up linearly.
    """
    if k < 2:
        raise ValueError("k must be at least 2: the variance needs two samples")
    if reduction not in ("max", "mean"):
        raise ValueError("reduction must be 'max' or 'mean'")
    centre = fn(z) if fn_z is None else fn_z
    centre_list = [centre] if isinstance(centre, Tensor) else list(centre)
    differences: List[List[Tensor]] = [[] for _ in centre_list]
    for _ in range(k):
        v = torch.randint(0, 2, z.shape, device=z.device).to(z.dtype) * 2.0 - 1.0
        plus, minus = fn(z + epsilon * v), fn(z - epsilon * v)
        plus_list = [plus] if isinstance(plus, Tensor) else list(plus)
        minus_list = [minus] if isinstance(minus, Tensor) else list(minus)
        for store, c, a, b in zip(differences, centre_list, plus_list, minus_list):
            store.append((a - 2.0 * c + b) / (epsilon ** 2))
    total = centre_list[0].new_zeros(())
    for store in differences:
        variance = torch.stack(store).var(dim=0)
        total = total + (variance.max() if reduction == "max" else variance.mean())
    return total


@register
class HessianPenalty(nn.Module):
    """:func:`hessian_penalty` as a module: ``HessianPenalty()(generator, z)``."""

    info = MethodInfo(
        name="hessian_penalty", title="Hessian Penalty", family="penalty", distribution="none",
        granularity="Hessian of the outputs with respect to the input", scaling="not applicable",
        source="Peebles, Peebles, Zhu, Efros, Torralba, ECCV 2020, arXiv:2008.10599 (Eq. 2-5)",
        status="paper+code",
        notes="The value is the variance itself, which is twice the sum of squared off-diagonal Hessian "
              "entries (Theorem 1; the paper's appendix defines the penalty as half of it). That the "
              "penalties of several activations are summed is taken from the authors' code.",
    )

    def __init__(self, k: int = 2, epsilon: float = 0.1, reduction: str = "max") -> None:
        super().__init__()
        self.k = int(k)
        self.epsilon = float(epsilon)
        self.reduction = reduction

    def forward(self, fn: Callable[[Tensor], Union[Tensor, Sequence[Tensor]]], z: Tensor,
                fn_z: Union[None, Tensor, Sequence[Tensor]] = None) -> Tensor:
        return hessian_penalty(fn, z, k=self.k, epsilon=self.epsilon, reduction=self.reduction, fn_z=fn_z)

    def extra_repr(self) -> str:
        return f"k={self.k}, epsilon={self.epsilon:g}, reduction={self.reduction!r}"


# ----------------------------------------------------------------- bounds of the RKHS norm
def perturbation_penalty(fn: Callable[[Tensor], Tensor], x: Tensor, radius: float = 1.0, *, steps: int = 5,
                         step_size: Optional[float] = None, classes: Optional[Sequence[int]] = None) -> Tensor:
    """Largest change of the outputs under a perturbation of bounded norm, over the mini-batch.

    For every output ``k`` the function looks for
    ``sup_{x in batch, |d|_2 <= radius} f_k(x + d) - f_k(x)`` by projected
    gradient ascent on ``d`` and returns the sum over the outputs, the
    adversarial-perturbation lower bound of the RKHS norm of Bietti et al.
    (ICML 2019, Eq. 5-6 and Sec. 2.2).  The perturbation that is found is
    treated as a constant; the gradient reaches the parameters through
    ``f_k(x + d)`` and ``f_k(x)`` of the maximising example.

    ``steps`` is 5 in the paper.  The paper does not give the step size; here
    every step moves by ``step_size`` along the normalised gradient, and the
    default is ``2.5 * radius / steps``.  ``classes`` restricts the sum to some
    outputs, which saves passes: the cost is ``steps + 1`` forward passes per
    output.
    """
    if steps < 1:
        raise ValueError("steps must be at least 1")
    step = 2.5 * radius / steps if step_size is None else float(step_size)
    shape = (-1,) + (1,) * (x.ndim - 1)
    tiny = torch.finfo(x.dtype).tiny
    clean = fn(x).flatten(1)
    indices = range(clean.shape[1]) if classes is None else classes
    total = clean.new_zeros(())
    for k in indices:
        delta = torch.zeros_like(x)
        for _ in range(steps):
            delta.requires_grad_(True)
            gain = fn(x + delta).flatten(1)[:, k].sum()
            gradient, = torch.autograd.grad(gain, delta)
            direction = gradient / gradient.flatten(1).norm(dim=1).clamp_min(tiny).reshape(shape)
            delta = delta.detach() + step * direction
            norm = delta.flatten(1).norm(dim=1).clamp_min(tiny).reshape(shape)
            delta = delta * torch.clamp(radius / norm, max=1.0)
        change = fn(x + delta.detach()).flatten(1)[:, k] - clean[:, k]
        total = total + change.max()
    return total


@register
class RKHSLowerBound(nn.Module):
    """Lower bounds of the RKHS norm of a network as penalties (Bietti et al., ICML 2019).

    ``kind="gradient"``
        The largest squared gradient norm over the mini-batch, summed over the
        outputs: ``max_x sum_k |grad f_k(x)|^2`` (the paper's Eq. 8 with its
        multi-class rule).  Call ``penalty(outputs, inputs)`` with inputs that
        require a gradient; it is :func:`jacobian_penalty` with
        ``reduction="max"``, exact by default.
    ``kind="perturbation"``
        :func:`perturbation_penalty`; call ``penalty(model, inputs)``.

    The paper combines such a lower bound with an upper bound of the norm, a
    constraint on the spectral norms of the layers
    (:class:`~torchregularizer.penalties.SpectralProjection`) or a penalty on
    them (:class:`~torchregularizer.penalties.SpectralNormPenalty`), and
    reports that the combination often works better than either alone.
    """

    info = MethodInfo(
        name="rkhs_lower_bound", title="Kernel-based regularization (RKHS-norm bounds)", family="penalty",
        distribution="none", granularity="the function computed by the network", scaling="not applicable",
        source="Bietti, Mialon, Chen, Mairal, ICML 2019, arXiv:1810.00363 (Eq. 5-8, Sec. 2.2)",
        status="paper",
        notes="Implemented: the gradient penalty and the adversarial-perturbation penalty, with the supremum "
              "taken over the mini-batch as in the paper. Not implemented: the penalties based on image "
              "deformations (Eq. 15-16). The step size of the inner maximisation is not given in the paper. "
              "Eq. 5 defines the perturbation quantity without a square although its name carries "
              "one; the value returned is the unsquared supremum.",
    )

    def __init__(self, kind: str = "gradient", *, n_proj: int = -1, radius: float = 1.0, steps: int = 5,
                 step_size: Optional[float] = None) -> None:
        super().__init__()
        if kind not in ("gradient", "perturbation"):
            raise ValueError("kind must be 'gradient' or 'perturbation'")
        self.kind = kind
        self.n_proj = int(n_proj)
        self.radius = float(radius)
        self.steps = int(steps)
        self.step_size = step_size

    def forward(self, first, inputs: Tensor) -> Tensor:
        if self.kind == "gradient":
            return jacobian_penalty(first, inputs, self.n_proj, reduction="max")
        return perturbation_penalty(first, inputs, self.radius, steps=self.steps, step_size=self.step_size)

    def extra_repr(self) -> str:
        return f"kind={self.kind!r}"
