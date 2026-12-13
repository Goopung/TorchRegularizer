"""Perturbations of residual branches: Shake-Shake, ShakeDrop, Swapout, and the NASNet drop-path schedule.

These methods multiply the output of a residual branch by a random coefficient
whose value in the forward pass may differ from the factor applied to the
gradient in the backward pass.  :func:`shake` builds such a product with
ordinary autograd, so no custom ``autograd.Function`` is needed and the modules
work under ``torch.compile`` and with higher-order gradients of the value path.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["shake", "shake_shake", "ShakeShake", "shake_drop", "ShakeDrop", "swapout", "Swapout",
           "scheduled_drop_path_rate"]

Range = Union[float, Tuple[float, float], Sequence[float]]


def shake(x: Tensor, forward: Tensor, backward: Tensor) -> Tensor:
    """``x * forward`` in value, with the gradient with respect to ``x`` multiplied by ``backward``."""
    return x * backward + (x * (forward - backward)).detach()


def _coefficient_shape(x: Tensor, level: str) -> Tuple[int, ...]:
    if level == "batch":
        return (1,) * x.ndim
    if level == "image":
        return (x.shape[0],) + (1,) * (x.ndim - 1)
    if level == "channel":
        if x.ndim < 2:
            raise ValueError("level='channel' needs an input with a channel dimension")
        return tuple(x.shape[:2]) + (1,) * (x.ndim - 2)
    if level == "pixel":
        return tuple(x.shape)
    raise ValueError("level must be 'batch', 'image', 'channel' or 'pixel'")


def _uniform(x: Tensor, shape: Tuple[int, ...], bounds: Range) -> Tensor:
    low, high = (float(bounds), float(bounds)) if isinstance(bounds, (int, float)) else (float(bounds[0]),
                                                                                         float(bounds[1]))
    if high < low:
        raise ValueError("a range must be given as (low, high) with low <= high")
    if low == high:
        return torch.full(shape, low, dtype=x.dtype, device=x.device)
    return torch.empty(shape, dtype=x.dtype, device=x.device).uniform_(low, high)


def _mean(bounds: Range) -> float:
    return float(bounds) if isinstance(bounds, (int, float)) else 0.5 * (float(bounds[0]) + float(bounds[1]))


# ------------------------------------------------------------------------------ Shake-Shake
def shake_shake(branch1: Tensor, branch2: Tensor, training: bool = True, *, forward: str = "shake",
                backward: str = "shake", level: str = "image") -> Tensor:
    """Combine the two residual branches of a block with a random convex weight (Gastaldi, 2017).

    Forward ``alpha * branch1 + (1 - alpha) * branch2`` with ``alpha ~ U(0, 1)``;
    the gradients of the two branches are multiplied by ``beta`` and
    ``1 - beta``; at inference both weights are 0.5.  Add the result to the
    skip connection: ``x + shake_shake(f1(x), f2(x), self.training)``.

    Parameters
    ----------
    forward:
        ``"shake"`` (random ``alpha``) or ``"even"`` (``alpha = 0.5``).
    backward:
        ``"shake"`` (a new, independent ``beta ~ U(0, 1)``), ``"even"``
        (``beta = 0.5``) or ``"keep"`` (``beta = alpha``).
    level:
        ``"image"``: one coefficient per example; ``"batch"``: one for the
        mini-batch.

    The paper names the variants forward-backward-level; its best results are
    Shake-Shake-Image on CIFAR-10 and Shake-Even-Image on CIFAR-100.
    """
    if forward not in ("shake", "even"):
        raise ValueError("forward must be 'shake' or 'even'")
    if backward not in ("shake", "even", "keep"):
        raise ValueError("backward must be 'shake', 'even' or 'keep'")
    if level not in ("image", "batch"):
        raise ValueError("level must be 'image' or 'batch'")
    if branch1.shape != branch2.shape:
        raise ValueError("the two branches must have the same shape")
    if not training:
        return 0.5 * (branch1 + branch2)
    shape = _coefficient_shape(branch1, level)
    alpha = _uniform(branch1, shape, (0.0, 1.0) if forward == "shake" else 0.5)
    if backward == "keep":
        return alpha * branch1 + (1.0 - alpha) * branch2
    beta = _uniform(branch1, shape, (0.0, 1.0) if backward == "shake" else 0.5)
    return shake(branch1, alpha, beta) + shake(branch2, 1.0 - alpha, 1.0 - beta)


@register
class ShakeShake(nn.Module):
    """:func:`shake_shake` as a module: ``x + ShakeShake()(branch1(x), branch2(x))``."""

    info = MethodInfo(
        name="shake_shake", title="Shake-Shake", family="structured", distribution="uniform",
        granularity="pair of residual branches, per image or per mini-batch",
        scaling="expectation: both branches are weighted 0.5 at inference",
        source="Gastaldi, arXiv:1705.07485 (Eq. 2, Sec. 1.2 and 2)",
        status="paper",
        notes="At image level the backward coefficient is drawn per image too; the paper does not state "
              "this separately for the backward pass. The method needs a block with two parallel residual "
              "branches.",
    )

    def __init__(self, forward: str = "shake", backward: str = "shake", level: str = "image") -> None:
        super().__init__()
        self.forward_mode, self.backward_mode, self.level = forward, backward, level
        shake_shake(torch.zeros(1, 1), torch.zeros(1, 1), False, forward=forward, backward=backward, level=level)

    def forward(self, branch1: Tensor, branch2: Tensor) -> Tensor:
        return shake_shake(branch1, branch2, self.training, forward=self.forward_mode,
                           backward=self.backward_mode, level=self.level)

    def extra_repr(self) -> str:
        return f"forward={self.forward_mode!r}, backward={self.backward_mode!r}, level={self.level!r}"


# -------------------------------------------------------------------------------- ShakeDrop
def shake_drop(x: Tensor, p: float, training: bool = True, *, alpha: Range = (-1.0, 1.0),
               beta: Range = (0.0, 1.0), level: str = "pixel", gate_level: str = "image") -> Tensor:
    """ShakeDrop on the output ``x`` of a residual branch (Yamada et al., 2019).

    With a gate ``b`` that is 0 with probability ``p``, the branch is
    multiplied by ``b + alpha - b * alpha`` in the forward pass and its
    gradient by ``b + beta - b * beta``: where the gate is 1 the block is the
    original one, where it is 0 the output is scaled by ``alpha`` and the
    gradient by ``beta``.  At inference the branch is multiplied by the
    expectation ``(1 - p) + p * E[alpha]``.

    Parameters
    ----------
    p:
        Probability of perturbing the branch.  The paper writes
        ``p_l = 1 - p`` for the probability that the gate is 1 and lets it
        decay linearly with depth, ``p_l = 1 - (l / L) * (1 - p_L)``, with
        ``p_L = 0.5``; in this library's terms that is
        ``depth_profile(L, 0.5, first_zero=False)``.
    alpha, beta:
        Ranges ``(low, high)`` of the uniform coefficients, or a number for a
        constant.  The paper uses ``alpha`` in [-1, 1] and ``beta`` in [0, 1]
        for PyramidNet and for networks without a ReLU at the end of the block,
        and ``alpha = 0`` for the original ResNet.
    level:
        Where ``alpha`` and ``beta`` are drawn: ``"pixel"`` (every element, the
        paper's recommendation), ``"channel"``, ``"image"`` or ``"batch"``.
    gate_level:
        Where the gate is drawn: ``"image"`` or ``"batch"``.
    """
    check_probability(p, "p")
    if gate_level not in ("image", "batch"):
        raise ValueError("gate_level must be 'image' or 'batch'")
    shape = _coefficient_shape(x, level)
    if not training:
        return x * ((1.0 - p) + p * _mean(alpha))
    if p == 0.0:
        return x
    gate = torch.empty(_coefficient_shape(x, gate_level), dtype=x.dtype, device=x.device).bernoulli_(1.0 - p)
    a = _uniform(x, shape, alpha)
    b = _uniform(x, shape, beta)
    return shake(x, gate + (1.0 - gate) * a, gate + (1.0 - gate) * b)


@register
class ShakeDrop(Regularizer):
    """:func:`shake_drop` as a module: ``x + ShakeDrop(p)(branch(x))``."""

    info = MethodInfo(
        name="shake_drop", title="ShakeDrop", family="structured", distribution="bernoulli gate, uniform scale",
        granularity="residual branch; coefficients per element, channel, image or mini-batch",
        scaling="expectation: the branch is multiplied by (1 - p) + p * E[alpha] at inference",
        source="Yamada, Iwamura, Akiba, Kise, IEEE Access 7 (2019), arXiv:1802.02375 (Eq. 5-8, Sec. IV)",
        status="paper",
        notes="p is the probability that the gate is 0, one minus the paper's p_l. The level at which the "
              "gate is drawn is this library's choice (per image by default). The paper's sections disagree "
              "about the range of alpha for PyramidNet; the default is alpha in [-1, 1].",
    )
    distribution = "bernoulli"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, alpha: Range = (-1.0, 1.0),
                 beta: Range = (0.0, 1.0), level: str = "pixel", gate_level: str = "image") -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.5)
        self.alpha, self.beta = alpha, beta
        self.level, self.gate_level = level, gate_level
        shake_drop(torch.zeros(1, 1), self.p, True, alpha=alpha, beta=beta, level=level, gate_level=gate_level)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def inference_scale(self) -> Optional[Tensor]:
        return torch.tensor((1.0 - self.p) + self.p * _mean(self.alpha))

    def forward(self, x: Tensor) -> Tensor:
        return shake_drop(x, self.p, self.training, alpha=self.alpha, beta=self.beta, level=self.level,
                          gate_level=self.gate_level)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, alpha={self.alpha}, beta={self.beta}, level={self.level!r}"


# ---------------------------------------------------------------------------------- Swapout
def swapout(x: Tensor, fx: Tensor, theta1: float = 0.5, theta2: float = 0.5, training: bool = True, *,
            skip_forward: bool = False) -> Tensor:
    """Swapout of a residual block with input ``x`` and residual ``fx = F(x)`` (Singh et al., 2016).

    ``Theta1 * x + Theta2 * fx`` with independent Bernoulli masks per unit, of
    means ``theta1`` and ``theta2``: every unit outputs 0, ``x``, ``F(x)`` or
    ``x + F(x)``, so the layer samples from dropout, stochastic depth and the
    residual block at once.  ``skip_forward=True`` is the paper's SkipForward,
    ``Theta * x + (1 - Theta) * fx`` with one mask of mean ``theta1``.

    When ``training`` is false the masks are replaced by their means (the
    paper's deterministic inference).  The paper reports clearly better results
    from stochastic inference, the average of 30 sampled passes: keep the
    module in training mode and average.  ``theta`` falling linearly from 1 at
    the first block to 0.5 at the last was the paper's best setting.
    """
    check_probability(theta1, "theta1")
    check_probability(theta2, "theta2")
    if x.shape != fx.shape:
        raise ValueError("the input and the residual must have the same shape")
    if not training:
        return theta1 * x + ((1.0 - theta1) if skip_forward else theta2) * fx
    mask1 = torch.empty_like(x).bernoulli_(theta1)
    if skip_forward:
        return mask1 * x + (1.0 - mask1) * fx
    mask2 = torch.empty_like(fx).bernoulli_(theta2)
    return mask1 * x + mask2 * fx


@register
class Swapout(nn.Module):
    """:func:`swapout` as a module: ``Swapout(theta1, theta2)(x, block(x))`` replaces ``x + block(x)``."""

    info = MethodInfo(
        name="swapout", title="Swapout", family="structured", distribution="bernoulli",
        granularity="unit of the skip connection and of the residual",
        scaling="expectation at inference (deterministic inference); the paper recommends averaging sampled "
                "passes instead",
        source="Singh, Hoiem, Forsyth, arXiv:1605.06465 (Eq. 3-4, Sec. 3.2)",
        status="paper",
        notes="theta1 and theta2 are the probabilities of keeping a unit of the input and of the residual, as "
              "in the paper. Masks are drawn per example; the paper says per unit and does not mention "
              "examples.",
    )

    def __init__(self, theta1: float = 0.5, theta2: float = 0.5, *, skip_forward: bool = False) -> None:
        super().__init__()
        self.theta1 = check_probability(theta1, "theta1")
        self.theta2 = check_probability(theta2, "theta2")
        self.skip_forward = bool(skip_forward)

    def forward(self, x: Tensor, fx: Tensor) -> Tensor:
        return swapout(x, fx, self.theta1, self.theta2, self.training, skip_forward=self.skip_forward)

    def extra_repr(self) -> str:
        return f"theta1={self.theta1:g}, theta2={self.theta2:g}, skip_forward={self.skip_forward}"


# ---------------------------------------------------------------------- scheduled drop path
def scheduled_drop_path_rate(step: int, total_steps: int, cell: int, num_cells: int,
                             final_rate: float = 0.4) -> float:
    """Drop-path probability of ScheduledDropPath (NASNet) for one cell at one training step.

    ``min(step / total_steps, 1) * (cell + 1) / num_cells * final_rate``: the
    probability grows linearly over training and with the depth of the cell
    (``cell`` counts from 0), and reaches ``final_rate`` in the last cell at the
    end of training.  Use it with :class:`torchregularizer.DropPath`
    (per-example masks, inverted scaling), which is what the reference code
    does.

    The paper (Zoph et al., arXiv:1707.07012) says only that every path is
    dropped with a probability that is increased linearly over training.  The
    scaling with depth and the values, ``final_rate`` 0.4 for CIFAR-10 and 0.3
    for the large ImageNet model, are those of the TF-slim reference code.
    """
    check_probability(final_rate, "final_rate")
    if total_steps < 1 or num_cells < 1:
        raise ValueError("total_steps and num_cells must be positive")
    if not 0 <= cell < num_cells:
        raise ValueError("cell must lie in [0, num_cells)")
    progress = min(max(step, 0) / total_steps, 1.0)
    return progress * (cell + 1) / num_cells * final_rate
