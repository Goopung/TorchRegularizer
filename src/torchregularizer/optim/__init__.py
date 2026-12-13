"""Regularization inside the optimization loop: sharpness-aware steps, gradient noise, early stopping.

The sharpness-aware methods wrap an optimizer that already exists::

    base = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    sam = SAM(base, rho=0.05)

    def closure():
        sam.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        return loss

    loss = sam.step(closure, model=model)       # two forward and backward passes

Learning-rate schedulers are attached to the base optimizer as usual.  Weight
averaging (stochastic weight averaging, exponential moving averages) is part of
PyTorch, ``torch.optim.swa_utils``, and is not duplicated here.
"""
from __future__ import annotations

import copy
from typing import Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register
from ..core.utils import frozen_running_stats

__all__ = ["SAM", "FriendlySAM", "GSAM", "gsam_rho", "GradientNoise", "add_gradient_noise_", "EarlyStopping",
           "PrecheltStopping"]

_INF = float("inf")


def _number(value: Union[float, Tensor]) -> float:
    return value.item() if isinstance(value, Tensor) else float(value)


# ------------------------------------------------------------------------------------- SAM
@register
class SAM:
    """Sharpness-aware minimization (Foret et al., arXiv:2010.01412) and its adaptive form ASAM.

    One update needs two gradients.  The first, at the current weights ``w``,
    gives the perturbation ``e(w) = rho * g / |g|_2`` (the paper's Eq. 2 for the
    Euclidean ball); the second, at ``w + e(w)``, is the one the base optimizer
    applies at ``w`` (Eq. 3; the dependence of ``e`` on ``w`` is ignored, as in
    the paper).

    Parameters
    ----------
    optimizer:
        The optimizer that applies the update.  Its weight decay acts at ``w``,
        not at the perturbed point.
    rho:
        Radius of the neighbourhood.  The paper searches
        ``{0.01, 0.02, 0.05, 0.1, 0.2, 0.5}`` and uses 0.05 on ImageNet.  A
        parameter group of the optimizer may carry its own ``"rho"``.
    adaptive:
        ``False`` for SAM.  ``True`` or ``"element"`` for ASAM (Kwon et al.,
        ICML 2021) with the element-wise operator ``T_w = |w| + eta``, which
        makes the neighbourhood invariant to rescaling of the weights:
        ``e = rho * T_w^2 g / |T_w g|_2``.  ``"filter"`` uses the norm of the
        filter instead of ``|w|`` for convolution kernels (the paper's Eq. 5).
        ASAM needs a larger ``rho``; the paper uses 0.5 on CIFAR-10 and 1.0 on
        CIFAR-100 where it uses 0.05 and 0.1 for SAM.
    norm:
        ``2`` or ``float("inf")``.  With the maximum norm the perturbation is
        ``rho * sign(g)`` (``rho * T_w * sign(g)`` for ASAM).
    eta:
        Stability constant of ASAM, added to ``T_w``; 0.01 in the paper.
    eps:
        Added to the gradient norm in the denominator.

    Use :meth:`step` with a closure, or the two halves yourself::

        criterion(model(x), y).backward()
        sam.first_step()                                  # w -> w + e(w); gradients cleared
        with frozen_running_stats(model):                 # optional, see below
            criterion(model(x), y).backward()
        sam.second_step()                                 # back to w, then the base optimizer steps
        sam.zero_grad()

    The second pass sees perturbed weights.  Wrapping it in
    :func:`torchregularizer.frozen_running_stats` (or passing ``model=`` to
    :meth:`step`) keeps it out of the running statistics of batch
    normalisation; the paper does not discuss this, it is an option of this
    library.
    """

    info = MethodInfo(
        name="sam", title="SAM / ASAM", family="optimization", distribution="none",
        granularity="the whole weight vector", scaling="not applicable",
        source="Foret, Kleiner, Mobahi, Neyshabur, arXiv:2010.01412 (Eq. 2-3, Algorithm 1); adaptive form: Kwon, "
               "Kim, Park, Choi, ICML 2021, arXiv:2102.11600 (Eq. 5, Algorithm 1)",
        status="paper",
        notes="m-sharpness (one perturbation per sub-batch or accelerator) is not implemented: the perturbation "
              "is computed from the gradient of the whole mini-batch. For ASAM, parameters with fewer than two "
              "dimensions (biases, normalisation parameters) are not normalised: the paper replaces the bias "
              "entries of T_w by constants and does not discuss normalisation layers; the constant is 1 here. "
              "adaptive='filter' treats only kernels with three or more dimensions as filters.",
    )

    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.05, *,
                 adaptive: Union[bool, str] = False, norm: float = 2, eta: float = 0.01, eps: float = 1e-12) -> None:
        if not isinstance(optimizer, torch.optim.Optimizer):
            raise TypeError("optimizer must be a torch.optim.Optimizer; build it first and pass it in")
        if rho < 0:
            raise ValueError("rho must not be negative")
        if adaptive is True:
            adaptive = "element"
        if adaptive not in (False, "element", "filter"):
            raise ValueError("adaptive must be False, True, 'element' or 'filter'")
        if norm not in (2, _INF):
            raise ValueError("norm must be 2 or float('inf')")
        self.optimizer = optimizer
        self.rho = float(rho)
        self.adaptive = adaptive
        self.norm = norm
        self.eta = float(eta)
        self.eps = float(eps)
        self._saved: List[Tuple[Tensor, Tensor]] = []
        #: Norm of the (scaled) gradient that defined the last perturbation.
        self.last_grad_norm: Optional[float] = None

    # ------------------------------------------------------------------ plumbing
    @property
    def param_groups(self) -> List[dict]:
        return self.optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        return {"optimizer": self.optimizer.state_dict(), "rho": self.rho}

    def load_state_dict(self, state: dict) -> None:
        self.optimizer.load_state_dict(state["optimizer"])
        self.rho = float(state["rho"])

    @property
    def perturbed(self) -> bool:
        """Whether the weights are at ``w + e(w)`` at the moment."""
        return bool(self._saved)

    # --------------------------------------------------------------------- hooks
    def _direction(self, param: Tensor) -> Tensor:
        """The vector that defines the perturbation of ``param``; the gradient for SAM."""
        return param.grad

    def _before_perturbation(self, params: List[Tensor]) -> None:
        """Called with the parameters that have a gradient, before they are moved."""

    def _after_restore(self) -> None:
        """Called when the weights are back at ``w`` and ``.grad`` holds the gradient at ``w + e``."""

    def _scale(self, param: Tensor) -> Optional[Tensor]:
        if self.adaptive is False or param.ndim < 2:
            return None
        if self.adaptive == "filter" and param.ndim >= 3:
            norms = param.detach().flatten(1).norm(dim=1)
            return norms.reshape((-1,) + (1,) * (param.ndim - 1)).expand_as(param) + self.eta
        return param.detach().abs() + self.eta

    # --------------------------------------------------------------------- steps
    @torch.no_grad()
    def first_step(self, zero_grad: bool = True) -> None:
        """Move the weights from ``w`` to ``w + e(w)``, using the gradients that are in ``.grad``."""
        if self._saved:
            raise RuntimeError("first_step() was called twice; call second_step() or restore() first")
        entries = []
        for group in self.optimizer.param_groups:
            rho = float(group.get("rho", self.rho))
            for param in group["params"]:
                if param.grad is not None:
                    entries.append((param, rho))
        if not entries:
            raise RuntimeError("no gradients found: call backward() before first_step()")
        self._before_perturbation([param for param, _ in entries])
        moves = []
        if self.norm == 2:
            device = entries[0][0].device
            squares = []
            for param, rho in entries:
                direction, scale = self._direction(param), self._scale(param)
                squares.append((direction if scale is None else scale * direction).pow(2).sum().to(device))
                moves.append((param, rho, direction if scale is None else scale * scale * direction))
            total = torch.stack(squares).sum().sqrt()
            self.last_grad_norm = total.item()
            for param, rho, move in moves:
                self._saved.append((param, param.detach().clone()))
                param.add_(move * (rho / (total.to(param.device) + self.eps)))
        else:
            self.last_grad_norm = None
            for param, rho in entries:
                direction, scale = self._direction(param), self._scale(param)
                move = direction.sign() if scale is None else scale * direction.sign()
                self._saved.append((param, param.detach().clone()))
                param.add_(move, alpha=rho)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def restore(self) -> None:
        """Put the weights back at ``w`` without an update (after an exception in the second pass, say)."""
        for param, old in self._saved:
            param.copy_(old)
        self._saved.clear()

    @torch.no_grad()
    def second_step(self, zero_grad: bool = False) -> None:
        """Return to ``w`` and let the base optimizer apply the gradients that are in ``.grad``."""
        if not self._saved:
            raise RuntimeError("second_step() needs first_step() before it")
        self.restore()
        self._after_restore()
        self.optimizer.step()
        if zero_grad:
            self.zero_grad()

    def step(self, closure: Callable[[], Tensor], *, model: Optional[nn.Module] = None) -> Tensor:
        """One full update; returns the loss at ``w``.

        ``closure`` clears the gradients, computes the loss, calls ``backward()``
        and returns the loss; it is called twice.  With ``model`` the second
        call does not update the running statistics of its normalisation layers.
        """
        loss = closure()
        self.first_step(zero_grad=True)
        try:
            with frozen_running_stats(model):
                closure()
        except BaseException:
            self.restore()
            raise
        self.second_step()
        return loss

    def __repr__(self) -> str:
        return (f"{type(self).__name__}({type(self.optimizer).__name__}, rho={self.rho:g}, "
                f"adaptive={self.adaptive!r}, norm={self.norm})")


@register
class FriendlySAM(SAM):
    """Friendly SAM (Li et al., CVPR 2024): perturb along the batch-specific part of the gradient.

    The gradient of a mini-batch is split into the full gradient, estimated by
    an exponential moving average ``m_t = lam * m_{t-1} + (1 - lam) * g_t`` of
    the mini-batch gradients, and the rest; the perturbation uses the rest
    only, ``e = rho * d / |d|_2`` with ``d = g_t - sigma * m_t`` (the paper's
    Eq. 10 and 14, Algorithm 1).

    ``sigma`` is 1 in all experiments of the paper; ``lam`` is tuned over
    ``{0.6, 0.9, 0.95}`` (0.9 for WRN-28-10 and PyramidNet-110, 0.6 for the other
    CIFAR settings, 0.95 on ImageNet).
    """

    info = MethodInfo(
        name="friendly_sam", title="Friendly SAM (F-SAM)", family="optimization", distribution="none",
        granularity="the whole weight vector", scaling="not applicable",
        source="Li, Zhou, He, Cheng, Huang, CVPR 2024, arXiv:2403.12350 (Eq. 10, 14, Algorithm 1)",
        status="paper",
        notes="The moving average is taken over the gradients in .grad, which do not include the weight decay "
              "that the base optimizer adds; the paper does not say whether its average does.",
    )

    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.05, *, sigma: float = 1.0,
                 lam: float = 0.9, eps: float = 1e-12) -> None:
        super().__init__(optimizer, rho, eps=eps)
        if not 0.0 <= lam < 1.0:
            raise ValueError("lam must lie in [0, 1)")
        self.sigma = float(sigma)
        self.lam = float(lam)
        self._average: Dict[Tensor, Tensor] = {}

    def _direction(self, param: Tensor) -> Tensor:
        average = self._average.get(param)
        if average is None:
            average = torch.zeros_like(param)
            self._average[param] = average
        average.mul_(self.lam).add_(param.grad, alpha=1.0 - self.lam)
        return param.grad - self.sigma * average

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["average"] = [self._average.get(param) for group in self.optimizer.param_groups
                            for param in group["params"]]
        return state

    def load_state_dict(self, state: dict) -> None:
        super().load_state_dict(state)
        params = [param for group in self.optimizer.param_groups for param in group["params"]]
        self._average = {param: value.to(param.device).clone()
                         for param, value in zip(params, state["average"]) if value is not None}


@register
class GSAM(SAM):
    """Surrogate gap guided SAM (Zhuang et al., ICLR 2022).

    After the two gradients of SAM, the gradient ``g`` at ``w`` is split into
    the part parallel to the gradient ``g_p`` at the perturbed point and the
    part orthogonal to it, and the update uses ``g_p - alpha * g_orth``
    (Algorithm 1 of the paper).  Moving against ``g_orth`` shrinks the
    surrogate gap ``f(w + e) - f(w)`` without increasing the perturbed loss to
    first order.

    The paper ties ``rho`` to the learning rate; :func:`gsam_rho` computes that
    schedule, assign its value to ``gsam.rho`` before every step.  Both ``rho``
    and ``alpha`` are searched per architecture in the paper; for ResNet-50 on
    ImageNet it reports ``rho`` from 0.04 down to 0.02 and ``alpha = 0.01``.
    """

    info = MethodInfo(
        name="gsam", title="GSAM", family="optimization", distribution="none",
        granularity="the whole weight vector", scaling="not applicable",
        source="Zhuang, Gong, Yuan, Cui, Adam, Dvornek, Tatikonda, Duncan, Liu, ICLR 2022, arXiv:2203.08065 "
               "(Eq. 3-6, Algorithm 1)",
        status="paper",
        notes="The split of the gradient is the orthogonal projection onto the perturbed gradient, taken over "
              "all parameters jointly, which the decomposition of Eq. 6 implies; the main text prints no "
              "formula for it.",
    )

    def __init__(self, optimizer: torch.optim.Optimizer, rho: float = 0.05, alpha: float = 0.01, *,
                 eps: float = 1e-12) -> None:
        super().__init__(optimizer, rho, eps=eps)
        self.alpha = float(alpha)
        self._first: List[Tuple[Tensor, Tensor]] = []

    def _before_perturbation(self, params: List[Tensor]) -> None:
        self._first = [(param, param.grad.detach().clone()) for param in params]

    def restore(self) -> None:
        if not self._saved:
            self._first = []
        super().restore()

    def _after_restore(self) -> None:
        pairs = [(param, first) for param, first in self._first if param.grad is not None]
        self._first = []
        if not pairs:
            return
        device = pairs[0][0].device
        inner = torch.stack([(first * param.grad).sum().to(device) for param, first in pairs]).sum()
        square = torch.stack([param.grad.pow(2).sum().to(device) for param, _ in pairs]).sum()
        coefficient = inner / (square + self.eps)
        for param, first in pairs:
            orthogonal = first - coefficient.to(param.device) * param.grad
            param.grad.add_(orthogonal, alpha=-self.alpha)


def gsam_rho(lr: float, lr_min: float, lr_max: float, rho_min: float, rho_max: float) -> float:
    """The radius schedule of GSAM: ``rho`` follows the learning rate between ``rho_min`` and ``rho_max``.

    ``rho = rho_min + (rho_max - rho_min) * (lr - lr_min) / (lr_max - lr_min)``
    (Algorithm 1 of the paper).  For a constant learning rate, where the
    formula is undefined, ``rho_max`` is returned.
    """
    if lr_max == lr_min:
        return float(rho_max)
    return float(rho_min + (rho_max - rho_min) * (lr - lr_min) / (lr_max - lr_min))


# -------------------------------------------------------------------------- gradient noise
def _parameters(source: Union[nn.Module, Iterable[Tensor]]) -> List[Tensor]:
    return list(source.parameters()) if isinstance(source, nn.Module) else list(source)


@torch.no_grad()
def add_gradient_noise_(params: Union[nn.Module, Iterable[Tensor]], std: float) -> None:
    """Add independent Gaussian noise of standard deviation ``std`` to every gradient entry, in place."""
    if std < 0:
        raise ValueError("std must not be negative")
    if std == 0:
        return
    for param in _parameters(params):
        if param.grad is not None:
            param.grad.add_(torch.randn_like(param.grad), alpha=float(std))


@register
class GradientNoise:
    """Annealed Gaussian gradient noise (Neelakantan et al., arXiv:1511.06807).

    Call :meth:`step` after ``backward()`` (and after gradient clipping, which
    is where the paper adds the noise) and before ``optimizer.step()``.  The
    variance at step ``t`` is ``eta / (1 + t)^gamma`` (the paper's Eq. 1); the
    paper selects ``eta`` from ``{0.01, 0.3, 1.0}`` and fixes ``gamma = 0.55``.
    """

    info = MethodInfo(
        name="gradient_noise", title="Gradient noise", family="optimization", distribution="gaussian",
        granularity="entry of the gradient", scaling="none; the variance decays as eta / (1 + t)^gamma",
        source="Neelakantan, Vilnis, Le, Sutskever, Kaiser, Kurach, Martens, arXiv:1511.06807 (Eq. 1)",
        status="paper",
        notes="The step counter starts at 0, so the first variance is eta; the paper does not say where it "
              "starts.",
    )

    def __init__(self, params: Union[nn.Module, Iterable[Tensor]], eta: float = 0.3, gamma: float = 0.55) -> None:
        if eta < 0:
            raise ValueError("eta must not be negative")
        self.params = _parameters(params)
        self.eta = float(eta)
        self.gamma = float(gamma)
        self.t = 0

    @property
    def std(self) -> float:
        """Standard deviation of the noise that the next call of :meth:`step` adds."""
        return (self.eta / (1.0 + self.t) ** self.gamma) ** 0.5

    def step(self) -> None:
        add_gradient_noise_(self.params, self.std)
        self.t += 1

    def __repr__(self) -> str:
        return f"GradientNoise(eta={self.eta:g}, gamma={self.gamma:g}, t={self.t})"


# -------------------------------------------------------------------------- early stopping
class _BestKeeper:
    """Keeps a copy of the weights at the best validation value."""

    def __init__(self, keep_best: bool) -> None:
        self.keep_best = bool(keep_best)
        self.best_state: Optional[dict] = None

    def _remember(self, model: Optional[nn.Module]) -> None:
        if model is not None and self.keep_best:
            self.best_state = copy.deepcopy(model.state_dict())

    def restore(self, model: nn.Module) -> None:
        """Load the weights that were stored at the best value into ``model``."""
        if self.best_state is None:
            raise RuntimeError("no state was stored: pass the model to step() and keep keep_best=True")
        model.load_state_dict(self.best_state)


@register
class EarlyStopping(_BestKeeper):
    """Stop training when the monitored value has not improved for ``patience`` evaluations.

    ``stop = stopper.step(validation_loss, model)`` once per evaluation.  An
    improvement is a change of more than ``min_delta`` in the direction of
    ``mode`` (``"min"`` for a loss, ``"max"`` for an accuracy).  With a model
    the weights at the best value are kept and :meth:`restore` loads them back,
    which is what makes early stopping a regularizer: the returned model is the
    one at the best validation value, not the last one.
    """

    info = MethodInfo(
        name="early_stopping", title="Early stopping (patience)", family="optimization", distribution="none",
        granularity="the training run", scaling="not applicable",
        source="Goodfellow, Bengio, Courville, Deep Learning (2016), Sec. 7.8",
        status="generic",
    )

    def __init__(self, patience: int = 10, *, min_delta: float = 0.0, mode: str = "min",
                 keep_best: bool = True) -> None:
        super().__init__(keep_best)
        if patience < 1:
            raise ValueError("patience must be at least 1")
        if mode not in ("min", "max"):
            raise ValueError("mode must be 'min' or 'max'")
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.mode = mode
        self.best: Optional[float] = None
        self.best_step: Optional[int] = None
        self.bad_steps = 0
        self.steps = 0
        self.should_stop = False

    def step(self, value: Union[float, Tensor], model: Optional[nn.Module] = None) -> bool:
        value = _number(value)
        self.steps += 1
        if self.best is None:
            improved = True
        elif self.mode == "min":
            improved = value < self.best - self.min_delta
        else:
            improved = value > self.best + self.min_delta
        if improved:
            self.best, self.best_step, self.bad_steps = value, self.steps, 0
            self._remember(model)
        else:
            self.bad_steps += 1
        self.should_stop = self.bad_steps >= self.patience
        return self.should_stop

    def __repr__(self) -> str:
        return f"EarlyStopping(patience={self.patience}, min_delta={self.min_delta:g}, mode={self.mode!r})"


@register
class PrecheltStopping(_BestKeeper):
    """The three classes of stopping criteria of Prechelt, "Early Stopping - but when?" (1998).

    With the validation error ``E_va`` and its minimum so far ``E_opt``, the
    generalization loss is ``GL(t) = 100 * (E_va(t) / E_opt(t) - 1)`` (in per
    cent).  Training is divided into strips of ``strip`` epochs; the training
    progress of a strip is ``P_k(t) = 1000 * (sum of E_tr over the strip /
    (k * min of E_tr over the strip) - 1)``.

    ``criterion``
        ``"GL"``: stop as soon as ``GL(t) > threshold``.
        ``"PQ"``: stop at the end of the first strip with
        ``GL(t) / P_k(t) > threshold``.
        ``"UP"``: stop when the validation error has increased from one strip
        end to the next in ``threshold`` successive strips.
    ``threshold``
        The paper evaluates GL with 1, 2, 3, 5; PQ with 0.5, 0.75, 1, 2, 3; UP
        with 2, 3, 4, 6, 8.
    ``strip``
        Strip length ``k``; 5 in the paper.
    ``min_progress``
        If given, also stop when the training progress of a strip falls below
        it; the paper's experiments use 0.1.

    Call ``stop = stopper.step(validation_error, training_error, model)`` once
    per epoch (errors must be positive).  The training error is needed for
    ``"PQ"`` and for ``min_progress``.  The paper's advice: GL maximises the
    chance of a good run, PQ the average quality when the network overfits
    little, UP when it overfits more; slower criteria gain about 4 per cent in
    error for about four times the training time.
    """

    info = MethodInfo(
        name="prechelt_stopping", title="Early stopping criteria GL, PQ, UP", family="optimization",
        distribution="none", granularity="the training run", scaling="not applicable",
        source="Prechelt, 'Early Stopping - but when?', in Neural Networks: Tricks of the Trade (Springer, 1998), "
               "Sec. 2.1",
        status="paper",
        notes="The paper measures the validation error only at the end of a strip; here step() takes it every "
              "epoch, GL is checked at every epoch as in its definition, and PQ and UP at the ends of strips.",
    )

    def __init__(self, criterion: str, threshold: float, *, strip: int = 5, min_progress: Optional[float] = None,
                 keep_best: bool = True) -> None:
        super().__init__(keep_best)
        criterion = criterion.upper()
        if criterion not in ("GL", "PQ", "UP"):
            raise ValueError("criterion must be 'GL', 'PQ' or 'UP'")
        if strip < 1:
            raise ValueError("strip must be at least 1")
        if criterion == "UP" and (threshold < 1 or int(threshold) != threshold):
            raise ValueError("for 'UP' the threshold is the number of successive strips, a positive integer")
        self.criterion = criterion
        self.threshold = float(threshold)
        self.strip = int(strip)
        self.min_progress = None if min_progress is None else float(min_progress)
        self.validation: List[float] = []
        self.training: List[Optional[float]] = []
        self.best: Optional[float] = None
        self.best_step: Optional[int] = None
        self.increases = 0
        self.should_stop = False
        self.reason: Optional[str] = None

    @property
    def epoch(self) -> int:
        return len(self.validation)

    def generalization_loss(self) -> float:
        """``GL`` at the last epoch, in per cent."""
        return 100.0 * (self.validation[-1] / self.best - 1.0)

    def progress(self) -> Optional[float]:
        """``P_k`` over the last ``strip`` epochs, in per thousand; ``None`` without training errors."""
        window = self.training[-self.strip:]
        if len(window) < self.strip or any(value is None for value in window):
            return None
        return 1000.0 * (sum(window) / (self.strip * min(window)) - 1.0)

    def step(self, validation_error: Union[float, Tensor], training_error: Union[None, float, Tensor] = None,
             model: Optional[nn.Module] = None) -> bool:
        value = _number(validation_error)
        if value <= 0:
            raise ValueError("the criteria are ratios of errors and need positive values")
        train = None if training_error is None else _number(training_error)
        if train is not None and train <= 0:
            raise ValueError("the criteria are ratios of errors and need positive values")
        self.validation.append(value)
        self.training.append(train)
        if self.best is None or value < self.best:
            self.best, self.best_step = value, self.epoch
            self._remember(model)
        strip_end = self.epoch % self.strip == 0
        stop, reason = False, None
        if self.criterion == "GL":
            stop = self.generalization_loss() > self.threshold
        elif strip_end and self.criterion == "PQ":
            progress = self.progress()
            if progress is None:
                raise ValueError("'PQ' needs the training error of every epoch")
            loss = self.generalization_loss()
            quotient = loss / progress if progress > 0 else (_INF if loss > 0 else 0.0)
            stop = quotient > self.threshold
        elif strip_end and self.criterion == "UP" and self.epoch > self.strip:
            if value > self.validation[-1 - self.strip]:
                self.increases += 1
            else:
                self.increases = 0
            stop = self.increases >= int(self.threshold)
        if stop:
            reason = self.criterion
        if not stop and strip_end and self.min_progress is not None:
            progress = self.progress()
            if progress is not None and progress < self.min_progress:
                stop, reason = True, "progress"
        self.should_stop = self.should_stop or stop
        if stop:
            self.reason = reason
        return self.should_stop

    def __repr__(self) -> str:
        return f"PrecheltStopping({self.criterion!r}, {self.threshold:g}, strip={self.strip})"
