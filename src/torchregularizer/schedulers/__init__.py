"""Schedules of the regularization strength: over training time and over depth.

Two different things are called a "schedule" in the literature, and they are
kept apart here:

* a **time schedule** changes a rate during training (early and late dropout,
  curriculum dropout, the V shape of Scheduled DropHead).  It is a
  :class:`Schedule` driven by a :class:`RegularizationScheduler`, which works
  like a learning-rate scheduler;
* a **depth profile** gives every layer its own rate (the linear rule of
  stochastic depth, front-loaded dropout).  It is a plain list of rates made by
  :func:`depth_profile` or :func:`front_loaded_profile`.

The two combine: pass a depth profile as ``scale`` to the scheduler and the rate
of layer ``l`` at step ``t`` is ``profile[l] * schedule(t)``.
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Union

from torch import nn

__all__ = [
    "Schedule",
    "ConstantSchedule",
    "LinearSchedule",
    "CosineSchedule",
    "PiecewiseSchedule",
    "EarlySchedule",
    "LateSchedule",
    "CurriculumSchedule",
    "VShapeSchedule",
    "EarlyDropoutSchedule",
    "LateDropoutSchedule",
    "RegularizationScheduler",
    "depth_profile",
    "front_loaded_profile",
    "find_regularizers",
    "LossDrivenRate",
    "compute_budget",
]

Number = Union[int, float]


def _steps(amount: Number, total: int, name: str) -> int:
    """A duration given as a fraction of training (float) or a number of steps (int)."""
    if isinstance(amount, bool):
        raise TypeError(f"{name} must be a number")
    if isinstance(amount, int):
        if amount < 0:
            raise ValueError(f"{name} must not be negative")
        return min(amount, total)
    if not 0.0 <= amount <= 1.0:
        raise ValueError(f"{name} as a fraction must lie in [0, 1]; pass an int for a number of steps")
    return int(round(amount * total))


class Schedule:
    """A value as a function of the training step.

    Sub-classes implement :meth:`value` for step ``0 <= step < total``.
    """

    def value(self, step: int, total: int) -> float:
        raise NotImplementedError

    def values(self, total: int) -> List[float]:
        """The whole schedule as a list, one value per step."""
        return [self.value(step, total) for step in range(total)]

    @staticmethod
    def _progress(step: int, total: int) -> float:
        """Progress in ``[0, 1]``: 0 at the first step and 1 at the last."""
        if total <= 1:
            return 0.0
        return min(max(step, 0), total - 1) / (total - 1)

    def __repr__(self) -> str:
        fields = ", ".join(f"{k}={v!r}" for k, v in vars(self).items())
        return f"{type(self).__name__}({fields})"


class ConstantSchedule(Schedule):
    """The same value at every step."""

    def __init__(self, value: float) -> None:
        self.constant = float(value)

    def value(self, step: int, total: int) -> float:
        return self.constant


class LinearSchedule(Schedule):
    """Linear interpolation from ``start`` at the first step to ``end`` at the last.

    ``LinearSchedule(0, 1)`` and ``LinearSchedule(1, 0)`` are the increasing and
    decreasing time schedules of Elhoushi et al. (ICML 2026), which multiply a
    depth profile.
    """

    def __init__(self, start: float, end: float) -> None:
        self.start = float(start)
        self.end = float(end)

    def value(self, step: int, total: int) -> float:
        t = self._progress(step, total)
        return self.start + (self.end - self.start) * t


class CosineSchedule(Schedule):
    """Half-cosine interpolation from ``start`` at the first step to ``end`` at the last."""

    def __init__(self, start: float, end: float) -> None:
        self.start = float(start)
        self.end = float(end)

    def value(self, step: int, total: int) -> float:
        t = self._progress(step, total)
        return self.start + (self.end - self.start) * 0.5 * (1.0 - math.cos(math.pi * t))


class PiecewiseSchedule(Schedule):
    """Constant values on consecutive phases.

    ``durations`` are relative lengths (epochs, for instance) and are scaled to
    the total number of steps.  The schedule of Guided Dropout (DR) in its paper
    is ``PiecewiseSchedule([0, 0.2, 0.15, 0.1], [40, 60, 50, 50])``.
    """

    def __init__(self, values: Sequence[float], durations: Sequence[float]) -> None:
        if len(values) != len(durations) or not values:
            raise ValueError("values and durations need the same, non-zero length")
        if any(d <= 0 for d in durations):
            raise ValueError("durations must be positive")
        self.phase_values = [float(v) for v in values]
        self.durations = [float(d) for d in durations]

    def value(self, step: int, total: int) -> float:
        position = (step + 0.5) / max(total, 1) * sum(self.durations)
        edge = 0.0
        for value, duration in zip(self.phase_values, self.durations):
            edge += duration
            if position < edge:
                return value
        return self.phase_values[-1]


class EarlySchedule(Schedule):
    """Regularize only at the start of training (early dropout; Liu et al., ICML 2023).

    The rate is ``rate`` during the first ``cutoff`` steps and zero afterwards.
    ``shape="constant"`` holds the rate and ``"linear"`` lets it fall to exactly
    zero at the last early step; these are the two schedules of the reference
    code, whose default is linear with dropout switched off after 50 of 300 or
    600 epochs, updated every iteration.  ``"cosine"`` is an option of this
    library.

    ``cutoff`` is a fraction of training (float) or a number of steps (int).
    """

    def __init__(self, rate: float, cutoff: Number = 0.1, shape: str = "linear") -> None:
        if shape not in ("constant", "linear", "cosine"):
            raise ValueError("shape must be 'constant', 'linear' or 'cosine'")
        self.rate = float(rate)
        self.cutoff = cutoff
        self.shape = shape

    def value(self, step: int, total: int) -> float:
        early = _steps(self.cutoff, total, "cutoff")
        if step >= early:
            return 0.0
        if self.shape == "constant":
            return self.rate
        t = step / (early - 1) if early > 1 else 0.0
        if self.shape == "linear":
            return self.rate * (1.0 - t)
        return self.rate * 0.5 * (1.0 + math.cos(math.pi * t))


class LateSchedule(Schedule):
    """Regularize only after the start of training (late dropout; Liu et al., ICML 2023).

    The rate is zero during the first ``cutoff`` steps and ``rate`` afterwards.
    """

    def __init__(self, rate: float, cutoff: Number = 0.1) -> None:
        self.rate = float(rate)
        self.cutoff = cutoff

    def value(self, step: int, total: int) -> float:
        return 0.0 if step < _steps(self.cutoff, total, "cutoff") else self.rate


class CurriculumSchedule(Schedule):
    """Curriculum dropout: start without dropout and approach the target rate (Morerio et al., ICCV 2017).

    The paper schedules the retain probability as
    ``theta(t) = (1 - theta) * exp(-gamma * t) + theta`` with ``gamma = 10 / T``
    for ``T`` gradient updates.  In terms of the drop rate ``p = 1 - theta``
    this is ``p * (1 - exp(-gamma * t / T))`` with ``gamma = 10``.
    """

    def __init__(self, rate: float, gamma: float = 10.0) -> None:
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.rate = float(rate)
        self.gamma = float(gamma)

    def value(self, step: int, total: int) -> float:
        return self.rate * (1.0 - math.exp(-self.gamma * step / max(total, 1)))


class VShapeSchedule(Schedule):
    """The V-shaped schedule of Scheduled DropHead (Zhou et al., 2020).

    The rate falls linearly from ``start`` to zero during the warm-up and then
    rises linearly to ``end`` over the rest of training.  The paper sets
    ``end = start``.  ``warmup`` is a fraction of training (float) or a number
    of steps (int).
    """

    def __init__(self, start: float, end: Optional[float] = None, warmup: Number = 0.1) -> None:
        self.start = float(start)
        self.end = float(start if end is None else end)
        self.warmup = warmup

    def value(self, step: int, total: int) -> float:
        turn = _steps(self.warmup, total, "warmup")
        if step < turn:
            return self.start * (1.0 - step / turn)
        rest = total - 1 - turn
        if rest <= 0:
            return self.end if step > turn else 0.0
        return self.end * (step - turn) / rest


#: Names used in the literature for the two schedules of Liu et al. (2023).
EarlyDropoutSchedule = EarlySchedule
LateDropoutSchedule = LateSchedule


# ----------------------------------------------------------------------------- depth
def depth_profile(num_layers: int, rate: float, shape: str = "increasing", *, end: Optional[float] = None,
                  first_zero: bool = True) -> List[float]:
    """Per-layer drop rates for ``num_layers`` layers, input side first.

    ``shape``
        ``"constant"``: ``rate`` everywhere.

        ``"increasing"``: linear from zero at the first layer to ``rate`` at the
        last, ``rate * l / (L - 1)`` for ``l = 0..L-1``, the linear rule of
        stochastic depth as Elhoushi et al. (2026) write it.  With
        ``first_zero=False`` the rates are ``rate * l / L`` for ``l = 1..L``,
        the indexing of Huang et al. (2016).

        ``"decreasing"``: linear from ``rate`` at the first layer to ``end``
        (default 0) at the last.  DropKey recommends a ratio that decreases with
        depth but gives no end value.

        ``"alternating"``: ``rate`` on the odd layers (second, fourth, ...) and
        zero on the others, the alternating distribution of Elhoushi et al.

    ``end``
        Rate of the last layer for ``"decreasing"``, or of the first layer for
        ``"increasing"`` (overrides ``first_zero``).
    """
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    n = num_layers
    if shape == "constant":
        return [float(rate)] * n
    if shape == "increasing":
        if end is not None:
            low = float(end)
            return [low + (rate - low) * (i / (n - 1) if n > 1 else 1.0) for i in range(n)]
        if first_zero:
            return [rate * (i / (n - 1) if n > 1 else 1.0) for i in range(n)]
        return [rate * (i + 1) / n for i in range(n)]
    if shape == "decreasing":
        low = 0.0 if end is None else float(end)
        return [rate + (low - rate) * (i / (n - 1) if n > 1 else 0.0) for i in range(n)]
    if shape == "alternating":
        return [float(rate) if i % 2 == 1 else 0.0 for i in range(n)]
    raise ValueError("shape must be 'constant', 'increasing', 'decreasing' or 'alternating'")


def front_loaded_profile(num_layers: int, mean_rate: float, max_rate: float) -> List[float]:
    """Front-loaded dropout: spend the whole budget on the first layers at the maximal rate.

    Fernandez-Sarmiento (ICML 2026) derives, for multilayer perceptrons, that
    among depth profiles with a given mean the best one is a step: the maximal
    value on the first fraction ``f = mean / max`` of the layers and zero on the
    rest.  This function returns that step for ``num_layers`` layers; when
    ``f * num_layers`` is not an integer the boundary layer gets the remainder,
    so the mean of the profile is ``mean_rate``.

    Notes
    -----
    This is a profile over *depth*, not a schedule over training time.  The
    result is derived for multilayer perceptrons; on a Vision Transformer the
    paper's own experiments favour a linearly decreasing profile
    (``depth_profile(n, rate, "decreasing")``).
    """
    if num_layers < 1:
        raise ValueError("num_layers must be at least 1")
    if not 0.0 <= mean_rate <= max_rate <= 1.0:
        raise ValueError("need 0 <= mean_rate <= max_rate <= 1")
    if max_rate == 0.0:
        return [0.0] * num_layers
    budget = mean_rate * num_layers
    full = min(num_layers, int(budget / max_rate + 1e-9))      # layers at the maximal rate
    profile = [float(max_rate)] * full
    if full < num_layers:
        rest = round(budget - full * max_rate, 12)             # rounded: no 0.10000000000000009
        profile.append(min(max(rest, 0.0), float(max_rate)))
        profile += [0.0] * (num_layers - full - 1)
    return profile


# ------------------------------------------------------------------------- scheduler
def find_regularizers(model: nn.Module, *types: type, attribute: str = "p") -> List[nn.Module]:
    """Modules of ``model`` that are instances of ``types`` and have ``attribute``, in definition order.

    For a network whose blocks are registered from input to output this is the
    depth order, which is what depth profiles need.
    """
    if not types:
        raise ValueError("name at least one type, for example DropPath")
    found = []
    for module in model.modules():
        if isinstance(module, types) and hasattr(module, attribute):
            found.append(module)
    return found


class RegularizationScheduler:
    """Drive the rate of one or several regularizers through training.

    It works like a learning-rate scheduler: build it after the model, then call
    :meth:`step` once per optimizer step (or once per epoch; ``total_steps`` is
    counted in whatever unit you step).

    Parameters
    ----------
    targets:
        A module or a list of modules whose ``attribute`` is to be set.
    schedule:
        A :class:`Schedule`.
    total_steps:
        Length of training in steps.
    attribute:
        Name of the attribute to set; ``"p"`` (drop probability) by default.
        ``"gamma"`` and ``"alpha"`` schedule the two rates of Targeted Dropout.
    scale:
        Optional multiplier per target, typically a depth profile.  The value
        written to target ``i`` is ``scale[i] * schedule(step)``.

    Example
    -------
    >>> paths = find_regularizers(model, DropPath)
    >>> scheduler = RegularizationScheduler(paths, EarlySchedule(1.0, cutoff=0.1), total_steps=1000,
    ...                                     scale=depth_profile(len(paths), 0.5))
    >>> for batch in loader:
    ...     train_step(batch)
    ...     scheduler.step()
    """

    def __init__(self, targets: Union[nn.Module, Iterable[nn.Module]], schedule: Schedule, total_steps: int,
                 attribute: str = "p", scale: Optional[Sequence[float]] = None) -> None:
        self.targets = [targets] if isinstance(targets, nn.Module) else list(targets)
        if not self.targets:
            raise ValueError("no targets to schedule")
        if total_steps < 1:
            raise ValueError("total_steps must be at least 1")
        for target in self.targets:
            if not hasattr(target, attribute):
                raise AttributeError(f"{type(target).__name__} has no attribute {attribute!r}")
        if scale is not None and len(scale) != len(self.targets):
            raise ValueError(f"scale has {len(scale)} entries for {len(self.targets)} targets")
        self.schedule = schedule
        self.total_steps = int(total_steps)
        self.attribute = attribute
        self.scale = None if scale is None else [float(s) for s in scale]
        self.last_step = 0
        self._apply()

    def value(self) -> float:
        """Scheduled value at the current step, before any per-target scale."""
        return self.schedule.value(min(self.last_step, self.total_steps - 1), self.total_steps)

    def current(self) -> List[float]:
        """The value of every target at the current step."""
        base = self.value()
        if self.scale is None:
            return [base] * len(self.targets)
        return [base * s for s in self.scale]

    def _apply(self) -> None:
        for target, value in zip(self.targets, self.current()):
            setattr(target, self.attribute, value)

    def step(self) -> None:
        """Advance by one step and write the new values."""
        self.last_step += 1
        self._apply()

    def state_dict(self) -> dict:
        return {"last_step": self.last_step}

    def load_state_dict(self, state: dict) -> None:
        self.last_step = int(state["last_step"])
        self._apply()


from .controllers import LossDrivenRate, compute_budget  # noqa: E402
