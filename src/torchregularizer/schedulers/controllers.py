"""Rates that react to training, and the compute budget of a layer-dropout plan."""
from __future__ import annotations

import math
from typing import Iterable, List, Optional, Sequence, Union

from torch import nn

from ..core.base import MethodInfo
from ..core.registry import register

__all__ = ["LossDrivenRate", "compute_budget"]


def compute_budget(profile: Sequence[float], schedule=None, total_steps: int = 1) -> float:
    """Mean drop rate of a depth profile over layers and training steps.

    ``profile`` holds the rate of every layer; ``schedule`` (a
    :class:`~torchregularizer.schedulers.Schedule`) multiplies it at every
    step.  The result is the average over the steps of the mean over the
    layers, which Elhoushi et al. (ICML 2026, Eq. 8-9) read as the share of
    the non-embedding compute that layer dropout saves when dropped blocks are
    not evaluated.  A linearly increasing profile under a linearly decreasing
    time schedule gives a quarter of the maximal rate.
    """
    if not profile:
        raise ValueError("the profile is empty")
    if total_steps < 1:
        raise ValueError("total_steps must be at least 1")
    mean_rate = sum(float(rate) for rate in profile) / len(profile)
    if schedule is None:
        return mean_rate
    return mean_rate * sum(schedule.value(step, total_steps) for step in range(total_steps)) / total_steps


@register
class LossDrivenRate:
    """Set the dropout rate once per epoch from the change of the training loss (CDDR, Aykac et al., 2026).

    After every epoch call :meth:`step` with the mean training loss of that
    epoch.  With ``delta = previous_loss - loss`` clipped to ``[-clip, clip]``
    the rate of the next epoch is ``sigmoid(alpha * delta + beta)`` (the
    paper's Eq. 1 and 8), and it is written to the attribute ``p`` of the
    targets.  The first ``warmup`` epochs run without dropout (Algorithm 1 of
    the paper: four epochs).

    If an ``optimizer`` and ``gamma`` are given, the weight decay of every
    parameter group is set to ``lambda_0 * (1 + gamma * delta)`` (Eq. 2), where
    ``lambda_0`` is the value the group has when the controller is built; the
    result is not allowed below zero.

    Parameters
    ----------
    targets:
        A module or a list of modules with the attribute to drive.
    alpha, beta:
        Sensitivity and offset of the rate (0.7 and -0.5 in the paper).
    warmup:
        Number of epochs at rate zero.
    clip:
        Bound on the loss change (0.2).
    """

    info = MethodInfo(
        name="cddr", title="Conditional dropout with dynamic regularization (CDDR)", family="schedule",
        distribution="rate of a bernoulli mask, set from the change of the training loss",
        granularity="one rate for the dropout layers it drives, once per epoch",
        scaling="that of the layers it drives",
        source="Aykac, Aldin, Baha aldin, Scientific Reports 16, 23992 (2026) (Eq. 1, 2, 8, Algorithm 1)",
        status="paper",
        notes="With the paper's clip of 0.2, alpha = 0.7 and beta = -0.5 the rate can only take values between "
              "sigmoid(-0.64) = 0.345 and sigmoid(-0.36) = 0.411. The paper gives no value of gamma, so the "
              "weight-decay rule of Eq. 2 is applied only when gamma is passed, and its loss (Eq. 14) is "
              "written with the constant coefficient. Its abstract and its methods section disagree on "
              "whether the rate is fixed after the warm-up or updated every epoch; here it is updated at "
              "every call. Where the dropout layers sit in the networks is not stated.",
    )

    def __init__(self, targets: Union[nn.Module, Iterable[nn.Module]], alpha: float = 0.7, beta: float = -0.5, *,
                 warmup: int = 4, clip: Optional[float] = 0.2, attribute: str = "p", optimizer=None,
                 gamma: Optional[float] = None) -> None:
        self.targets = [targets] if isinstance(targets, nn.Module) else list(targets)
        if not self.targets:
            raise ValueError("no targets to drive")
        for target in self.targets:
            if not hasattr(target, attribute):
                raise AttributeError(f"{type(target).__name__} has no attribute {attribute!r}")
        if warmup < 0:
            raise ValueError("warmup must not be negative")
        if clip is not None and clip <= 0:
            raise ValueError("clip must be positive")
        if (gamma is None) != (optimizer is None):
            raise ValueError("give optimizer= and gamma= together, or neither")
        self.alpha, self.beta = float(alpha), float(beta)
        self.warmup, self.clip, self.attribute = int(warmup), clip, attribute
        self.optimizer, self.gamma = optimizer, gamma
        self.base_decay: List[float] = [] if optimizer is None else [float(group.get("weight_decay", 0.0))
                                                                     for group in optimizer.param_groups]
        self.epoch = 0
        self.previous_loss: Optional[float] = None
        self.delta = 0.0
        self.rate = 0.0 if self.warmup > 0 else self._rate(0.0)
        self._write()

    def _rate(self, delta: float) -> float:
        return 1.0 / (1.0 + math.exp(-(self.alpha * delta + self.beta)))

    def _write(self) -> None:
        for target in self.targets:
            setattr(target, self.attribute, self.rate)

    def step(self, epoch_loss: float) -> float:
        """Record the mean training loss of the epoch that just ended; returns the rate of the next epoch."""
        loss = float(epoch_loss)
        delta = 0.0 if self.previous_loss is None else self.previous_loss - loss
        if self.clip is not None:
            delta = max(-self.clip, min(self.clip, delta))
        self.previous_loss, self.delta = loss, delta
        self.epoch += 1
        self.rate = 0.0 if self.epoch < self.warmup else self._rate(delta)
        self._write()
        if self.optimizer is not None:
            for group, base in zip(self.optimizer.param_groups, self.base_decay):
                group["weight_decay"] = max(0.0, base * (1.0 + self.gamma * delta))
        return self.rate

    def state_dict(self) -> dict:
        return {"epoch": self.epoch, "previous_loss": self.previous_loss, "delta": self.delta, "rate": self.rate}

    def load_state_dict(self, state: dict) -> None:
        self.epoch = int(state["epoch"])
        self.previous_loss = state["previous_loss"]
        self.delta = float(state["delta"])
        self.rate = float(state["rate"])
        self._write()

    def __repr__(self) -> str:
        return f"LossDrivenRate(alpha={self.alpha:g}, beta={self.beta:g}, warmup={self.warmup}, rate={self.rate:.4g})"
