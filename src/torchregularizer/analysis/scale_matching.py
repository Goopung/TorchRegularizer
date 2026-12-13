"""The scale-matched uniform control of a gate, and the budget-matched operating point.

An adaptive gate differs from uniform DropConnect in two ways at once: in *how
much* noise it injects (its mean keep probability, the scale) and in *where* it
puts the noise (the allocation).  A lower error does not show that the
allocation is responsible.  The control that separates the two is uniform
DropConnect retrained with its keep rate fixed to the mean keep probability
that the gate had at the end of training, all other settings unchanged.

Typical use::

    control = ScaleMatchedControl.from_model(trained_gated_model)
    uniform = control.build(make_model())      # same architecture, same initialisation
    ...train `uniform` exactly as the gated model was trained...

The control uses the scaling convention of the gate (see
:mod:`torchregularizer.core.mask_generator`).
"""
from __future__ import annotations

import warnings
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

from torch import nn

from ..core.layers import MaskedConv2d, convert
from ..core.mask_generator import FixedGate
from .keep import LayerSelector, _pooled, keep_probabilities, select_layers, warn_if_not_bernoulli

__all__ = ["ScaleMatchedControl", "budget_matched"]

_MATCH = ("mean_keep_rate", "per_layer")


class ScaleMatchedControl:
    """Uniform DropConnect at the mean keep probability of a gate.

    Parameters
    ----------
    keep:
        Mean keep probability of the gate (its scale).
    scaling:
        Scaling convention of the control; it should be that of the gate.
    per_layer:
        Mean keep probability of every gated layer, by layer name.  Needed for
        ``match="per_layer"`` and kept for reports otherwise.
    match:
        ``"mean_keep_rate"`` (default): one rate for all gated layers, the mean
        over all gated connections.  ``"per_layer"``: every layer gets its own
        mean, a stricter control that also removes the allocation *between*
        layers from the comparison.
    method:
        Name of the gate, for reports.

    Use :meth:`from_model` or :meth:`from_models` to read these from trained
    networks.
    """

    def __init__(self, keep: float, *, scaling: str = "expectation",
                 per_layer: Optional[Mapping[str, float]] = None, match: str = "mean_keep_rate",
                 method: str = "", conv: bool = False) -> None:
        if match not in _MATCH:
            raise ValueError(f"match must be one of {_MATCH}")
        if not 0.0 <= float(keep) <= 1.0:
            raise ValueError("keep must lie in [0, 1]")
        if scaling not in ("expectation", "inverted"):
            raise ValueError("scaling must be 'expectation' or 'inverted'")
        if match == "per_layer" and not per_layer:
            raise ValueError("match='per_layer' needs the per-layer keep probabilities")
        self.keep = float(keep)
        self.scaling = scaling
        self.per_layer: Dict[str, float] = {k: float(v) for k, v in (per_layer or {}).items()}
        self.match = match
        self.method = method
        self.conv = bool(conv)

    # ---------------------------------------------------------------- construction
    @classmethod
    def from_model(cls, model: nn.Module, *, match: str = "mean_keep_rate", layers: LayerSelector = None,
                   pooling: str = "connections", scaling: Optional[str] = None, data=None,
                   forward: Optional[Callable] = None) -> "ScaleMatchedControl":
        """Read the scale of the gate of a trained model."""
        return cls.from_models([model], match=match, layers=layers, pooling=pooling, scaling=scaling,
                               data=data, forward=forward)

    @classmethod
    def from_models(cls, models: Iterable[nn.Module], *, match: str = "mean_keep_rate",
                    layers: LayerSelector = None, pooling: str = "connections", scaling: Optional[str] = None,
                    data=None, forward: Optional[Callable] = None) -> "ScaleMatchedControl":
        """Read the scale of a gate from several trained models (seeds) and average it."""
        models = list(models)
        if not models:
            raise ValueError("no models given")
        pooled: List[float] = []
        per_layer_sum: Dict[str, float] = {}
        scalings = set()
        titles = set()
        conv = False
        for index, model in enumerate(models):
            if index == 0:
                warn_if_not_bernoulli(model, layers, stacklevel=4)
            keeps = keep_probabilities(model, layers, data=data, forward=forward)
            pooled.append(_pooled(keeps, pooling))
            if index and set(keeps) != set(per_layer_sum):
                raise ValueError("the models do not have the same gated layers")
            for name, keep in keeps.items():
                per_layer_sum[name] = per_layer_sum.get(name, 0.0) + float(keep.double().mean())
            for _, layer in select_layers(model, layers):
                scalings.add(str(layer.mask.scaling))
                card = getattr(layer.mask, "info", None)
                titles.add(card.title if card is not None else type(layer.mask).__name__)
                conv = conv or isinstance(layer, MaskedConv2d)
        if scaling is None:
            if len(scalings) != 1:
                raise ValueError(
                    f"the gated layers use different scaling conventions ({sorted(scalings)}); "
                    "pass scaling= to choose the one of the control")
            scaling = scalings.pop()
        if scaling not in ("expectation", "inverted"):
            raise ValueError(
                f"the gate uses the scaling {scaling!r}, which uniform DropConnect cannot mirror; "
                "pass scaling='expectation' or 'inverted'")
        per_layer = {name: total / len(models) for name, total in per_layer_sum.items()}
        return cls(sum(pooled) / len(pooled), scaling=scaling, per_layer=per_layer, match=match,
                   method=" / ".join(sorted(titles)), conv=conv)

    # ----------------------------------------------------------------------- use
    def rate(self, name: Optional[str] = None) -> float:
        """Keep rate of the control for the layer ``name``."""
        if self.match == "per_layer":
            if name not in self.per_layer:
                raise KeyError(f"no keep probability recorded for layer {name!r}")
            return self.per_layer[name]
        return self.keep

    def gate(self, name: Optional[str] = None) -> FixedGate:
        """A fresh uniform gate for the layer ``name``."""
        return FixedGate(self.rate(name), scaling=self.scaling)

    def build(self, model: nn.Module, *, include: LayerSelector = None, exclude: LayerSelector = None
              ) -> nn.Module:
        """Gate ``model`` with the control and return it (the model is modified in place).

        By default the layers that were gated in the source model are gated, by
        name; ``include`` and ``exclude`` override this (see
        :func:`torchregularizer.convert`).  The weights of ``model`` are not
        changed: give it the initialisation the gated run started from and train
        it with the settings of that run.
        """
        types: Tuple[type, ...] = (nn.Linear, nn.Conv2d) if self.conv else (nn.Linear,)
        if include is None and self.per_layer:
            names = set(self.per_layer)
            present = {name for name, module in model.named_modules()
                       if name in names and isinstance(module, types)}
            missing = sorted(names - present)
            if missing:
                raise ValueError(
                    f"gated layers of the source model that this model does not have (by name and type): {missing}")
            include = lambda name, layer: name in names  # noqa: E731
        return convert(model, lambda name, layer: self.gate(name), include=include, exclude=exclude, types=types)

    def __repr__(self) -> str:
        text = f"ScaleMatchedControl(keep={self.keep:.4f}, scaling={self.scaling!r}, match={self.match!r}"
        if self.method:
            text += f", method={self.method!r}"
        return text + ")"


def budget_matched(candidates: Union[Mapping[float, float], Sequence[Tuple[float, float]]], target: float,
                   *, tolerance: float = 0.0) -> float:
    """The budget-matched threshold: the smallest ``tau`` whose gate injects at least as much noise as the target.

    ``candidates`` maps every threshold of the search grid to the mean keep
    probability that the gate had *after training* with it.  ``target`` is the
    keep rate of uniform DropConnect selected on validation data.  The rule
    returns the smallest threshold whose mean keep probability does not exceed
    the target, so that the gate is tested at, or just below, the tuned uniform
    rate and is not tuned for accuracy.

    Raises ``ValueError`` if no threshold of the grid qualifies.
    """
    pairs = sorted(candidates.items()) if isinstance(candidates, Mapping) else sorted(candidates)
    if not pairs:
        raise ValueError("no candidates given")
    keeps = [k for _, k in pairs]
    if any(b > a + 1e-9 for a, b in zip(keeps, keeps[1:])):
        warnings.warn("the mean keep probability does not decrease with the threshold over the whole grid; "
                      "check the runs", stacklevel=2)
    for tau, keep in pairs:
        if keep <= target + tolerance:
            return float(tau)
    raise ValueError(
        f"no threshold of the grid has a mean keep probability at or below {target:g} "
        f"(lowest: {min(keeps):g}); extend the grid upwards")
