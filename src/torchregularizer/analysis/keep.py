"""Keep probabilities of a gated model: per connection, per layer, and their mean.

The mean keep probability is the *scale* of a gate.  Everything in the
scale-matched analysis starts from it, so it is defined here once:

``pooling="connections"`` (default)
    The mean over all gated connections of the model, ``sum(kappa) / N``.  This
    is the ``kappa_bar`` of the decomposition ``kappa = kappa_bar * 1 + delta``
    with ``sum(delta) = 0``.
``pooling="layers"``
    The mean of the layer means, in which a small layer counts as much as a
    large one.

For masks that are not Bernoulli the keep probability is the *equivalent* one,
``E[M]^2 / E[M^2]`` (see :func:`torchregularizer.core.base.equivalent_keep`).
It matches the relative variance of the noise and nothing else; a warning says
so whenever such a gate enters a scale-matched comparison.
"""
from __future__ import annotations

import fnmatch
import warnings
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from ..core.layers import MaskedLinear, masked_layers

__all__ = ["keep_probabilities", "mean_keep", "keep_statistics", "KeepStatistics", "LayerKeep",
           "select_layers", "gate_scalings", "gate_distributions"]

LayerSelector = Union[None, str, Sequence[str], Callable[[str, nn.Module], bool]]
BERNOULLI_LIKE = ("bernoulli", "none", "deterministic")


def select_layers(model: nn.Module, layers: LayerSelector = None, *, linear_only: bool = False
                  ) -> List[Tuple[str, nn.Module]]:
    """Masked layers of ``model`` chosen by name.

    ``layers`` is ``None`` (all), a glob pattern, a list of patterns or names,
    or a callable ``(name, layer) -> bool``.
    """
    chosen = []
    for name, layer in masked_layers(model):
        if linear_only and not isinstance(layer, MaskedLinear):
            continue
        if layers is None:
            ok = True
        elif callable(layers):
            ok = bool(layers(name, layer))
        else:
            patterns = [layers] if isinstance(layers, str) else list(layers)
            ok = any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)
        if ok:
            chosen.append((name, layer))
    return chosen


def gate_scalings(model: nn.Module, layers: LayerSelector = None) -> Dict[str, str]:
    """Scaling convention of the gate of every selected layer."""
    return {name: str(layer.mask.scaling) for name, layer in select_layers(model, layers)}


def gate_distributions(model: nn.Module, layers: LayerSelector = None) -> Dict[str, str]:
    """Law of the mask of every selected layer."""
    return {name: str(layer.mask.distribution) for name, layer in select_layers(model, layers)}


def _batches(data) -> Iterable:
    if isinstance(data, (tuple, list)) and len(data) >= 1 and isinstance(data[0], Tensor):
        return [data]
    return data


@torch.no_grad()
def keep_probabilities(model: nn.Module, layers: LayerSelector = None, *, data=None,
                       forward: Optional[Callable] = None) -> Dict[str, Tensor]:
    """Equivalent keep probability of every connection, one tensor per gated layer.

    For gates that adapt to the input (``input_dependent``), pass ``data`` (an
    iterable of batches, or one ``(inputs, ...)`` tuple): the keep probabilities
    are then averaged over that sample, weighted by batch size, with the model in
    evaluation mode.  Other gates are read off directly.
    """
    chosen = select_layers(model, layers)
    if not chosen:
        raise ValueError("the model has no gated layers; use torchregularizer.convert first")
    dependent = [(n, l) for n, l in chosen if l.mask.input_dependent]
    result: Dict[str, Tensor] = {}
    if dependent and data is not None:
        was_training = model.training
        model.eval()
        sums = {name: None for name, _ in dependent}
        total = 0
        try:
            device = next(model.parameters()).device
            for batch in _batches(data):
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                inputs = inputs.to(device)
                if forward is None:
                    model(inputs)
                else:
                    forward(model, inputs)
                size = int(inputs.shape[0])
                for name, layer in dependent:
                    keep = layer.keep_probability().double() * size
                    sums[name] = keep if sums[name] is None else sums[name] + keep
                total += size
        finally:
            model.train(was_training)
        if total == 0:
            raise ValueError("data is empty")
        for name, _ in dependent:
            result[name] = (sums[name] / total).to(torch.get_default_dtype())
    for name, layer in chosen:
        if name not in result:
            result[name] = layer.keep_probability()
    return {name: result[name] for name, _ in chosen}


def _pooled(keeps: Dict[str, Tensor], pooling: str) -> float:
    if pooling == "connections":
        total = sum(float(k.double().sum()) for k in keeps.values())
        count = sum(k.numel() for k in keeps.values())
        return total / count
    if pooling == "layers":
        means = [float(k.double().mean()) for k in keeps.values()]
        return sum(means) / len(means)
    raise ValueError("pooling must be 'connections' or 'layers'")


def mean_keep(model: nn.Module, layers: LayerSelector = None, *, pooling: str = "connections", data=None,
              forward: Optional[Callable] = None) -> float:
    """Mean keep probability of the gate of ``model`` (its scale ``kappa_bar``).

    See the module documentation for the two ways of pooling.  Read it at the
    end of training: for gates that depend on the weights, such as Targeted Dropout, or on learned parameters, the
    mean moves during training.
    """
    return _pooled(keep_probabilities(model, layers, data=data, forward=forward), pooling)


@dataclass
class LayerKeep:
    """Keep statistics of one gated layer."""

    name: str
    connections: int
    mean: float
    std: float
    minimum: float
    maximum: float
    below_half: float
    distribution: str
    scaling: str
    method: str

    def as_dict(self) -> dict:
        return dict(self.__dict__)


@dataclass
class KeepStatistics:
    """Keep statistics of a gated model: one row per layer and the pooled values."""

    layers: List[LayerKeep] = field(default_factory=list)
    mean: float = float("nan")
    mean_of_layers: float = float("nan")
    std: float = float("nan")
    connections: int = 0

    @property
    def uniform(self) -> bool:
        """``True`` if every connection has the same keep probability (no allocation)."""
        return self.std < 1e-12

    def __str__(self) -> str:
        width = max([len(row.name) for row in self.layers] + [len("pooled")])
        lines = [f"{'layer':<{width}}  {'method':<20}  {'connections':>11}  {'mean':>6}  {'std':>6}  "
                 f"{'min':>6}  {'max':>6}  {'<0.5':>6}"]
        for row in self.layers:
            lines.append(f"{row.name:<{width}}  {row.method:<20}  {row.connections:>11d}  {row.mean:>6.3f}  "
                         f"{row.std:>6.3f}  {row.minimum:>6.3f}  {row.maximum:>6.3f}  {row.below_half:>6.1%}")
        lines.append(f"{'pooled':<{width}}  {'':<20}  {self.connections:>11d}  {self.mean:>6.3f}  {self.std:>6.3f}")
        lines.append(f"mean of layer means: {self.mean_of_layers:.3f}")
        return "\n".join(lines)


def keep_statistics(model: nn.Module, layers: LayerSelector = None, *, data=None,
                    forward: Optional[Callable] = None) -> KeepStatistics:
    """Per-layer and pooled statistics of the keep probabilities of ``model``."""
    keeps = keep_probabilities(model, layers, data=data, forward=forward)
    lookup = dict(select_layers(model, layers))
    stats = KeepStatistics()
    for name, keep in keeps.items():
        k = keep.double()
        mask = lookup[name].mask
        card = getattr(mask, "info", None)
        stats.layers.append(LayerKeep(
            name=name, connections=k.numel(), mean=float(k.mean()), std=float(k.std(unbiased=False)),
            minimum=float(k.min()), maximum=float(k.max()), below_half=float((k < 0.5).double().mean()),
            distribution=str(mask.distribution), scaling=str(mask.scaling),
            method=card.title if card is not None else type(mask).__name__))
    flat = torch.cat([k.double().reshape(-1) for k in keeps.values()])
    stats.mean = float(flat.mean())
    stats.std = float(flat.std(unbiased=False))
    stats.connections = flat.numel()
    stats.mean_of_layers = _pooled(keeps, "layers")
    return stats


def warn_if_not_bernoulli(model: nn.Module, layers: LayerSelector = None, stacklevel: int = 3) -> None:
    """Warn when a gate with continuous noise enters a comparison by mean keep probability."""
    other = sorted({d for d in gate_distributions(model, layers).values() if d not in BERNOULLI_LIKE})
    if other:
        warnings.warn(
            f"the gate uses non-Bernoulli noise ({', '.join(other)}); its mean keep probability is the "
            "variance-equivalent one, so a uniform Bernoulli control matches the relative variance of the "
            "noise, not its law", stacklevel=stacklevel)
