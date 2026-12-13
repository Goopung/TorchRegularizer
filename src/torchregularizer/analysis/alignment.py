"""Alignment of a learned gate with the optimal allocation.

Write the gate as ``kappa = kappa_bar * 1 + delta`` with ``sum(delta) = 0``.
In the curvature-weighted inner product ``<u, v>_a = sum(a * u * v)``,

    rho = <delta, delta*>_a / (|delta|_a * |delta*|_a)        alignment
    r   = |delta|_a / |delta*|_a                               relative size of the allocation

and the structure gain of the gate under the quadratic model is

    gain = (2 * rho * r - r^2) * room   <=   rho^2 * room .

So a gate gains from its allocation only if it is aligned with what the data
ask for (``rho > 0``), and the room caps what any gate can gain.  The alignment
has to be computed within one network, because the connections of two
separately trained networks do not correspond, and it is undefined for a gate
whose keep probability is the same for every connection.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional, Union

import torch
from torch import Tensor, nn

from ..core.layers import MaskedLinear
from .keep import LayerSelector, _pooled, keep_probabilities, select_layers, warn_if_not_bernoulli
from .room import Curvature, RoomEstimate, collect_curvature

__all__ = ["AlignmentEstimate", "allocation_alignment", "estimate_alignment"]

#: A gate counts as uniform when no keep probability differs from the mean by more than this fraction of it.
_UNIFORM = 1e-7


@dataclass
class AlignmentEstimate:
    """Alignment of a gate with the optimal allocation of one group of data.

    Attributes
    ----------
    rho:
        Curvature-weighted correlation of the allocation of the gate with the
        estimated optimal allocation.  Sampling noise in the optimal allocation
        pulls it towards zero, the more so the smaller the sample.
    rho_cross_fit:
        The same with the norm of the optimal allocation taken from the
        cross-fitted room, which removes that attenuation.  It is ``nan`` when
        the cross-fitted room is not positive and can exceed one by chance.
        (An addition of this library; the paper defines ``rho`` only.)
    ratio:
        Size of the allocation of the gate relative to the optimal one, ``r``.
    predicted_gain:
        Structure gain of the gate under the quadratic model,
        ``(2 rho r - r^2) * room``, in units of the loss.  It does not depend on
        how noisy the estimate of the optimal allocation is.
    bound:
        ``rho^2 * room``, the most that a gate with this direction of allocation
        can gain at any size; zero if ``rho <= 0``.
    room:
        The room estimated on the same network and data.
    keep:
        Mean keep probability of the gate.
    defined:
        ``False`` if the gate is uniform (all keep probabilities within a
        fraction ``1e-7`` of their mean), in which case ``rho`` is ``nan``.
    """

    rho: float
    rho_cross_fit: float
    ratio: float
    predicted_gain: float
    bound: float
    room: RoomEstimate
    keep: float
    defined: bool

    def as_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k != "room"}
        data["room"] = self.room.as_dict()
        return data

    def __str__(self) -> str:
        if not self.defined:
            return "alignment undefined: the gate has the same keep probability for every connection"
        cross = "undefined, the cross-fitted room is not positive" if math.isnan(self.rho_cross_fit) \
            else f"{self.rho_cross_fit:+.4f}"
        return "\n".join([
            f"alignment rho         {self.rho:+.4f}   (cross-fitted: {cross})",
            f"relative size r       {self.ratio:.4g}",
            f"predicted gain        {self.predicted_gain:+.6g}   (bound rho^2 * room: {self.bound:.6g})",
            f"room (cross-fitted)   {self.room.cross_fit:.6g},  plug-in {self.room.plug_in:.6g}",
            f"mean keep             {self.keep:.4g}",
        ])


def allocation_alignment(curvature: Curvature, delta: Union[Tensor, Mapping[str, Tensor]], *,
                         divisions: int = 20, seed: int = 0) -> AlignmentEstimate:
    """Alignment of the allocation ``delta`` with the optimal allocation stored in ``curvature``.

    ``delta`` is the deviation of the keep probabilities of the gate from their
    mean, as a flat vector in the order of ``curvature`` or as one tensor per
    layer.  The curvature must have been collected on the network that the gate
    has trained, with the gate replaced by the uniform gate of its mean;
    :func:`estimate_alignment` does all of this.
    """
    flat = curvature.flatten(delta) if isinstance(delta, Mapping) else \
        torch.as_tensor(delta).to(dtype=curvature.weight.dtype, device=curvature.weight.device).reshape(-1)
    if flat.numel() != curvature.num_connections:
        raise ValueError("delta does not have one entry per gated connection")
    for group in curvature._groups:
        total, scale = float(flat[group].sum()), float(flat[group].abs().sum())
        if abs(total) > 1e-6 * max(scale, 1e-12):
            warnings.warn("the allocation does not sum to zero; subtract the mean keep probability first",
                          stacklevel=2)
            break
    psi, a_raw = curvature.psi_a()
    a = curvature.damp(a_raw)
    star = curvature.optimal_allocation(clip=False)
    inner = float((a * flat * star).sum())
    norm_gate = float((a * flat.pow(2)).sum())
    norm_star = float((a * star.pow(2)).sum())
    room = curvature.room(divisions=divisions, seed=seed, held_out=False)
    tiny = 1e-300
    # a gate whose keep probabilities agree to rounding error is uniform: what is left of its allocation
    # is noise of the arithmetic, and a correlation of that noise would be reported as an alignment
    spread = float(flat.abs().max()) if flat.numel() else 0.0
    if spread <= _UNIFORM * max(abs(curvature.keep), 1e-12) or norm_gate <= tiny:
        return AlignmentEstimate(float("nan"), float("nan"), 0.0, 0.0, 0.0, room, curvature.keep, False)
    predicted = float((psi * flat).sum()) - norm_gate
    bound = inner * inner / norm_gate if inner > 0 else 0.0
    if norm_star <= tiny:
        rho, ratio = float("nan"), float("inf")
    else:
        rho, ratio = inner / math.sqrt(norm_gate * norm_star), math.sqrt(norm_gate / norm_star)
    if not math.isnan(room.cross_fit) and room.cross_fit > 0:
        rho_cross_fit = inner / math.sqrt(norm_gate * room.cross_fit)
    else:
        rho_cross_fit = float("nan")
    return AlignmentEstimate(rho, rho_cross_fit, ratio, predicted, bound, room, curvature.keep, True)


def estimate_alignment(model: nn.Module, data, loss_fn: Optional[Callable[[Tensor, Tensor], Tensor]] = None, *,
                       layers: LayerSelector = None, match: str = "mean_keep_rate",
                       divisions: int = 20, seed: int = 0,
                       forward: Optional[Callable] = None, **options) -> AlignmentEstimate:
    """Alignment of the learned gate of ``model`` with the optimal allocation of ``data``.

    ``model`` is the network that the gate has trained.  The function reads the
    keep probabilities of the gate, replaces the gate by the uniform gate of the
    same mean, gathers the gradient statistics on ``data`` (see
    :func:`~torchregularizer.analysis.collect_curvature`, whose options are
    accepted here) and compares the two allocations.

    The mean is taken over all gated connections (``match="mean_keep_rate"``)
    or within every layer (``match="per_layer"``), so that the allocation sums
    to zero as the decomposition ``kappa = kappa_bar * 1 + delta`` requires.

    For gates that adapt to the input, the keep probabilities are averaged over
    ``data`` first, so ``data`` must be iterable twice (a ``DataLoader`` is).

    The quadratic model is written for gates in the ``"expectation"`` scaling
    convention.  For gates with ``"inverted"`` scaling the uniform gate is the
    one of the same convention (inference with the weights as they are); this
    reading is a choice of the library.
    """
    if "keep" in options or "pooling" in options:
        raise TypeError("estimate_alignment reads the keep probabilities from the gate and pools them over "
                        "connections; do not pass keep or pooling")
    pooling = "connections"
    selected = select_layers(model, layers)
    names = [name for name, layer in selected if isinstance(layer, MaskedLinear)]
    if not names:
        raise ValueError("the model has no gated fully connected layers")
    chosen = set(names)

    def selector(name: str, layer: nn.Module) -> bool:
        return name in chosen

    warn_if_not_bernoulli(model, selector)
    dependent = any(layer.mask.input_dependent for name, layer in selected if name in chosen)
    kappa = keep_probabilities(model, selector, data=data if dependent else None, forward=forward)
    if match == "per_layer":
        reference = {name: float(kappa[name].double().mean()) for name in names}
    else:
        pooled = _pooled(kappa, pooling)
        reference = {name: pooled for name in names}
    curvature = collect_curvature(model, data, loss_fn, keep=reference, layers=selector, match=match,
                                  pooling=pooling, seed=seed, forward=forward, **options)
    delta: Dict[str, Tensor] = {name: kappa[name].double() - reference[name] for name in names}
    result = allocation_alignment(curvature, delta, divisions=divisions, seed=seed)
    if not result.defined:
        warnings.warn("the gate is uniform, so its alignment is undefined", stacklevel=2)
    return result
