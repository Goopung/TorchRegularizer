"""The structural room of a data set, estimated from one pass of per-sample gradients.

Take a network trained with *uniform* DropConnect at keep rate ``kappa_bar`` and
a held-out sample of a group of data.  Write the loss of the group as a function
of the gate, ``L(kappa)``, with the weights fixed.  Around the uniform gate, to
second order,

    L(kappa_bar * 1 + delta)  ~  L(kappa_bar * 1) - sum(psi * delta) + sum(a * delta^2)

    psi_ij = - w_ij * dL / dw~_ij                 marginal value of keeping connection (i, j) more often
    a_ij   = 0.5 * w_ij^2 * F_ij                  curvature, F the diagonal of the empirical Fisher matrix
    F_ij   = mean_n (dl_n / dw~_ij)^2             from per-sample gradients

where ``w~ = kappa * w`` is the weight the layer uses at inference.  Minimising
over allocations with ``sum(delta) = 0`` gives

    delta*_ij = (psi_ij - psi_bar) / (2 * a_ij),      psi_bar = sum(psi / a) / sum(1 / a)
    room      = 1/4 * sum((psi_ij - psi_bar)^2 / a_ij)

The room is the loss that the best gate of the same mean keep rate would
recover on that group.  It is a property of the data and the trained network,
not of any gate: it is zero when keeping any connection more often would help
equally, and large when the data single out connections to keep and to drop.

This module implements the estimator with these safeguards: damping of
negligible curvature, a feasible allocation
that stays in ``[0, 1]``, cross-fitting against the upward bias of sampling
noise, and normalisation by the held-out loss.  It covers fully connected
layers (``MaskedLinear``), including layers that act on token sequences.

Four numbers come out, and they bracket the truth (in expectation):

    held_out  <=  room  <=  plug_in        and        feasible  <=  plug_in

``cross_fit`` estimates the room itself without the bias of sampling noise;
``plug_in`` is biased upwards by that noise; ``held_out`` is what the feasible
allocation estimated on one half of the sample gains on the other half, which is
what an oracle gate built from this sample can be expected to recover.  When the
three are far apart, the sample is too small for the number of gated connections.
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from itertools import combinations
from typing import Any, Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.layers import MaskedLinear, fixed_gate
from .keep import LayerSelector, _pooled, keep_probabilities, select_layers

__all__ = ["Curvature", "RoomEstimate", "collect_curvature", "estimate_room", "per_example_cross_entropy"]

_MATCH = ("mean_keep_rate", "per_layer")


def per_example_cross_entropy(outputs: Tensor, targets: Tensor) -> Tensor:
    """Cross-entropy of every example, the default loss of the analysis tools."""
    return F.cross_entropy(outputs, targets, reduction="none")


def _mean_std(values: List[float]) -> Tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, float("nan")
    return mean, math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))


# ------------------------------------------------------------------------------ results
@dataclass
class RoomEstimate:
    """Estimates of the structural room of one group of data, in units of the loss.

    Attributes
    ----------
    cross_fit:
        The cross-fitted room, the estimate to report.  Sampling noise does not
        inflate it; it can be negative for a group without room.  ``nan`` when
        the sample was not divided into blocks.
    cross_fit_std:
        Standard deviation of the cross-fitted room over the random divisions
        (the spread of the estimator over divisions, not a standard error).
    plug_in:
        The room from all samples at once.  Biased upwards by the sampling noise
        of the gradients, the more so the smaller the sample.
    feasible:
        Gain, under the quadratic model, of the best allocation whose keep
        probabilities stay in ``[0, 1]``, computed from all samples.  It never
        exceeds ``plug_in``.
    held_out:
        Gain that the feasible allocation estimated on one half of the sample
        achieves on the other half, averaged over both directions and all
        divisions.  A conservative number: it is what the oracle gate built
        from this sample can be expected to recover under the quadratic model.
    held_out_std:
        Standard deviation of ``held_out`` over the divisions.
    loss:
        Held-out loss of the network with the uniform gate.
    per_layer:
        Contribution of every gated layer to ``cross_fit`` (to ``plug_in`` when
        there is no cross-fitted estimate).
    keep:
        Mean keep probability of the uniform gate.
    """

    cross_fit: float
    cross_fit_std: float
    plug_in: float
    feasible: float
    held_out: float
    held_out_std: float
    loss: float
    per_layer: Dict[str, float]
    keep: float
    num_samples: int
    num_connections: int
    blocks: int
    divisions: int
    curvature: Optional["Curvature"] = field(default=None, repr=False, compare=False)

    @property
    def value(self) -> float:
        """The cross-fitted room if available, else the plug-in room."""
        return self.plug_in if math.isnan(self.cross_fit) else self.cross_fit

    @property
    def normalized(self) -> float:
        """The room as a fraction of the held-out loss."""
        return self.value / self.loss if self.loss > 0 else float("nan")

    @property
    def percent(self) -> float:
        """The room in percent of the held-out loss, the form in which it is reported."""
        return 100.0 * self.normalized

    @property
    def extrapolated(self) -> bool:
        """``True`` if the estimate exceeds the loss it is supposed to be a part of.

        A loss cannot fall by more than itself, so such a value shows that the
        quadratic model is used far from where it was fitted (small samples,
        confident networks with little curvature).  The number still orders
        data sets by how unevenly their evidence is spread, but it is not a
        loss that a gate can recover; ``feasible`` and ``held_out`` are the
        conservative readings, and retraining with the oracle gate is the test.
        """
        return self.loss > 0 and self.value > self.loss

    def as_dict(self) -> dict:
        data = {k: v for k, v in self.__dict__.items() if k != "curvature"}
        data.update(value=self.value, normalized=self.normalized, percent=self.percent,
                    extrapolated=self.extrapolated)
        return data

    def __str__(self) -> str:
        lines = [
            f"structural room       {self.value:.6g}  ({self.percent:.3g}% of the held-out loss {self.loss:.6g})",
            f"  cross-fitted        {self.cross_fit:.6g}  (std over {self.divisions} divisions: "
            f"{self.cross_fit_std:.2g})",
            f"  plug-in             {self.plug_in:.6g}",
            f"  feasible in [0, 1]  {self.feasible:.6g}",
            f"  held out            {self.held_out:.6g}  (std over divisions: {self.held_out_std:.2g})",
            f"  samples {self.num_samples}, gated connections {self.num_connections}, "
            f"mean keep {self.keep:.4g}",
        ]
        if self.extrapolated:
            lines.append("  note: the estimate is larger than the loss itself, so the quadratic model is being "
                         "extrapolated;\n        read it as an ordering of data sets, and check it with the "
                         "oracle gate")
        return "\n".join(lines)


# ---------------------------------------------------------------------------- statistics
class Curvature:
    """Gradient statistics of a held-out loss with respect to the gate of a network.

    Built by :func:`collect_curvature`.  All gated connections are stored in one
    flat vector, layer after layer; :meth:`split` turns such a vector back into
    one tensor per layer.

    The object holds, for each of ``blocks`` disjoint blocks of the sample, the
    sum of the per-sample gradients and the sum of their squares, which is all
    that the room, the optimal allocation and the alignment need.  It can be
    stored with ``torch.save(curvature.state_dict(), path)`` and restored with
    :meth:`from_state_dict`.
    """

    def __init__(self, names: List[str], shapes: List[Tuple[int, ...]], weight: Tensor, grad_sum: Tensor,
                 sq_sum: Tensor, counts: Tensor, loss_sum: Tensor, reference: List[float], match: str,
                 damping: float) -> None:
        if match not in _MATCH:
            raise ValueError(f"match must be one of {_MATCH}")
        self.names = list(names)
        self.shapes = [tuple(int(v) for v in s) for s in shapes]
        self.weight = weight
        self.grad_sum = grad_sum
        self.sq_sum = sq_sum
        self.counts = counts
        self.loss_sum = loss_sum
        self.reference = [float(r) for r in reference]
        self.match = match
        self.damping = float(damping)
        self.slices: List[slice] = []
        start = 0
        for shape in self.shapes:
            size = int(math.prod(shape))
            self.slices.append(slice(start, start + size))
            start += size
        if start != weight.numel():
            raise ValueError("the shapes do not add up to the number of stored connections")

    # ------------------------------------------------------------------ persistence
    def state_dict(self) -> Dict[str, Any]:
        """Everything needed to rebuild the object, for ``torch.save``."""
        return {"names": self.names, "shapes": self.shapes, "weight": self.weight, "grad_sum": self.grad_sum,
                "sq_sum": self.sq_sum, "counts": self.counts, "loss_sum": self.loss_sum,
                "reference": self.reference, "match": self.match, "damping": self.damping}

    @classmethod
    def from_state_dict(cls, state: Mapping[str, Any]) -> "Curvature":
        return cls(**dict(state))

    # ------------------------------------------------------------------ description
    @property
    def num_connections(self) -> int:
        return int(self.weight.numel())

    @property
    def num_samples(self) -> int:
        return int(round(float(self.counts.sum())))

    @property
    def blocks(self) -> int:
        return int(self.counts.numel())

    @property
    def loss(self) -> float:
        """Held-out loss of the network with the uniform gate."""
        return float(self.loss_sum.sum() / self.counts.sum())

    @property
    def keep(self) -> float:
        """Mean keep probability of the uniform gate, over all gated connections."""
        sizes = [s.stop - s.start for s in self.slices]
        return sum(r * n for r, n in zip(self.reference, sizes)) / sum(sizes)

    def split(self, flat: Tensor, dtype: Optional[torch.dtype] = None) -> Dict[str, Tensor]:
        """Turn a flat vector over all gated connections into one tensor per layer."""
        out = {}
        for name, shape, part in zip(self.names, self.shapes, self.slices):
            value = flat[part].reshape(shape)
            out[name] = value if dtype is None else value.to(dtype)
        return out

    def flatten(self, per_layer: Mapping[str, Tensor]) -> Tensor:
        """Inverse of :meth:`split`."""
        missing = [n for n in self.names if n not in per_layer]
        if missing:
            raise KeyError(f"no values for the layers {missing}")
        parts = []
        for name, shape in zip(self.names, self.shapes):
            value = torch.as_tensor(per_layer[name]).to(dtype=self.weight.dtype, device=self.weight.device)
            parts.append(value.expand(shape).reshape(-1))
        return torch.cat(parts)

    def _expand(self, per_layer_values: Sequence[float]) -> Tensor:
        out = torch.empty_like(self.weight)
        for value, part in zip(per_layer_values, self.slices):
            out[part] = value
        return out

    @property
    def _groups(self) -> List[slice]:
        """Sets of connections over which an allocation has to sum to zero."""
        if self.match == "per_layer":
            return self.slices
        return [slice(0, self.num_connections)]

    # ----------------------------------------------------------------- psi and a
    def psi_a(self, blocks: Optional[Sequence[int]] = None) -> Tuple[Tensor, Tensor]:
        """Marginal keep values ``psi`` and curvatures ``a`` (undamped) from the given blocks (default: all)."""
        if blocks is None:
            count = self.counts.sum()
            grad, square = self.grad_sum.sum(dim=0), self.sq_sum.sum(dim=0)
        else:
            index = torch.as_tensor(list(blocks), dtype=torch.long, device=self.counts.device)
            count = self.counts[index].sum()
            grad, square = self.grad_sum[index].sum(dim=0), self.sq_sum[index].sum(dim=0)
        if float(count) <= 0:
            raise ValueError("no samples in the selected blocks")
        psi = -self.weight * grad / count
        a = 0.5 * self.weight.pow(2) * square / count
        return psi, a

    def damp(self, a: Tensor) -> Tensor:
        """Add ``damping`` times the layer mean of the curvature to every curvature."""
        if self.damping <= 0:
            return a
        out = a.clone()
        for part in self.slices:
            out[part] += self.damping * a[part].mean()
        return out

    def _centre(self, psi: Tensor, a: Tensor) -> Tensor:
        """The curvature-weighted mean ``psi_bar`` of every zero-sum group, as a flat vector."""
        out = torch.empty_like(psi)
        for group in self._groups:
            p, c = psi[group], a[group]
            if bool((c <= 0).any()):
                # connections without curvature absorb any change of the budget for free
                out[group] = 0.0
            else:
                out[group] = (p / c).sum() / (1.0 / c).sum()
        return out

    @staticmethod
    def _ratio(numerator: Tensor, a: Tensor) -> Tensor:
        return torch.where(a > 0, numerator / a.clamp_min(torch.finfo(a.dtype).tiny), torch.zeros_like(a))

    # ---------------------------------------------------------------- allocations
    def _allocate(self, psi: Tensor, a: Tensor, clip: bool) -> Tensor:
        """Optimal allocation for given ``psi`` and (damped) ``a``."""
        if not clip:
            return 0.5 * self._ratio(psi - self._centre(psi, a), a)
        delta = torch.empty_like(psi)
        lower = self._expand([-r for r in self.reference])
        upper = lower + 1.0
        for group in self._groups:
            delta[group] = _box_allocation(psi[group], a[group], lower[group], upper[group])
        return delta

    def optimal_allocation(self, clip: bool = True, blocks: Optional[Sequence[int]] = None) -> Tensor:
        """The estimated optimal allocation ``delta*`` as a flat vector.

        With ``clip=True`` (default) it is the best allocation whose keep
        probabilities stay in ``[0, 1]``: the exact solution of the quadratic
        problem with the box constraint, which is what clipping and re-centring
        converge to.  With ``clip=False`` it is ``(psi - psi_bar) / (2 a)``.
        """
        psi, a = self.psi_a(blocks)
        return self._allocate(psi, self.damp(a), clip)

    def oracle_gate(self, clip: bool = True, dtype: Optional[torch.dtype] = None) -> Dict[str, Tensor]:
        """Keep probabilities of the oracle gate ``kappa_bar * 1 + delta*``, one tensor per layer.

        Retraining with this gate from the same initialisation is the oracle
        check of the estimate::

            gate = curvature.oracle_gate()
            convert(model, lambda name, layer: FixedGate(gate[name]) if name in gate else None)
        """
        kappa = self._expand(self.reference) + self.optimal_allocation(clip=clip)
        if clip:
            kappa = kappa.clamp(0.0, 1.0)
        return self.split(kappa, dtype or torch.get_default_dtype())

    @staticmethod
    def _gain(psi: Tensor, a: Tensor, delta: Tensor) -> float:
        return float((psi * delta).sum() - (a * delta.pow(2)).sum())

    def quadratic_gain(self, delta: Tensor, blocks: Optional[Sequence[int]] = None) -> float:
        """Loss recovered by the allocation ``delta`` under the quadratic model: ``sum(psi d) - sum(a d^2)``."""
        psi, a = self.psi_a(blocks)
        return self._gain(psi, self.damp(a), delta)

    def layer_sensitivity(self) -> Dict[str, float]:
        """Derivative of the held-out loss with respect to the keep rate of each layer.

        A negative value means that keeping more of that layer would lower the
        loss.  It is ``- sum(psi)`` over the connections of the layer.
        """
        psi, _ = self.psi_a()
        return {name: float(-psi[part].sum()) for name, part in zip(self.names, self.slices)}

    # ----------------------------------------------------------------------- room
    def _room_terms(self, psi1: Tensor, psi2: Tensor, a: Tensor) -> Tensor:
        return 0.25 * self._ratio((psi1 - self._centre(psi1, a)) * (psi2 - self._centre(psi2, a)), a)

    def divisions(self, number: int = 20, seed: int = 0) -> List[Tuple[List[int], List[int]]]:
        """Random divisions of the blocks into two halves of equal size.

        All distinct divisions are returned when there are at most ``number`` of them.
        """
        usable = [b for b in range(self.blocks) if float(self.counts[b]) > 0]
        if len(usable) < 2 or number <= 0:
            return []
        if len(usable) % 2:
            usable = usable[:-1]
        half = len(usable) // 2
        total = math.comb(len(usable), half) // 2
        first, rest = usable[0], usable[1:]
        if total <= number:
            chosen = [[first] + list(c) for c in combinations(rest, half - 1)]
        else:
            generator = torch.Generator().manual_seed(int(seed))
            seen, chosen = set(), []
            while len(chosen) < number:
                order = torch.randperm(len(rest), generator=generator)[: half - 1].tolist()
                picked = tuple(sorted(rest[i] for i in order))
                if picked not in seen:
                    seen.add(picked)
                    chosen.append([first] + list(picked))
        return [(sorted(one), sorted(set(usable) - set(one))) for one in chosen]

    def room(self, divisions: int = 20, seed: int = 0, held_out: bool = True) -> RoomEstimate:
        """Estimate the structural room (see :class:`RoomEstimate`).

        ``held_out=False`` skips the held-out gain, which needs two constrained
        allocations per division and is the costly part for very large layers.
        """
        psi, a_raw = self.psi_a()
        a = self.damp(a_raw)
        plug_terms = self._room_terms(psi, psi, a)
        plug_in = float(plug_terms.sum())
        feasible = self._gain(psi, a, self._allocate(psi, a, clip=True))

        splits = self.divisions(divisions, seed)
        values: List[float] = []
        held: List[float] = []
        layer_sum = torch.zeros(len(self.names), dtype=self.weight.dtype, device=self.weight.device)
        for one, two in splits:
            psi1, a1 = self.psi_a(one)
            psi2, a2 = self.psi_a(two)
            terms = self._room_terms(psi1, psi2, self.damp(0.5 * (a1 + a2)))
            values.append(float(terms.sum()))
            layer_sum += torch.stack([terms[part].sum() for part in self.slices])
            if held_out:
                a1, a2 = self.damp(a1), self.damp(a2)
                forth = self._gain(psi2, a2, self._allocate(psi1, a1, clip=True))
                back = self._gain(psi1, a1, self._allocate(psi2, a2, clip=True))
                held.append(0.5 * (forth + back))
        cross_fit, spread = _mean_std(values)
        held_mean, held_spread = _mean_std(held)
        if values:
            per_layer = {n: float(v) / len(values) for n, v in zip(self.names, layer_sum)}
        else:
            per_layer = {n: float(plug_terms[part].sum()) for n, part in zip(self.names, self.slices)}
        return RoomEstimate(
            cross_fit=cross_fit, cross_fit_std=spread, plug_in=plug_in, feasible=feasible,
            held_out=held_mean, held_out_std=held_spread, loss=self.loss, per_layer=per_layer, keep=self.keep,
            num_samples=self.num_samples, num_connections=self.num_connections, blocks=self.blocks,
            divisions=len(values), curvature=self)

    def alignment(self, delta: Union[Tensor, Mapping[str, Tensor]], *, divisions: int = 20, seed: int = 0):
        """Alignment of the allocation ``delta`` with the optimal allocation.

        See :func:`torchregularizer.analysis.allocation_alignment`.
        """
        from .alignment import allocation_alignment

        return allocation_alignment(self, delta, divisions=divisions, seed=seed)

    def __repr__(self) -> str:
        return (f"Curvature(layers={len(self.names)}, connections={self.num_connections}, "
                f"samples={self.num_samples}, blocks={self.blocks}, keep={self.keep:.4g}, match={self.match!r})")


def _box_allocation(psi: Tensor, a: Tensor, lower: Tensor, upper: Tensor, iterations: int = 200) -> Tensor:
    """Maximise ``sum(psi d) - sum(a d^2)`` subject to ``sum(d) = 0`` and ``lower <= d <= upper``.

    The solution is ``d(nu) = clip((psi - nu) / (2 a), lower, upper)`` for the
    multiplier ``nu`` at which the sum vanishes.  The sum is piecewise linear
    and decreasing in ``nu``; a Newton iteration that falls back to bisection
    whenever it would leave the bracket finds the root in a few passes.

    A connection without curvature has no gradient either, so it gains nothing
    and costs nothing: it takes up budget for free.  Such connections are given
    a vanishing curvature, which is the limit that the problem is defined by.
    """
    positive = a > 0
    if not bool(positive.all()):
        if not bool(positive.any()):
            return torch.zeros_like(psi)
        a = torch.where(positive, a, a[positive].mean() * 1e-12)
    half_inverse = 0.5 / a.clamp_min(torch.finfo(a.dtype).tiny)
    low = float((psi - (upper / half_inverse)).min())       # every coordinate at its upper bound: sum >= 0
    high = float((psi - (lower / half_inverse)).max())      # every coordinate at its lower bound: sum <= 0
    tolerance = 1e-13 * max(1.0, float((upper - lower).sum()))
    # the unconstrained optimum is the exact answer when no bound is active
    nu = float((psi * half_inverse).sum() / half_inverse.sum())
    nu = min(max(nu, low), high)
    for _ in range(iterations):
        raw = (psi - nu) * half_inverse
        free = (raw > lower) & (raw < upper)
        total = float(torch.minimum(torch.maximum(raw, lower), upper).sum())
        if abs(total) <= tolerance:
            break
        if total > 0:
            low = nu
        else:
            high = nu
        slope = float((half_inverse * free).sum())
        candidate = nu + total / slope if slope > 0 else float("nan")
        if not low < candidate < high:
            candidate = 0.5 * (low + high)
        if candidate == nu or not low < candidate < high:
            break
        nu = candidate
    raw = (psi - nu) * half_inverse
    delta = torch.minimum(torch.maximum(raw, lower), upper)
    # remove what is left of the sum on the coordinates that are strictly inside the box
    free = (delta > lower) & (delta < upper)
    if bool(free.any()):
        shifted = delta - free.to(delta.dtype) * (delta.sum() / free.sum())
        delta = torch.minimum(torch.maximum(shifted, lower), upper)
    return delta


# ---------------------------------------------------------------------------- collection
class _Blocks:
    """Assign samples to blocks at random, balanced, and keep the samples of a group together."""

    def __init__(self, blocks: int, seed: int, groups) -> None:
        self.blocks = int(blocks)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.groups = groups
        self.group_block: Dict[Hashable, int] = {}
        self.queue: List[int] = []
        self.seen = 0

    def _next(self) -> int:
        if not self.queue:
            self.queue = torch.randperm(self.blocks, generator=self.generator).tolist()
        return self.queue.pop()

    def assign(self, size: int, batch) -> Tensor:
        if self.groups is None:
            ids = [self._next() for _ in range(size)]
        else:
            if callable(self.groups):
                labels = list(self.groups(batch))[:size]
            else:
                labels = list(self.groups[self.seen: self.seen + size])
            if len(labels) != size:
                raise ValueError(f"expected {size} group labels for this batch, got {len(labels)}")
            ids = []
            for label in labels:
                label = label.item() if isinstance(label, Tensor) else label
                if label not in self.group_block:
                    self.group_block[label] = self._next()
                ids.append(self.group_block[label])
        self.seen += size
        return torch.tensor(ids, dtype=torch.long)


def _as_batches(data) -> Iterable:
    if isinstance(data, (tuple, list)) and len(data) >= 2 and isinstance(data[0], Tensor):
        return [data]
    return data


def _to_device(value, device):
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_to_device(item, device) for item in value)
    return value


def _make_probe(store: List[Tuple[Tensor, Tensor]]) -> Callable[[Tensor, Tensor], Tensor]:
    def probe(x: Tensor, z: Tensor) -> Tensor:
        if not z.requires_grad:
            # a frozen layer fed by frozen layers: make its output a leaf we can differentiate to
            z.requires_grad_(True)
        # the input is copied and the network continues with a copy of the output, so that in-place
        # operations further on (nn.ReLU(inplace=True)) cannot change what was recorded
        store.append((x.detach().clone(), z))
        return z.clone()

    return probe


def _reference_keeps(model: nn.Module, chosen, keep, match: str, pooling: str) -> List[float]:
    names = [name for name, _ in chosen]
    if isinstance(keep, Mapping):
        missing = [n for n in names if n not in keep]
        if missing:
            raise KeyError(f"keep has no entry for the layers {missing}")
        return [float(keep[n]) for n in names]
    if keep is not None:
        return [float(keep)] * len(names)
    wanted = set(names)
    keeps = keep_probabilities(model, lambda name, layer: name in wanted)
    if match == "per_layer":
        return [float(keeps[n].double().mean()) for n in names]
    return [_pooled(keeps, pooling)] * len(names)


def collect_curvature(model: nn.Module, data, loss_fn: Optional[Callable[[Tensor, Tensor], Tensor]] = None, *,
                      keep: Union[None, float, Mapping[str, float]] = None, layers: LayerSelector = None,
                      match: str = "mean_keep_rate", pooling: str = "connections", blocks: int = 8,
                      seed: int = 0, groups=None, max_samples: Optional[int] = None,
                      forward: Optional[Callable] = None, damping: float = 1e-3,
                      dtype: Optional[torch.dtype] = None, storage_device=None,
                      max_elements: int = 1 << 26) -> Curvature:
    """One pass over held-out data that gathers what the room and the alignment need.

    Parameters
    ----------
    model:
        A network whose fully connected layers are gated (see
        :func:`torchregularizer.convert`).  It is evaluated in evaluation mode
        with every gate replaced by the uniform gate of its mean keep rate; its
        parameters and its mode are left as they were.
    data:
        An iterable of batches ``(inputs, targets, ...)``, for example a
        ``DataLoader``, or one such tuple of tensors.  The first axis of every
        tensor is the example.
    loss_fn:
        ``loss_fn(outputs, targets)`` returning one loss per example (extra
        axes are averaged).  Defaults to the cross-entropy.
    keep:
        Mean keep rate of the uniform gate: ``None`` reads it from the gates of
        the model, a number sets it for all layers, a mapping per layer.
    layers:
        Which gated layers to analyse (default: all fully connected ones).
    match:
        ``"mean_keep_rate"``: one uniform rate for all layers, and allocations
        that sum to zero over all gated connections.  ``"per_layer"``: every
        layer keeps its own mean rate and allocations sum to zero within each
        layer.
    pooling:
        How the mean keep rate is pooled when it is read from the model, see
        :func:`~torchregularizer.analysis.mean_keep`.
    blocks:
        Number of disjoint blocks into which the sample is divided for
        cross-fitting.  The memory needed is ``2 * blocks`` numbers per gated
        connection.  With 8 blocks there are 35 distinct divisions into halves.
    seed:
        Seed of the assignment of examples to blocks.
    groups:
        Labels that keep related examples in one block, for instance the image
        that a crop was cut from: a sequence with one label per example in the
        order of iteration, or a callable ``batch -> labels``.
    max_samples:
        Stop after this many examples.
    forward:
        ``forward(model, inputs) -> outputs`` for models that are not called as
        ``model(inputs)``.
    damping:
        Fraction of the layer mean of the curvature added to every curvature.
    dtype, storage_device:
        Precision and device of the stored sums (default: double precision on
        the device of the model).
    max_elements:
        Bound on the size of the per-sample gradient tensors built for layers
        that act on sequences.

    Notes
    -----
    The per-sample gradients are exact for networks whose examples do not
    interact in evaluation mode, which includes batch normalisation with running
    statistics.  The activations of the gated layers are copied during the pass.
    """
    if match not in _MATCH:
        raise ValueError(f"match must be one of {_MATCH}")
    if blocks < 1:
        raise ValueError("blocks must be at least 1")
    selected = select_layers(model, layers)
    chosen = [(name, layer) for name, layer in selected if isinstance(layer, MaskedLinear)]
    skipped = [name for name, layer in selected if not isinstance(layer, MaskedLinear)]
    if skipped:
        warnings.warn("the room is estimated on fully connected layers only; skipped: " + ", ".join(skipped),
                      stacklevel=2)
    if not chosen:
        raise ValueError("the model has no gated fully connected layers; use torchregularizer.convert first")
    loss_fn = per_example_cross_entropy if loss_fn is None else loss_fn

    reference = _reference_keeps(model, chosen, keep, match, pooling)
    if any(not 0.0 < r <= 1.0 for r in reference):
        raise ValueError("the mean keep rate of every analysed layer must lie in (0, 1]")

    first = chosen[0][1].weight
    device = first.device if storage_device is None else torch.device(storage_device)
    if dtype is None:
        dtype = torch.float32 if device.type == "mps" else torch.float64

    names = [name for name, _ in chosen]
    shapes = [tuple(layer.weight.shape) for _, layer in chosen]
    multipliers = {name: layer.reference_scale(ref).detach() for (name, layer), ref in zip(chosen, reference)}
    with torch.no_grad():
        raw = torch.cat([
            (layer.weight * multipliers[name] / ref).reshape(-1).to(device=device, dtype=dtype)
            for (name, layer), ref in zip(chosen, reference)])
    total = raw.numel()
    grad_sum = torch.zeros((blocks, total), dtype=dtype, device=device)
    sq_sum = torch.zeros((blocks, total), dtype=dtype, device=device)
    counts = torch.zeros(blocks, dtype=dtype, device=device)
    loss_sum = torch.zeros(blocks, dtype=dtype, device=device)
    offsets, start = {}, 0
    for name, shape in zip(names, shapes):
        size = int(math.prod(shape))
        offsets[name] = slice(start, start + size)
        start += size

    assigner = _Blocks(blocks, seed, groups)
    records: Dict[str, List[Tuple[Tensor, Tensor]]] = {name: [] for name in names}
    was_training = model.training
    model.eval()
    seen = 0
    try:
        for name, layer in chosen:
            layer._probe = _make_probe(records[name])
        with fixed_gate(model, multipliers):
            for batch in _as_batches(data):
                if not isinstance(batch, (tuple, list)) or len(batch) < 2:
                    raise TypeError("every batch must be a tuple (inputs, targets, ...)")
                if max_samples is not None and seen >= max_samples:
                    break
                inputs, targets = _to_device(batch[0], first.device), _to_device(batch[1], first.device)
                for name in names:
                    records[name].clear()
                with torch.enable_grad():
                    outputs = model(inputs) if forward is None else forward(model, inputs)
                    losses = loss_fn(outputs, targets)
                    if not isinstance(losses, Tensor) or losses.ndim == 0:
                        raise ValueError(
                            "loss_fn must return one loss per example (for instance reduction='none'), "
                            "not a single number")
                    full = int(losses.shape[0])
                    losses = losses.reshape(full, -1).mean(dim=1)
                    # with max_samples the last batch is cut: the examples beyond the limit get no gradient
                    size = full if max_samples is None else min(full, max_samples - seen)
                    losses = losses[:size]
                    probes = [(name, x, z) for name in names for x, z in records[name]]
                    if not probes:
                        raise RuntimeError("no gated layer was used in the forward pass")
                    grads = torch.autograd.grad(losses.sum(), [z for _, _, z in probes], allow_unused=True)
                block_ids = assigner.assign(size, batch).to(device)
                with torch.no_grad():
                    per_layer: Dict[str, List[Tuple[Tensor, Tensor]]] = {name: [] for name in names}
                    for (name, x, _), grad in zip(probes, grads):
                        if grad is not None:
                            per_layer[name].append((x, grad))
                    for name in names:
                        if per_layer[name]:
                            _accumulate(grad_sum, sq_sum, offsets[name], per_layer[name], block_ids, full, size,
                                        dtype, device, max_elements)
                    loss_sum.index_add_(0, block_ids, losses.detach().to(device=device, dtype=dtype))
                    counts.index_add_(0, block_ids, torch.ones(size, dtype=dtype, device=device))
                seen += size
    finally:
        for _, layer in chosen:
            layer._probe = None
        for name in names:
            records[name].clear()
        model.train(was_training)
    if seen == 0:
        raise ValueError("data is empty")
    return Curvature(names, shapes, raw, grad_sum, sq_sum, counts, loss_sum, reference, match, damping)


def _accumulate(grad_sum: Tensor, sq_sum: Tensor, part: slice, calls: List[Tuple[Tensor, Tensor]],
                block_ids: Tensor, full: int, size: int, dtype: torch.dtype, device: torch.device,
                max_elements: int) -> None:
    """Add the per-sample gradients of one layer for one batch to the block sums.

    ``full`` is the number of examples in the batch and ``size`` the number of
    them that are used (the first ``size``).
    """
    xs, ds = [], []
    for x, d in calls:
        if x.ndim < 2 or x.shape[0] != full:
            raise ValueError(
                "a gated layer received an input whose first axis is not the example axis "
                f"(shape {tuple(x.shape)} for {full} examples); the estimator needs per-example gradients")
        xs.append(x.reshape(full, -1, x.shape[-1])[:size])
        ds.append(d.reshape(full, -1, d.shape[-1])[:size])
    x = xs[0] if len(xs) == 1 else torch.cat(xs, dim=1)
    d = ds[0] if len(ds) == 1 else torch.cat(ds, dim=1)
    d_out, d_in = d.shape[-1], x.shape[-1]
    if x.shape[1] == 1:
        # one position per example: the per-sample gradient is an outer product and its square factorises
        x2 = x[:, 0].to(device=device, dtype=dtype)
        d2 = d[:, 0].to(device=device, dtype=dtype)
        for block in torch.unique(block_ids).tolist():
            rows = block_ids == block
            xb, db = x2[rows], d2[rows]
            grad_sum[block, part] += (db.t() @ xb).reshape(-1)
            sq_sum[block, part] += (db.pow(2).t() @ xb.pow(2)).reshape(-1)
        return
    chunk = max(1, int(max_elements // (d_out * d_in)))
    for start in range(0, size, chunk):
        stop = min(size, start + chunk)
        g = torch.einsum("nto,nti->noi", d[start:stop], x[start:stop]).reshape(stop - start, -1)
        g = g.to(device=device, dtype=dtype)
        ids = block_ids[start:stop]
        for block in torch.unique(ids).tolist():
            rows = ids == block
            grad_sum[block, part] += g[rows].sum(dim=0)
            sq_sum[block, part] += g[rows].pow(2).sum(dim=0)


def estimate_room(model: nn.Module, data, loss_fn: Optional[Callable[[Tensor, Tensor], Tensor]] = None, *,
                  divisions: int = 20, seed: int = 0, held_out: bool = True, **options) -> RoomEstimate:
    """Estimate the structural room of the data for a network trained with uniform DropConnect.

    The network should be the tuned uniform baseline, so that no adaptive gate
    and no test error enters the estimate, and ``data`` a held-out sample of the
    group of interest that is disjoint from the test data.  Further options are
    those of :func:`collect_curvature`.

    Returns a :class:`RoomEstimate`; ``estimate.percent`` is the room in percent
    of the held-out loss and ``estimate.curvature`` gives access to the optimal
    allocation and the oracle gate.

    To compare groups of different size, also repeat the estimate with every
    group reduced at random to the size of the smallest one (``max_samples``
    with a shuffled loader), as a control for what is left of the size effect.
    """
    curvature = collect_curvature(model, data, loss_fn, seed=seed, **options)
    return curvature.room(divisions=divisions, seed=seed, held_out=held_out)
