"""Mixout: mix the weights with a reference point instead of with zero (Lee, Cho, Kang, ICLR 2020)."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, check_probability, resolve_drop_rate
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["mixout", "Mixout"]


def mixout(weight: Tensor, anchor: Tensor, p: float, training: bool = True, *, granularity: str = "unit") -> Tensor:
    """Replace a random part of ``weight`` by ``anchor`` and rescale so that the mean is ``weight``.

    With a mask ``m ~ Bernoulli(1 - p)`` the result is
    ``((1 - m) * anchor + m * weight - p * anchor) / (1 - p)`` (the paper's
    Eq. 4 with mix probability ``p``), which equals
    ``anchor + m / (1 - p) * (weight - anchor)``: dropout applied to the
    distance from the anchor.  With a zero anchor this is inverted dropout on
    the weights.

    ``granularity="unit"`` draws one mask entry per input unit (dimension 1 of
    the weight), so that all weights leaving a unit are replaced together;
    ``"connection"`` draws one per weight.
    """
    check_probability(p, "p", allow_one=False)
    if granularity not in ("unit", "connection"):
        raise ValueError("granularity must be 'unit' or 'connection'")
    if not training or p == 0.0:
        return weight
    if granularity == "unit" and weight.ndim >= 2:
        shape = (1, weight.shape[1]) + (1,) * (weight.ndim - 2)
    else:
        shape = tuple(weight.shape)
    mask = torch.empty(shape, dtype=weight.dtype, device=weight.device).bernoulli_(1.0 - p) / (1.0 - p)
    return anchor + mask * (weight - anchor)


@register
class Mixout(MaskGenerator):
    """Mixout as the gate of a masked layer; the anchor is the weight at the moment the gate is attached.

    Convert a *pre-trained* model and fine-tune it::

        tr.convert(model, tr.Mixout(0.7))      # the anchors are the pre-trained weights

    During training a random part of every weight matrix is replaced by its
    pre-trained value, which regularizes towards the pre-trained model the way
    dropout regularizes towards zero; at inference the weights are used as they
    are.  The paper uses ``p = 0.7`` in its main experiments and also 0.8 and
    0.9.  :meth:`set_anchor` replaces the reference point.
    """

    info = MethodInfo(
        name="mixout", title="Mixout", family="stochastic", distribution="bernoulli",
        granularity="input unit of the weight (or connection)",
        scaling="rescaled in training so that the expected weight is the weight itself; weights unchanged at "
                "inference",
        source="Lee, Cho, Kang, ICLR 2020, arXiv:1909.11299 (Eq. 4, Sec. 3)",
        status="paper",
        notes="Not a multiplicative mask on the weight: the scale-matched analysis of this library does not "
              "apply to it, although the layer reports 1 - p as its keep probability. The paper describes the "
              "mask as replacing all outgoing parameters of a randomly selected neuron, which is the default "
              "here; granularity='connection' masks single weights. Biases are not mixed. The paper states "
              "the inference rule only implicitly.",
    )
    foldable = True

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None,
                 granularity: str = "unit") -> None:
        super().__init__("inverted")
        self.p = check_probability(resolve_drop_rate(p, keep, default=0.7), "p", allow_one=False)
        if granularity not in ("unit", "connection"):
            raise ValueError("granularity must be 'unit' or 'connection'")
        self.granularity = granularity
        self.register_buffer("anchor", None)

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        self.anchor = weight.detach().clone()

    @torch.no_grad()
    def set_anchor(self, weight: Tensor) -> None:
        """Use ``weight`` as the reference point (it is copied)."""
        if self.anchor is None:
            raise RuntimeError("the gate is not attached to a layer yet")
        self.anchor.copy_(weight)

    def keep_probability(self, weight: Tensor) -> Tensor:
        return weight.new_tensor(1.0 - self.p)

    def sample(self, weight: Tensor) -> Tensor:
        return self._bernoulli(1.0 - self.p, weight)

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        if self.training and self.p > 0.0:
            if self.anchor is None:
                raise RuntimeError("the gate is not attached to a layer yet")
            weight = mixout(weight, self.anchor, self.p, True, granularity=self.granularity)
        out = op(x, weight, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, granularity={self.granularity!r}"
