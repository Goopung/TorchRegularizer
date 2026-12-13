"""Guided Dropout: drop the nodes with high learned strength (Keshari, Singh, Vatsa, AAAI 2019)."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, resolve_drop_rate
from ..core.registry import register

__all__ = ["GuidedDropout"]


@register
class GuidedDropout(Regularizer):
    """Dropout guided by a learned strength of every node.

    Every node gets a trainable strength ``t`` that multiplies its activation
    (Eq. 2 of the paper), in training and at inference.  Dropout then removes
    nodes of *high* strength, which forces the weak nodes to train:

    ``variant="top-k"``
        Drop the ``k = floor(N * p)`` nodes with the highest strength.  The mask
        is deterministic and the same for every example.
    ``variant="dr"``
        Drop at random, with probability ``p``, among the *active* nodes only.
        The paper finds the inactive nodes with a histogram of the strengths
        (100 equally spaced bins): the fullest bin holds the inactive nodes.

    Place the module after the activation function,
    ``nn.Sequential(nn.Linear(d, n), nn.ReLU(), GuidedDropout(n))``, or use it as
    the mask of a :class:`~torchregularizer.MaskedLinear`, where it acts on the
    input of that layer and its size is found automatically.

    Parameters
    ----------
    num_features:
        Number of nodes (channels for convolutional feature maps).
    p, keep:
        Drop ratio ``1 - theta``, or retention ratio ``theta``.  The paper trains
        the strength without dropout first; start with ``p=0`` and raise it with
        a schedule (see below).
    variant:
        ``"dr"`` (default, the better variant in the paper's tables) or ``"top-k"``.
    feature_dim:
        Axis of the nodes: ``-1`` for dense activations, ``1`` for feature maps.
    rescale:
        Divide by the kept fraction during training so that the expected
        activation matches inference.
    absolute:
        Rank nodes by ``|t|`` (the paper's footnote 1, for activations other
        than the rectifier).
    bins:
        Number of histogram bins of the ``"dr"`` variant.

    Notes
    -----
    Schedule of the paper (200 epochs): 40 epochs without dropout, then for
    ``"dr"`` drop ratios 0.2, 0.15, 0.1 for 60, 50, 50 epochs, and for
    ``"top-k"`` ratios 0.2, 0, 0.15, 0, 0.1, 0 for 10, 40, 10, 40, 10, 50 epochs.
    Use :class:`torchregularizer.schedulers.PiecewiseSchedule` for that.

    Points the paper leaves open, and what this implementation does:

    * the range of the uniform initialisation of ``t`` (here ``U(0, 1)``);
    * whether the mask is drawn per example (here: yes for ``"dr"``);
    * which nodes are the inactive ones, since only their number is defined
      (here: the members of the fullest bin);
    * the rescaling in practice.  The analysis of the paper uses ``1 / theta``;
      for ``"dr"`` it prints a factor that is not the reciprocal of the kept
      fraction, so this implementation divides by the kept fraction
      ``1 - (N_active / N) * p`` instead;
    * Eq. 5 as printed keeps the node at the threshold and so drops ``k - 1``
      nodes; this implementation drops ``k``, the stated intent.
    """

    info = MethodInfo(
        name="guided_dropout", title="Guided Dropout", family="adaptive", distribution="bernoulli",
        granularity="unit",
        scaling="inverted with the kept fraction (optional); the strength multiplies the activation at inference too",
        source="Keshari, Singh, Vatsa, AAAI 2019, vol. 33, pp. 4065-4072 (Eq. 2-5)",
        status="paper",
        notes="The paper leaves several details open (initialisation range, per-example masks, the inactive "
              "set, rescaling); the choices made are listed in the docstring. The same-named GitHub project "
              "BDonnot/guided_dropout is a different method.",
    )
    scaling = "inverted"

    def __init__(self, num_features: Optional[int] = None, p: Optional[float] = None, *,
                 keep: Optional[float] = None, variant: str = "dr", feature_dim: int = -1,
                 rescale: bool = True, absolute: bool = False, bins: int = 100) -> None:
        super().__init__()
        if variant not in ("dr", "top-k"):
            raise ValueError(f"variant must be 'dr' or 'top-k', got {variant!r}")
        if bins < 2:
            raise ValueError("bins must be at least 2")
        self.p = resolve_drop_rate(p, keep, default=0.0)
        self.variant = variant
        self.feature_dim = int(feature_dim)
        self.rescale = bool(rescale)
        self.absolute = bool(absolute)
        self.bins = int(bins)
        self.strength: Optional[Tensor] = None
        if num_features is not None:
            self.bind_features(num_features, feature_dim)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        if self.strength is not None:
            if self.strength.numel() != num_features:
                raise ValueError(f"the module was built for {self.strength.numel()} nodes, not {num_features}")
            return
        self.feature_dim = int(feature_dim)
        self.strength = nn.Parameter(torch.rand(int(num_features)))

    # ------------------------------------------------------------------- the gate
    def _ranking(self) -> Tensor:
        if self.strength is None:
            raise RuntimeError("the number of nodes is unknown; pass num_features")
        t = self.strength.detach()
        return t.abs() if self.absolute else t

    @torch.no_grad()
    def active(self) -> Tensor:
        """Boolean mask of the active nodes (all nodes for ``variant='top-k'``)."""
        t = self._ranking()
        if self.variant == "top-k" or t.numel() < 2:
            return torch.ones_like(t, dtype=torch.bool)
        low, high = float(t.min()), float(t.max())
        if high <= low:
            return torch.ones_like(t, dtype=torch.bool)
        index = ((t - low) / (high - low) * self.bins).floor().clamp_(0, self.bins - 1).long()
        counts = torch.bincount(index, minlength=self.bins)
        return index != int(counts.argmax())

    @torch.no_grad()
    def keep_probability(self) -> Tensor:
        """Keep probability of every node: 0 or 1 for ``"top-k"``, ``1 - p`` on active nodes for ``"dr"``."""
        t = self._ranking()
        keep = torch.ones_like(t)
        if self.p == 0.0:
            return keep
        if self.variant == "top-k":
            k = int(t.numel() * self.p)
            if k > 0:
                keep[t.topk(k).indices] = 0.0
            return keep
        keep[self.active()] = 1.0 - self.p
        return keep

    def inference_scale(self) -> Tensor:
        """What multiplies the activations at inference: the strength."""
        if self.strength is None:
            raise RuntimeError("the number of nodes is unknown; pass num_features")
        return self.strength

    def _shaped(self, value: Tensor, x: Tensor) -> Tensor:
        dim = self.feature_dim % x.ndim
        shape = [1] * x.ndim
        shape[dim] = -1
        return value.reshape(shape)

    def forward(self, x: Tensor) -> Tensor:
        if self.strength is None:
            # never create a trainable parameter lazily: the optimizer would not know it
            raise RuntimeError("the number of nodes is unknown; build the module with num_features")
        out = x * self._shaped(self.strength, x)
        if not self.training or self.p == 0.0:
            return out
        keep = self.keep_probability().to(dtype=x.dtype, device=x.device)
        if self.variant == "top-k":
            mask = self._shaped(keep, x)
        else:
            dim = self.feature_dim % x.ndim
            shape = [1] * x.ndim
            shape[0] = x.shape[0]
            shape[dim] = x.shape[dim]
            mask = torch.bernoulli(self._shaped(keep, x).expand(shape))
        out = out * mask
        if self.rescale:
            fraction = float(keep.mean())
            if fraction > 0.0:
                out = out / fraction
        return out

    def extra_repr(self) -> str:
        n = "?" if self.strength is None else str(self.strength.numel())
        return f"{n}, p={self.p:g}, variant={self.variant!r}, rescale={self.rescale}"
