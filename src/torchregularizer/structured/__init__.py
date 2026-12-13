"""Structured stochastic regularization: paths, layers, blocks of a feature map, time steps.

* this file: DropPath / Stochastic Depth, DropBlock, LayerDrop, Locked Dropout;
* :mod:`.shake`: Shake-Shake, ShakeDrop, Swapout, the NASNet drop-path schedule;
* :mod:`.feature`: MaxDropout and Spectral Dropout;
* :mod:`.adversarial`: Adversarial Dropout.
"""
from __future__ import annotations

from typing import Callable, Iterator, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, resolve_drop_rate
from ..core.registry import register

__all__ = ["DropPath", "StochasticDepth", "DropBlock2d", "LayerDrop", "LockedDropout", "drop_path",
           "drop_block2d", "drop_path_mask", "residual_drop_path",
           "shake", "shake_shake", "ShakeShake", "shake_drop", "ShakeDrop", "swapout", "Swapout",
           "scheduled_drop_path_rate", "max_dropout", "MaxDropout", "dct_matrix", "dct", "idct",
           "spectral_dropout", "SpectralDropout", "adversarial_dropout_mask", "AdversarialDropout"]


def drop_path(x: Tensor, p: float, training: bool = True, mode: str = "row", scaling: str = "inverted") -> Tensor:
    """Zero the residual branch ``x`` for whole examples (``mode="row"``) or the whole batch (``"batch"``).

    ``scaling="inverted"`` divides the surviving rows by the survival
    probability, as torchvision and timm do.  ``scaling="expectation"`` is the
    rule of the paper: no rescaling in training and the branch multiplied by its
    survival probability at inference.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"drop probability has to be between 0 and 1, but got {p}")
    if mode not in ("row", "batch"):
        raise ValueError(f"mode has to be either 'batch' or 'row', but got {mode}")
    if scaling not in ("inverted", "expectation"):
        raise ValueError(f"scaling has to be 'inverted' or 'expectation', but got {scaling}")
    survival = 1.0 - p
    if not training:
        return x * survival if scaling == "expectation" else x
    if p == 0.0:
        return x
    size = [x.shape[0]] + [1] * (x.ndim - 1) if mode == "row" else [1] * x.ndim
    noise = torch.empty(size, dtype=x.dtype, device=x.device).bernoulli_(survival)
    if scaling == "inverted" and survival > 0.0:
        noise.div_(survival)
    return x * noise


def drop_path_mask(x: Tensor, p: float, training: bool = True, mode: str = "row",
                   scaling: str = "inverted") -> Tensor:
    """The multiplier that :func:`drop_path` applies to ``x``, as a tensor that broadcasts against it.

    Use it to drop several branches *together*, for example the attention and
    the feed-forward sub-layer of a transformer block with one draw per
    sequence, which Elhoushi et al. (ICML 2026) call layer dropout and find
    better than independent masks for the two sub-layers::

        m = drop_path_mask(x, p, self.training)
        z = x + m * attention(x)
        x = z + m * feed_forward(z)
    """
    size = [x.shape[0]] + [1] * (x.ndim - 1) if mode == "row" else [1] * x.ndim
    return drop_path(torch.ones(size, dtype=x.dtype, device=x.device), p, training, mode, scaling)


def residual_drop_path(x: Tensor, branch: Callable[[Tensor], Tensor], p: float = 0.0, training: bool = True, *,
                       mask: Optional[Tensor] = None, mode: str = "row", scaling: str = "inverted") -> Tensor:
    """``x + drop_path(branch(x))``, with the branch evaluated only for the examples that keep it.

    :func:`drop_path` zeroes a branch after it has been computed, so it
    regularizes without saving any work.  This function draws the mask first and
    calls ``branch`` on the kept examples only, which is what makes the compute
    budget of layer dropout real (Elhoushi et al., ICML 2026, Eq. 2 and 8: the
    mean drop rate equals the fraction of the layer computation that is saved)::

        x = residual_drop_path(x, block, p, self.training)

    Parameters
    ----------
    branch:
        The residual function; its output must have the shape of its input.
    mask:
        The multiplier of every example, as :func:`drop_path_mask` returns it
        (zero where the branch is dropped), to share one draw between several
        branches; ``p``, ``mode`` and ``scaling`` are then not used::

            m = drop_path_mask(x, p, self.training)
            z = residual_drop_path(x, attention, mask=m)
            x = residual_drop_path(z, feed_forward, mask=m)

    With the same seed the result equals ``x + drop_path(branch(x), p)`` when
    the branch treats the examples independently and draws no random numbers of
    its own.  A branch that couples the examples, such as one with batch
    normalisation in training mode, sees only the kept examples here, so its
    statistics differ.  When no example keeps the branch, ``x`` itself is
    returned and the branch is not called.
    """
    if mask is None:
        mask = drop_path_mask(x, p, training, mode, scaling)
    multiplier = mask.reshape(mask.shape[0], -1) if mask.ndim > 0 else mask.reshape(1, 1)
    if multiplier.shape[1] != 1 or multiplier.shape[0] not in (1, x.shape[0]):
        raise ValueError("mask must hold one multiplier per example, or one for the mini-batch")
    multiplier = multiplier[:, 0].to(x.dtype)
    kept = multiplier != 0
    if multiplier.shape[0] == 1 or bool(kept.all()):
        if not bool(kept.any()):
            return x
        out = branch(x)
        if out.shape != x.shape:
            raise ValueError("the branch must return a tensor of the shape of its input")
        return x + out * multiplier.reshape((-1,) + (1,) * (x.ndim - 1))
    if not bool(kept.any()):
        return x
    index = kept.nonzero().flatten()
    out = branch(x.index_select(0, index))
    if out.shape != (index.numel(),) + tuple(x.shape[1:]):
        raise ValueError("the branch must return a tensor of the shape of its input")
    out = out * multiplier[index].reshape((-1,) + (1,) * (x.ndim - 1))
    return x.index_add(0, index, out.to(x.dtype))


@register
class DropPath(Regularizer):
    """Stochastic depth for the residual branch of a block (Huang et al., ECCV 2016).

    Apply it to the output of the residual function before the addition:
    ``x = x + drop_path(block(x))``.  DropPath and Stochastic Depth are one
    method under two names; the differences between implementations are the
    two options below.

    Parameters
    ----------
    p, keep:
        Drop probability, or survival probability, of the branch.
    mode:
        ``"row"`` drops the branch per example (timm, and the usual choice with
        torchvision); ``"batch"`` drops it for the whole mini-batch.
    scaling:
        ``"inverted"`` (default; torchvision, timm) or ``"expectation"`` (the
        paper: branch multiplied by its survival probability at test time).
    """

    info = MethodInfo(
        name="drop_path", title="Stochastic Depth / DropPath", family="structured", distribution="bernoulli",
        granularity="path",
        scaling="inverted (torchvision, timm) or expectation (the paper: branch times its survival "
                "probability at test time)",
        source="Huang, Sun, Liu, Sedra, Weinberger, ECCV 2016",
        status="native",
        notes="With the same seed the default settings give the same numbers as torchvision.ops.stochastic_depth.",
    )

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, mode: str = "row",
                 scaling: str = "inverted") -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.0)
        self.mode = mode
        self.scaling = scaling
        drop_path(torch.zeros(1, 1), self.p, False, mode, scaling)  # validates the options

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def inference_scale(self) -> Optional[Tensor]:
        return torch.tensor(1.0 - self.p) if self.scaling == "expectation" else None

    def forward(self, x: Tensor) -> Tensor:
        return drop_path(x, self.p, self.training, self.mode, self.scaling)

    def mask(self, x: Tensor) -> Tensor:
        """The multiplier of one draw (see :func:`drop_path_mask`), to share between several branches."""
        return drop_path_mask(x, self.p, self.training, self.mode, self.scaling)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, mode={self.mode!r}, scaling={self.scaling!r}"


#: The same class under its other name.
StochasticDepth = DropPath


def drop_block2d(x: Tensor, p: float, block_size: int, training: bool = True, shared: bool = False,
                 eps: float = 1e-6) -> Tensor:
    """DropBlock on a ``N x C x H x W`` feature map (Ghiasi et al., 2018).

    Seeds are drawn with probability
    ``gamma = p / block_size^2 * (H * W) / ((H - block_size + 1) * (W - block_size + 1))``
    inside the region where a whole block fits, a ``block_size`` square around
    each seed is zeroed, and the result is rescaled by the fraction of surviving
    activations.  ``shared=True`` uses one mask for all channels.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"drop probability has to be between 0 and 1, but got {p}")
    if x.ndim != 4:
        raise ValueError(f"input should be 4 dimensional. Got {x.ndim} dimensions.")
    if not training or p == 0.0:
        return x
    n, c, h, w = x.shape
    block_size = min(block_size, w, h)
    if block_size % 2 == 0:
        raise ValueError(f"block size should be odd. Got {block_size} which is even.")
    gamma = (p * h * w) / ((block_size ** 2) * ((h - block_size + 1) * (w - block_size + 1)))
    channels = 1 if shared else c
    noise = torch.empty((n, channels, h - block_size + 1, w - block_size + 1), dtype=x.dtype, device=x.device)
    noise.bernoulli_(min(gamma, 1.0))
    noise = F.pad(noise, [block_size // 2] * 4, value=0)
    noise = F.max_pool2d(noise, stride=(1, 1), kernel_size=(block_size, block_size), padding=block_size // 2)
    noise = 1 - noise
    scale = noise.numel() / (eps + noise.sum())
    return x * noise * scale


@register
class DropBlock2d(Regularizer):
    """DropBlock: drop contiguous regions of a feature map (Ghiasi, Lin, Le, NeurIPS 2018).

    Parameters
    ----------
    p, keep:
        Target fraction of dropped activations, or ``keep_prob`` of the paper.
        The paper recommends decreasing ``keep_prob`` linearly from 1 to its
        target over training (use a schedule) and uses ``keep_prob = 0.9`` with
        ``block_size = 7`` for ResNet-50.
    block_size:
        Side of the dropped square; must be odd.
    shared:
        One mask for all channels.  The default, a mask per channel, is what
        the paper and torchvision use.
    """

    info = MethodInfo(
        name="drop_block", title="DropBlock", family="structured", distribution="bernoulli", granularity="block",
        scaling="rescaled by the fraction of surviving activations of the batch",
        source="Ghiasi, Lin, Le, NeurIPS 2018",
        status="native",
        notes="With the same seed the default settings give the same numbers as torchvision.ops.drop_block2d. "
              "The realised drop fraction differs somewhat from p because blocks overlap.",
    )
    scaling = "batch-normalised"

    def __init__(self, p: Optional[float] = None, block_size: int = 7, *, keep: Optional[float] = None,
                 shared: bool = False) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.1)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = int(block_size)
        self.shared = bool(shared)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return drop_block2d(x, self.p, self.block_size, self.training, self.shared)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, block_size={self.block_size}, shared={self.shared}"


@register
class LayerDrop(nn.ModuleList):
    """A list of layers that skips each layer with probability ``p`` during training (Fan et al., 2020).

    Iterate over it in the forward pass::

        for layer in self.layers:      # self.layers = LayerDrop([...], p=0.2)
            x = layer(x)

    During training every layer is skipped with probability ``p`` for the whole
    mini-batch; in evaluation mode all layers are returned.  Nothing is
    rescaled.  A network trained this way can be pruned to a shallower one
    without fine-tuning, for example by dropping every other layer.  The paper
    uses ``p = 0.2`` in its main experiments and ``p = 0.5`` when very small
    models are wanted at inference.

    ``p`` may also be a sequence with one probability per layer, which lets a
    depth profile from :mod:`torchregularizer.schedulers` be applied (an
    extension of this library; the reference code takes one ``p``).
    """

    info = MethodInfo(
        name="layer_drop", title="LayerDrop", family="structured", distribution="bernoulli", granularity="layer",
        scaling="none",
        source="Fan, Grave, Joulin, arXiv:1909.11556; LayerDropModuleList of fairseq",
        status="paper+code",
        notes="The skip per mini-batch and the absence of rescaling follow the fairseq module.",
    )

    def __init__(self, modules=None, p=0.0) -> None:
        super().__init__(modules)
        self.p = p

    def rates(self):
        """Drop probability of every layer."""
        if isinstance(self.p, (int, float)):
            return [float(self.p)] * len(self)
        rates = [float(v) for v in self.p]
        if len(rates) != len(self):
            raise ValueError(f"got {len(rates)} drop probabilities for {len(self)} layers")
        return rates

    def keep_probability(self) -> Tensor:
        return 1.0 - torch.tensor(self.rates())

    def __iter__(self) -> Iterator[nn.Module]:
        layers = list(super().__iter__())
        if not self.training:
            return iter(layers)
        draws = torch.empty(len(layers)).uniform_()
        return iter([layer for layer, u, rate in zip(layers, draws.tolist(), self.rates()) if u > rate])


@register
class LockedDropout(Regularizer):
    """Dropout with one mask per sequence, shared by all time steps (Gal & Ghahramani, 2016).

    Also called variational dropout for recurrent networks.  The input is
    ``batch x time x features`` (``batch_first=True``, default) or
    ``time x batch x features``.
    """

    info = MethodInfo(
        name="locked_dropout", title="Locked (variational RNN) Dropout", family="structured",
        distribution="bernoulli", granularity="unit, shared over time", scaling="inverted",
        source="Gal and Ghahramani, NIPS 2016 (arXiv:1512.05287); LockedDropout of salesforce/awd-lstm-lm",
        status="paper+code",
        notes="Same computation as the awd-lstm-lm module (one mask per sequence and feature, divided by the "
              "keep probability). "
              "The mask applies to the tensor it is given; the recurrent connections inside an LSTM are not "
              "touched.",
    )
    scaling = "inverted"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, batch_first: bool = True) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep)
        self.batch_first = bool(batch_first)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        if x.ndim != 3:
            raise ValueError("LockedDropout expects a 3-dimensional sequence tensor")
        keep = 1.0 - self.p
        shape = (x.shape[0], 1, x.shape[2]) if self.batch_first else (1, x.shape[1], x.shape[2])
        mask = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
        if keep > 0.0:
            mask = mask / keep
        return x * mask

    def extra_repr(self) -> str:
        return f"p={self.p:g}, batch_first={self.batch_first}"


from .adversarial import AdversarialDropout, adversarial_dropout_mask  # noqa: E402
from .feature import (  # noqa: E402
    MaxDropout,
    SpectralDropout,
    dct,
    dct_matrix,
    idct,
    max_dropout,
    spectral_dropout,
)
from .shake import (  # noqa: E402
    ShakeDrop,
    ShakeShake,
    Swapout,
    scheduled_drop_path_rate,
    shake,
    shake_drop,
    shake_shake,
    swapout,
)