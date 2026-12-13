"""DropConnect (Wan et al., ICML 2013), in its original and in its common modern form."""
from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import Tensor

from ..core.base import MethodInfo, resolve_drop_rate
from ..core.mask_generator import MaskGenerator, Op
from ..core.registry import register

__all__ = ["DropConnect"]


@register
class DropConnect(MaskGenerator):
    """Bernoulli mask on the weights with one keep rate for the whole layer.

    Parameters
    ----------
    p, keep:
        Drop probability, or keep probability; give one of them.  (The paper
        writes ``p`` for the *keep* probability; this library follows PyTorch,
        where ``p`` is the drop probability.)
    mode:
        ``"modern"`` draws one mask per mini-batch and masks the weights only,
        which is what current code calls DropConnect.  ``"original"`` follows the
        paper: an independent mask for every training example, on the weights
        and on the biases, no rescaling during training, and inference by
        Gaussian moment matching (Algorithm 2 of the paper).
    scaling:
        Only for ``mode="modern"``: ``"expectation"`` (default) uses the mask as
        it is and ``keep * W`` at inference, the mean inference of the paper;
        ``"inverted"`` divides the mask by ``keep`` and uses ``W`` at inference.
    samples:
        Only for ``mode="original"``: number ``Z`` of samples of the
        pre-activation drawn at inference (the paper uses 1000).  The activation
        is applied to every sample and the results are averaged, so the layer
        must own its activation: build it as
        ``MaskedLinear(..., mask=DropConnect(mode="original"), activation=nn.ReLU())``.
        Without an activation, or with ``samples=0``, the layer returns the mean
        of the Gaussian, which is what the average converges to for a linear
        output.  Inference with sampling is itself random.

    Notes
    -----
    ``mode="original"`` needs a mask of size ``batch x d_out x d_in`` and is meant
    for the fully connected layer on top of a feature extractor, as in the paper.
    """

    info = MethodInfo(
        name="dropconnect", title="DropConnect", family="stochastic", distribution="bernoulli",
        granularity="connection",
        scaling="modern: expectation (keep * W at inference) or inverted; original: no rescaling, Gaussian "
                "moment matching at inference",
        source="Wan, Zeiler, Zhang, LeCun, Fergus, ICML 2013 (Eq. 3, Algorithm 2)",
        status="paper",
        notes="mode='original' follows the paper (per-example masks, masked biases, sampling inference); "
              "mode='modern' is the shared-mask form used by most current code.",
    )

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, mode: str = "modern",
                 scaling: str = "expectation", samples: int = 1000, chunk: int = 50) -> None:
        if mode not in ("modern", "original"):
            raise ValueError(f"mode must be 'modern' or 'original', got {mode!r}")
        super().__init__("expectation" if mode == "original" else scaling)
        self.p = resolve_drop_rate(p, keep)
        self.mode = mode
        self.samples = int(samples)
        self.chunk = max(1, int(chunk))
        if self.samples < 0:
            raise ValueError("samples must not be negative")

    @property
    def keep(self) -> float:
        return 1.0 - self.p

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        if self.mode == "original" and weight.ndim != 2:
            raise NotImplementedError("mode='original' is defined for fully connected layers")

    def keep_probability(self, weight: Tensor) -> Tensor:
        return weight.new_tensor(self.keep)

    def sample(self, weight: Tensor) -> Tensor:
        return self._bernoulli(self.keep, weight)

    def effective_bias(self, bias: Tensor) -> Tensor:
        """Bias used at (mean) inference: masked biases have expectation ``keep * b``."""
        return bias * self.keep if self.mode == "original" else bias

    def fixed_bias(self, bias: Optional[Tensor], multiplier: Tensor) -> Optional[Tensor]:
        """In the original form the biases are masked too, so a constant gate scales them as well."""
        if bias is None or self.mode != "original":
            return bias
        if multiplier.ndim != 0:
            raise ValueError("DropConnect in its original form needs a scalar multiplier for its masked biases")
        return bias * multiplier

    # ------------------------------------------------------------------ original
    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        if self.mode == "modern":
            return super().forward(x, weight, bias, op, activation)
        keep = self.keep
        if self.training:
            batch = x.shape[0]
            mask = torch.empty((batch,) + tuple(weight.shape), dtype=weight.dtype, device=weight.device)
            mask.bernoulli_(keep)
            out = torch.einsum("boi,b...i->b...o", mask * weight, x)
            if bias is not None:
                bias_mask = torch.empty((batch, bias.shape[0]), dtype=bias.dtype, device=bias.device)
                bias_mask = (bias_mask.bernoulli_(keep) * bias).reshape((batch,) + (1,) * (x.ndim - 2) + (-1,))
                out = out + bias_mask
            return out if activation is None else activation(out)
        # Algorithm 2: match the first two moments of the pre-activation.
        mean = keep * op(x, weight, bias)
        if activation is None or self.samples == 0:
            return mean if activation is None else activation(mean)
        variance = keep * (1.0 - keep) * op(x * x, weight * weight, None if bias is None else bias * bias)
        std = variance.clamp_min(0.0).sqrt()
        total = torch.zeros_like(mean)
        remaining = self.samples
        while remaining > 0:
            size = min(self.chunk, remaining)
            noise = torch.randn((size,) + tuple(mean.shape), dtype=mean.dtype, device=mean.device)
            total = total + activation(mean + std * noise).sum(dim=0)
            remaining -= size
        return total / self.samples

    def extra_repr(self) -> str:
        text = f"p={self.p:g}, mode={self.mode!r}"
        if self.mode == "modern":
            return text + f", scaling={self.scaling!r}"
        return text + f", samples={self.samples}"
