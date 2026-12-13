"""Adversarial Dropout: the dropout mask that hurts most, within a budget around a sampled mask."""
from __future__ import annotations

from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, check_probability, resolve_drop_rate
from ..core.registry import register
from ..core.utils import frozen_running_stats

__all__ = ["adversarial_dropout_mask", "AdversarialDropout"]


def adversarial_dropout_mask(upper: Callable[[Tensor], Tensor], hidden: Tensor, mask: Tensor,
                             divergence: Callable[[Tensor], Tensor], delta: float = 0.005, *,
                             bound: str = "hamming", scale: float = 1.0) -> Tensor:
    """The adversarial dropout mask of Park et al. (2017) around a sampled mask.

    Parameters
    ----------
    upper:
        The part of the network above the dropout layer: it maps the masked
        activations to the output.
    hidden:
        The activations ``h(x)`` at the dropout layer, ``batch x ...``.
    mask:
        The sampled mask ``eps^s``, zeros and ones of the shape of ``hidden``.
    divergence:
        Maps the output of ``upper`` to the divergence ``D[g, output]`` of every
        example (a tensor of length ``batch``; a scalar is read as their sum).
    delta:
        Budget: at most ``delta * H`` entries of the mask of an example are
        flipped, ``H`` being the number of units of the layer.
    bound:
        ``"hamming"`` counts flips as above, which is how the paper's own
        examples read its bound (``delta = 0.005`` on 2048 units is described
        as about 10 units).  ``"l2"`` takes the printed bound
        ``|eps^s - eps|_2 <= delta * H`` literally, which allows
        ``(delta * H)^2`` flips.
    scale:
        Factor applied to the masked activations (``1 / keep`` for inverted
        dropout).

    The divergence is linearised at the mask of all ones (the paper's Eq. 9-11),
    ``J = dD/d eps``.  An entry that is 0 with ``J > 0`` would raise the
    divergence if switched on, an entry that is 1 with ``J < 0`` if switched
    off; such entries are flipped in decreasing order of ``|J|`` until the
    budget is used.  The returned mask is a constant.
    """
    if bound not in ("hamming", "l2"):
        raise ValueError("bound must be 'hamming' or 'l2'")
    if delta < 0:
        raise ValueError("delta must be non-negative")
    units = hidden[0].numel()
    budget = int(delta * units) if bound == "hamming" else int((delta * units) ** 2)
    budget = min(budget, units)
    mask = mask.detach().to(hidden.dtype)
    if budget == 0:
        return mask
    with torch.enable_grad():
        eps = torch.ones_like(hidden).requires_grad_(True)
        value = divergence(upper(hidden.detach() * eps * scale)).sum()
        jacobian, = torch.autograd.grad(value, eps)
    flat_j = jacobian.flatten(1)
    flat_m = mask.flatten(1)
    useful = ((flat_m == 0) & (flat_j > 0)) | ((flat_m == 1) & (flat_j < 0))
    score = torch.where(useful, flat_j.abs(), torch.full_like(flat_j, -1.0))
    top = score.topk(budget, dim=1)
    flip = torch.zeros_like(flat_m).scatter_(1, top.indices, (top.values > 0).to(flat_m.dtype))
    return (flat_m + flip - 2.0 * flat_m * flip).reshape(mask.shape)


@register
class AdversarialDropout(nn.Module):
    """Adversarial dropout training for one dropout layer (Park et al., 2017).

    Split the network at the dropout layer into ``lower`` and ``upper``::

        adv = AdversarialDropout(p=0.5, delta=0.005)
        h = lower(x)
        mask = adv.sample(h)
        logits = upper(adv.apply(h, mask))
        loss = F.cross_entropy(logits, y) + lam * adv(upper, h, mask, logits=logits)   # virtual (VAdD)
        loss = F.cross_entropy(logits, y) + lam * adv(upper, h, mask, targets=y)       # supervised (SAdD)

    The returned term is ``D[g, upper(h * eps_adv)]`` with ``eps_adv`` from
    :func:`adversarial_dropout_mask`.  With ``targets`` the reference ``g`` is
    the label and the divergence is the cross-entropy; without, ``g`` is the
    prediction under the sampled mask (``logits``, computed if not given) and
    the divergence is ``"kl"`` or ``"qe"``, the squared difference of the
    class probabilities.  At inference ``apply(h)`` scales by the keep
    probability (``scaling="expectation"``) or does nothing (``"inverted"``).

    The paper weights the term with a coefficient that ramps up to 1.0 for the
    KL divergence and to 25.0 for the quadratic error.
    """

    info = MethodInfo(
        name="adversarial_dropout", title="Adversarial Dropout", family="structured", distribution="bernoulli",
        granularity="unit of one dropout layer; the mask is chosen adversarially within a budget",
        scaling="expectation by default (mask unscaled in training, keep probability at inference), or inverted",
        source="Park, Park, Shin, Moon, arXiv:1707.03631 (Eq. 3-11, Algorithm 1)",
        status="paper",
        notes="Algorithm 1 as printed sorts the entries in ascending order of |J| while the text flips the "
              "entries that raise the divergence most first; the latter is implemented. The printed L2 bound "
              "does not match the unit counts the paper quotes; the budget is counted in flipped units by "
              "default (bound='hamming'). The paper does not state how the mask is scaled, the divergence of "
              "the supervised form, whether the reference prediction is held constant, or the inference rule; "
              "these are this library's choices (cross-entropy, constant reference, expectation). The "
              "quadratic error is taken between class probabilities and summed over classes.",
    )

    def __init__(self, p: Optional[float] = None, delta: float = 0.005, divergence: str = "kl", *,
                 keep: Optional[float] = None, bound: str = "hamming", scaling: str = "expectation",
                 detach_target: bool = True, freeze_stats: bool = True) -> None:
        super().__init__()
        if divergence not in ("kl", "qe"):
            raise ValueError("divergence must be 'kl' or 'qe'")
        if scaling not in ("expectation", "inverted"):
            raise ValueError("scaling must be 'expectation' or 'inverted'")
        if bound not in ("hamming", "l2"):
            raise ValueError("bound must be 'hamming' or 'l2'")
        self.p = resolve_drop_rate(p, keep, default=0.5)
        check_probability(self.p, "p", allow_one=False)
        self.delta = float(delta)
        self.divergence, self.bound, self.scaling = divergence, bound, scaling
        self.detach_target = bool(detach_target)
        self.freeze_stats = bool(freeze_stats)

    @property
    def scale(self) -> float:
        return 1.0 / (1.0 - self.p) if self.scaling == "inverted" else 1.0

    def sample(self, hidden: Tensor) -> Tensor:
        """A mask of zeros and ones for ``hidden``, ones with probability ``1 - p``."""
        return torch.empty_like(hidden).bernoulli_(1.0 - self.p)

    def apply(self, hidden: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        """The activations under a mask in training; the inference rule in evaluation mode."""
        if not self.training:
            return hidden * (1.0 - self.p) if self.scaling == "expectation" else hidden
        if mask is None:
            mask = self.sample(hidden)
        return hidden * mask * self.scale

    def _divergence(self, output: Tensor, targets: Optional[Tensor], reference: Optional[Tensor]) -> Tensor:
        if targets is not None:
            return F.cross_entropy(output, targets, reduction="none")
        if self.divergence == "kl":
            return (reference.softmax(-1) * (reference.log_softmax(-1) - output.log_softmax(-1))).sum(-1)
        return (reference.softmax(-1) - output.softmax(-1)).pow(2).sum(-1)

    def forward(self, upper: Callable[[Tensor], Tensor], hidden: Tensor, mask: Tensor, *,
                targets: Optional[Tensor] = None, logits: Optional[Tensor] = None,
                return_mask: bool = False):
        module = upper if (self.freeze_stats and isinstance(upper, nn.Module)) else None
        reference = None
        if targets is None:
            if logits is None:
                with frozen_running_stats(module):
                    logits = upper(hidden * mask * self.scale)
            reference = logits.detach() if self.detach_target else logits
        with frozen_running_stats(module):
            adversarial = adversarial_dropout_mask(
                upper, hidden, mask, lambda out: self._divergence(out, targets, None if reference is None
                                                                  else reference.detach()),
                self.delta, bound=self.bound, scale=self.scale)
            output = upper(hidden * adversarial * self.scale)
        loss = self._divergence(output, targets, reference).mean()
        return (loss, adversarial) if return_mask else loss

    def extra_repr(self) -> str:
        return f"p={self.p:g}, delta={self.delta:g}, divergence={self.divergence!r}, bound={self.bound!r}"
