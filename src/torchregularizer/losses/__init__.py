"""Regularizers that are terms of the loss.

* this file: R-Drop, the confidence penalty, label smoothing, flooding;
* :mod:`.consistency`: virtual adversarial training, mean teacher, the Pi-model,
  temporal ensembling, expectation-linear dropout, fraternal dropout, R3F,
  multi-sample dropout and the objective of Cutoff;
* :mod:`.representation`: VICReg and DeCov.
"""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register

__all__ = ["rdrop_loss", "RDropLoss", "symmetric_kl", "confidence_penalty", "ConfidencePenalty",
           "label_smoothing_loss", "two_passes", "flooding", "Flooding",
           "softmax_mse", "gaussian_rampup", "kl_divergence", "entropy_loss", "vat_loss", "VATLoss",
           "MeanTeacher", "PiModel", "TemporalEnsemble", "expectation_linear_penalty", "ExpectationLinear",
           "fraternal_loss", "FraternalDropout", "r3f_noise", "r3f_penalty", "R3F", "MultiSampleDropout",
           "multi_sample_loss", "js_consistency", "cutoff_loss",
           "decov_loss", "DeCov", "vicreg_loss", "VICReg", "variance_term", "covariance_term"]


def symmetric_kl(logits1: Tensor, logits2: Tensor, mask: Optional[Tensor] = None,
                 reduction: str = "batchmean") -> Tensor:
    """``0.5 * (KL(p1 || p2) + KL(p2 || p1))`` of two sets of logits over the last axis.

    ``mask`` marks the positions to count (``True`` or 1), for example the
    non-padding tokens of a sequence.  ``reduction`` is ``"batchmean"`` (sum
    over classes, mean over the counted positions), ``"sum"`` or ``"none"``.
    """
    if reduction not in ("batchmean", "sum", "none"):
        raise ValueError("reduction must be 'batchmean', 'sum' or 'none'")
    log_p1 = F.log_softmax(logits1, dim=-1)
    log_p2 = F.log_softmax(logits2, dim=-1)
    kl = 0.5 * ((log_p1.exp() * (log_p1 - log_p2)).sum(dim=-1) + (log_p2.exp() * (log_p2 - log_p1)).sum(dim=-1))
    if mask is not None:
        kl = kl * mask.to(kl.dtype)
    if reduction == "none":
        return kl
    if reduction == "sum":
        return kl.sum()
    count = kl.numel() if mask is None else mask.to(kl.dtype).sum().clamp_min(1.0)
    return kl.sum() / count


def rdrop_loss(logits1: Tensor, logits2: Tensor, targets: Tensor, alpha: float = 1.0, *,
               convention: str = "paper", mask: Optional[Tensor] = None, label_smoothing: float = 0.0,
               return_parts: bool = False):
    """R-Drop: cross-entropy of two stochastic passes plus their symmetric KL divergence.

    ``logits1`` and ``logits2`` come from two forward passes of the *same* input
    through the model in training mode, so that the two passes use different
    dropout masks (Liang et al., NeurIPS 2021).

    ``convention="paper"`` follows the equations of the paper::

        loss = CE(logits1, y) + CE(logits2, y) + alpha * 0.5 * (KL(p1 || p2) + KL(p2 || p1))

    ``convention="mean"`` follows the snippet in the README of the authors'
    repository, which averages the two cross-entropy terms.  The two differ by
    a factor of two in the cross-entropy, so the same ``alpha`` regularizes
    twice as strongly, relative to the task loss, under ``"mean"``.

    ``alpha`` is task dependent in the paper: 5 for translation, 0.1 to 1 for
    language understanding, 0.6 for image classification with ViT.

    ``logits`` have shape ``batch x classes`` or ``batch x ... x classes``
    (class axis last, unlike ``F.cross_entropy``); ``targets`` hold class
    indices of shape ``batch`` or ``batch x ...``.
    """
    if convention not in ("paper", "mean"):
        raise ValueError("convention must be 'paper' or 'mean'")
    classes = logits1.shape[-1]
    flat1, flat2, flat_y = logits1.reshape(-1, classes), logits2.reshape(-1, classes), targets.reshape(-1)
    ce1 = F.cross_entropy(flat1, flat_y, reduction="none", label_smoothing=label_smoothing)
    ce2 = F.cross_entropy(flat2, flat_y, reduction="none", label_smoothing=label_smoothing)
    if mask is not None:
        weight = mask.reshape(-1).to(ce1.dtype)
        count = weight.sum().clamp_min(1.0)
        ce1, ce2 = (ce1 * weight).sum() / count, (ce2 * weight).sum() / count
    else:
        ce1, ce2 = ce1.mean(), ce2.mean()
    task = ce1 + ce2 if convention == "paper" else 0.5 * (ce1 + ce2)
    kl = symmetric_kl(logits1, logits2, mask=mask)
    total = task + alpha * kl
    return (total, task, kl) if return_parts else total


def two_passes(model: Callable[[Tensor], Tensor], x: Tensor, duplicate: bool = True) -> Tuple[Tensor, Tensor]:
    """Two stochastic forward passes of ``x`` for R-Drop.

    ``duplicate=True`` concatenates the batch with itself and runs the model
    once, as the paper does; this relies on dropout masks being drawn per
    example.  Methods that share one mask over the mini-batch (DropConnect in
    its modern form, weight gates) need ``duplicate=False``, which runs the model twice.
    """
    if not duplicate:
        return model(x), model(x)
    out = model(torch.cat([x, x], dim=0))
    return out[: x.shape[0]], out[x.shape[0]:]


@register
class RDropLoss(nn.Module):
    """:func:`rdrop_loss` as a module."""

    info = MethodInfo(
        name="rdrop", title="R-Drop", family="loss", distribution="none", granularity="output distribution",
        scaling="not applicable",
        source="Liang et al., NeurIPS 2021 (Eq. 2-4)",
        status="paper",
        notes="convention='paper' sums the two cross-entropy terms as the equations do; convention='mean' "
              "averages them as the README snippet of the authors' repository does.",
    )

    def __init__(self, alpha: float = 1.0, convention: str = "paper", label_smoothing: float = 0.0) -> None:
        super().__init__()
        self.alpha = float(alpha)
        self.convention = convention
        self.label_smoothing = float(label_smoothing)

    def forward(self, logits1: Tensor, logits2: Tensor, targets: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        return rdrop_loss(logits1, logits2, targets, self.alpha, convention=self.convention, mask=mask,
                          label_smoothing=self.label_smoothing)

    def extra_repr(self) -> str:
        return f"alpha={self.alpha:g}, convention={self.convention!r}"


def confidence_penalty(logits: Tensor, beta: float = 0.1, *, threshold: Optional[float] = None,
                       reduction: str = "mean") -> Tensor:
    """Penalty on confident output distributions: ``-beta * H(p)`` (Pereyra et al., 2017).

    Add it to the cross-entropy.  ``H`` is the entropy of the predicted
    distribution, so the term rewards high-entropy outputs.  With ``threshold``
    the penalty acts only on outputs whose entropy is below the threshold,
    ``beta * max(0, threshold - H(p))``, the thresholded variant that the paper
    describes.  The paper reports ``beta`` between 0.1 and 2.5 depending on the
    task.
    """
    if reduction not in ("mean", "sum", "none"):
        raise ValueError("reduction must be 'mean', 'sum' or 'none'")
    log_p = F.log_softmax(logits, dim=-1)
    entropy = -(log_p.exp() * log_p).sum(dim=-1)
    if threshold is None:
        value = -beta * entropy
    else:
        value = beta * torch.clamp(threshold - entropy, min=0.0)
    if reduction == "none":
        return value
    return value.mean() if reduction == "mean" else value.sum()


@register
class ConfidencePenalty(nn.Module):
    """:func:`confidence_penalty` as a module: ``loss = cross_entropy + ConfidencePenalty(0.1)(logits)``."""

    info = MethodInfo(
        name="confidence_penalty", title="Confidence penalty", family="loss", distribution="none",
        granularity="output distribution", scaling="not applicable",
        source="Pereyra, Tucker, Chorowski, Kaiser, Hinton, arXiv:1701.06548",
        status="paper",
        notes="The paper's experiments use the plain penalty; the thresholded form (threshold=) is described "
              "there without a value. The annealing of the weight that the paper suggests is left to the "
              "caller.",
    )

    def __init__(self, beta: float = 0.1, threshold: Optional[float] = None) -> None:
        super().__init__()
        self.beta = float(beta)
        self.threshold = threshold

    def forward(self, logits: Tensor) -> Tensor:
        return confidence_penalty(logits, self.beta, threshold=self.threshold)

    def extra_repr(self) -> str:
        return f"beta={self.beta:g}, threshold={self.threshold}"


def label_smoothing_loss(logits: Tensor, targets: Tensor, smoothing: float = 0.1) -> Tensor:
    """Cross-entropy with label smoothing (Szegedy et al., 2016); a thin wrapper of ``F.cross_entropy``."""
    return F.cross_entropy(logits, targets, label_smoothing=smoothing)


def flooding(loss: Tensor, level: float) -> Tensor:
    """Flooding: ``|loss - b| + b`` (Ishida et al., ICML 2020, Eq. 1).

    Above the flood level ``b`` the gradient is that of the loss; below it the
    sign flips and the step becomes gradient ascent, so the training loss
    floats around ``b`` instead of going to zero.  Apply it to the loss of each
    mini-batch, as the paper does.  ``b`` is a hyper-parameter; the paper
    searches ``{0.00, 0.01, ..., 0.10}`` on its benchmarks.
    """
    if level < 0:
        raise ValueError("the flood level must not be negative")
    return (loss - level).abs() + level


@register
class Flooding(nn.Module):
    """:func:`flooding` as a module: ``loss = Flooding(0.05)(criterion(logits, y))``."""

    info = MethodInfo(
        name="flooding", title="Flooding", family="loss", distribution="none",
        granularity="the training loss of a mini-batch", scaling="not applicable",
        source="Ishida, Yamane, Sakai, Niu, Sugiyama, ICML 2020, arXiv:2002.08709 (Eq. 1)",
        status="paper",
        notes="The paper does not say whether penalties such as weight decay belong inside the flooded "
              "loss; pass the data term alone or the whole objective, as you decide.",
    )

    def __init__(self, level: float = 0.0) -> None:
        super().__init__()
        if level < 0:
            raise ValueError("the flood level must not be negative")
        self.level = float(level)

    def forward(self, loss: Tensor) -> Tensor:
        return flooding(loss, self.level)

    def extra_repr(self) -> str:
        return f"level={self.level:g}"


from .consistency import (  # noqa: E402
    R3F,
    ExpectationLinear,
    FraternalDropout,
    MeanTeacher,
    MultiSampleDropout,
    PiModel,
    TemporalEnsemble,
    VATLoss,
    cutoff_loss,
    entropy_loss,
    expectation_linear_penalty,
    fraternal_loss,
    gaussian_rampup,
    js_consistency,
    kl_divergence,
    multi_sample_loss,
    r3f_noise,
    r3f_penalty,
    softmax_mse,
    vat_loss,
)
from .representation import DeCov, VICReg, covariance_term, decov_loss, variance_term, vicreg_loss  # noqa: E402
