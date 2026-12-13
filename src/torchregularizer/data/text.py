"""Cutoff: erase part of the input embeddings of a token sequence (Shen et al., 2020)."""
from __future__ import annotations

from typing import Optional, Tuple, Union

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, check_probability
from ..core.registry import register

__all__ = ["token_cutoff", "feature_cutoff", "span_cutoff", "Cutoff"]


def _lengths(embeddings: Tensor, mask: Optional[Tensor]) -> Tuple[Tensor, Tensor]:
    if embeddings.ndim != 3:
        raise ValueError("expected embeddings of shape batch x tokens x features")
    batch, tokens, _ = embeddings.shape
    valid = torch.ones(batch, tokens, dtype=torch.bool, device=embeddings.device) if mask is None \
        else mask.to(torch.bool)
    return valid, valid.sum(dim=1)


def _result(embeddings: Tensor, dropped: Tensor, return_mask: bool) -> Union[Tensor, Tuple[Tensor, Tensor]]:
    out = embeddings.masked_fill(dropped, 0.0)
    return (out, dropped) if return_mask else out


def token_cutoff(embeddings: Tensor, ratio: float = 0.15, training: bool = True, *, mask: Optional[Tensor] = None,
                 return_mask: bool = False):
    """Zero the whole embedding of ``floor(ratio * length)`` tokens of every sequence, chosen at random.

    Apply it to the *sum* of the input embeddings, so that the position and
    segment information of a removed token goes with it.  ``mask`` marks the
    real tokens of padded sequences (``batch x tokens``); the count is taken of
    the real length.  With ``return_mask`` the boolean mask of the erased
    entries is returned as well.
    """
    check_probability(ratio, "ratio")
    valid, lengths = _lengths(embeddings, mask)
    if not training or ratio == 0.0:
        return _result(embeddings, torch.zeros_like(valid).unsqueeze(-1), return_mask)
    count = torch.floor(ratio * lengths.to(torch.float32)).to(torch.long)
    score = torch.rand(valid.shape, device=embeddings.device).masked_fill(~valid, 2.0)
    rank = score.argsort(dim=1).argsort(dim=1)
    dropped = (rank < count.unsqueeze(1)) & valid
    return _result(embeddings, dropped.unsqueeze(-1), return_mask)


def feature_cutoff(embeddings: Tensor, ratio: float = 0.2, training: bool = True, *, return_mask: bool = False):
    """Zero ``floor(ratio * features)`` embedding dimensions, chosen at random per sequence, for every token."""
    check_probability(ratio, "ratio")
    if embeddings.ndim != 3:
        raise ValueError("expected embeddings of shape batch x tokens x features")
    batch, _, features = embeddings.shape
    if not training or ratio == 0.0:
        empty = torch.zeros(batch, 1, features, dtype=torch.bool, device=embeddings.device)
        return _result(embeddings, empty, return_mask)
    count = int(ratio * features)
    rank = torch.rand(batch, features, device=embeddings.device).argsort(dim=1).argsort(dim=1)
    return _result(embeddings, (rank < count).unsqueeze(1), return_mask)


def span_cutoff(embeddings: Tensor, ratio: float = 0.1, training: bool = True, *, mask: Optional[Tensor] = None,
                return_mask: bool = False):
    """Zero the embeddings of one contiguous span of ``floor(ratio * length)`` tokens per sequence.

    The start of the span is uniform over the positions at which the span fits
    inside the sequence.
    """
    check_probability(ratio, "ratio")
    valid, lengths = _lengths(embeddings, mask)
    if not training or ratio == 0.0:
        return _result(embeddings, torch.zeros_like(valid).unsqueeze(-1), return_mask)
    span = torch.floor(ratio * lengths.to(torch.float32)).to(torch.long)
    room = (lengths - span + 1).clamp_min(1).to(torch.float32)
    start = torch.floor(torch.rand(lengths.shape, device=embeddings.device) * room).to(torch.long)
    position = torch.arange(embeddings.shape[1], device=embeddings.device).unsqueeze(0)
    dropped = (position >= start.unsqueeze(1)) & (position < (start + span).unsqueeze(1)) & valid
    return _result(embeddings, dropped.unsqueeze(-1), return_mask)


@register
class Cutoff(nn.Module):
    """Cutoff on a batch of input embeddings: ``Cutoff("span", 0.1)(embeddings, mask=attention_mask)``.

    ``kind`` is ``"token"``, ``"feature"`` or ``"span"``.  The views it makes
    are trained with the consistency objective
    :func:`torchregularizer.losses.cutoff_loss`.  The paper's best ratios on
    MNLI are 0.15 (token), 0.2 (feature) and 0.1 (span); those are the defaults
    of the three functions.  Evaluation mode returns the embeddings unchanged.
    """

    info = MethodInfo(
        name="cutoff", title="Cutoff (token, feature, span)", family="data", distribution="uniform choice",
        granularity="token, embedding dimension, or span of tokens", scaling="none; unchanged at inference",
        source="Shen, Zheng, Shen, Qu, Chen, arXiv:2009.13818 (Sec. 3)",
        status="paper",
        notes="The paper states the rule for the span; that token and feature cutoff erase a fixed number, "
              "chosen uniformly without replacement, is this library's reading. The embeddings are erased; "
              "the attention mask is not changed (return_mask=True gives the erased positions).",
    )

    def __init__(self, kind: str = "span", ratio: Optional[float] = None) -> None:
        super().__init__()
        if kind not in ("token", "feature", "span"):
            raise ValueError("kind must be 'token', 'feature' or 'span'")
        self.kind = kind
        default = {"token": 0.15, "feature": 0.2, "span": 0.1}[kind]
        self.ratio = check_probability(default if ratio is None else ratio, "ratio")

    def forward(self, embeddings: Tensor, mask: Optional[Tensor] = None, return_mask: bool = False):
        if self.kind == "token":
            return token_cutoff(embeddings, self.ratio, self.training, mask=mask, return_mask=return_mask)
        if self.kind == "span":
            return span_cutoff(embeddings, self.ratio, self.training, mask=mask, return_mask=return_mask)
        return feature_cutoff(embeddings, self.ratio, self.training, return_mask=return_mask)

    def extra_repr(self) -> str:
        return f"kind={self.kind!r}, ratio={self.ratio:g}"
