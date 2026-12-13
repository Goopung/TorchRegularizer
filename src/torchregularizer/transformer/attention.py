"""Regularizers of the attention weights and deterministic penalties for transformer layers:
DropAttention and Explicit Dropout."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, check_probability, resolve_drop_rate
from ..core.registry import register

__all__ = ["drop_attention", "DropAttention", "explicit_dropout_linear", "explicit_dropout_attention",
           "explicit_dropout_mixed", "ExplicitDropout"]


# ---------------------------------------------------------------------------- DropAttention
def drop_attention(attention: Tensor, p: float, window: int = 1, training: bool = True, *,
                   variant: str = "element", rescale: str = "normalized", share_heads: bool = False) -> Tensor:
    """DropAttention on a matrix of attention weights (Lin Zehui et al., 2019).

    ``attention`` holds the weights *after* the softmax, ``... x queries x keys``.

    ``variant="element"``
        drops single weights ``lambda_ij``, DropConnect on the attention matrix
        (the paper's DropAttention(e)).
    ``variant="column"``
        drops whole key columns, so that a value vector disappears for every
        query (DropAttention(c)).

    ``window`` drops spans of that many consecutive keys: a span starts at
    every position with probability ``p / window`` and covers the next
    ``window`` keys; spans may overlap and are cut at the end of the row.

    ``rescale="normalized"`` divides every row by its sum, so that the weights
    of a query still add up to one, the paper's replacement for the division
    by ``1 - p`` (``"inverted"``); ``"none"`` leaves the remaining weights as
    they are.  A row that would lose all its weights is left untouched.  The
    weights are returned unchanged when ``training`` is false.

    ``share_heads`` uses one mask for all heads of ``batch x heads x queries x keys``.
    """
    check_probability(p, "p")
    if window < 1:
        raise ValueError("window must be at least 1")
    if variant not in ("element", "column"):
        raise ValueError("variant must be 'element' or 'column'")
    if rescale not in ("normalized", "inverted", "none"):
        raise ValueError("rescale must be 'normalized', 'inverted' or 'none'")
    if attention.ndim < 2:
        raise ValueError("expected attention weights of shape ... x queries x keys")
    if not training or p == 0.0:
        return attention
    shape = list(attention.shape)
    if variant == "column":
        shape[-2] = 1
    if share_heads and attention.ndim >= 4:
        shape[-3] = 1
    keys = shape[-1]
    starts = torch.empty(shape, dtype=attention.dtype, device=attention.device).bernoulli_(min(p / window, 1.0))
    if window > 1:
        padded = F.pad(starts.reshape(-1, 1, keys), (window - 1, 0))
        starts = F.max_pool1d(padded, kernel_size=window, stride=1).reshape(shape)
    keep = 1.0 - starts
    dropped = attention * keep
    if rescale == "none":
        return dropped
    if rescale == "inverted":
        return dropped / (1.0 - p) if p < 1.0 else dropped
    total = dropped.sum(dim=-1, keepdim=True)
    empty = total <= 0
    return torch.where(empty, attention, dropped / total.masked_fill(empty, 1.0))


@register
class DropAttention(Regularizer):
    """:func:`drop_attention` as a module, applied between the softmax and the product with the values.

    The paper has no single default: its best settings per task lie between
    ``p = 0.2`` and ``0.5`` with windows of 1 to 3.
    """

    info = MethodInfo(
        name="drop_attention", title="DropAttention", family="transformer", distribution="bernoulli",
        granularity="attention weight, or key column; optionally in windows",
        scaling="every row renormalised to sum to one in training (or inverted); unchanged at inference",
        source="Lin Zehui, Pengfei Liu, Luyao Huang, Junkun Chen, Xipeng Qiu, Xuanjing Huang, arXiv:1907.11065 "
               "(Sec. 4, Algorithm 1)",
        status="paper",
        notes="Algorithm 1 as printed expands the zeros of a Bernoulli(p / w) mask, which would drop almost "
              "everything; p / w is used as the probability that a window starts, the stated intent. With "
              "overlapping windows the realised drop rate is 1 - (1 - p / w)^w, slightly below p. The paper "
              "does not say whether masks are shared between heads (independent by default), how a row with "
              "no remaining weight is treated (left untouched here), or give pseudo-code for the column "
              "variant.",
    )

    def __init__(self, p: Optional[float] = None, window: int = 1, *, keep: Optional[float] = None,
                 variant: str = "element", rescale: str = "normalized", share_heads: bool = False) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.2)
        self.window = int(window)
        self.variant, self.rescale, self.share_heads = variant, rescale, bool(share_heads)
        drop_attention(torch.zeros(1, 1), self.p, self.window, False, variant=variant, rescale=rescale)

    def keep_probability(self) -> Tensor:
        return torch.tensor((1.0 - min(self.p / self.window, 1.0)) ** self.window)

    def forward(self, attention: Tensor) -> Tensor:
        return drop_attention(attention, self.p, self.window, self.training, variant=self.variant,
                              rescale=self.rescale, share_heads=self.share_heads)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, window={self.window}, variant={self.variant!r}, rescale={self.rescale!r}"


# -------------------------------------------------------------------------- Explicit Dropout
def _per_sequence(value: Tensor) -> Tensor:
    return value.mean() if value.ndim else value


def explicit_dropout_linear(x: Tensor, weight: Tensor, p: float = 0.2, *, exact: bool = False) -> Tensor:
    """Explicit-dropout penalty of a linear map with dropout on its input.

    ``p^2 / 2 * |X W^T|_F^2`` for a layer input ``X`` of shape
    ``tokens x features`` and a weight ``out x features`` (Agrawal et al.,
    2026, Eq. 16 and 19: the value projection and the feed-forward layers).
    A batch ``batch x tokens x features`` is averaged over the batch.

    The paper's derivation replaces the second moment of the dropped part of
    the input, ``p^2 X^T X + p (1 - p) diag(X^T X)``, by its first term.
    ``exact=True`` adds the diagonal term,
    ``p (1 - p) / 2 * sum_j |x_j|^2 |w_j|^2`` over the input features ``j``.
    """
    check_probability(p, "p")
    projected = F.linear(x, weight)
    value = 0.5 * p * p * projected.pow(2).sum(dim=(-2, -1))
    if exact:
        value = value + 0.5 * p * (1.0 - p) * (x.pow(2).sum(dim=-2) * weight.pow(2).sum(dim=0)).sum(dim=-1)
    return _per_sequence(value)


def explicit_dropout_attention(x: Tensor, w_q: Tensor, w_k: Tensor, p: float = 0.2) -> Tensor:
    """Explicit-dropout penalty of the query (equivalently, the key) projection.

    ``p^2 / 2 * |X W_q^T W_k X^T|_F^2`` (Agrawal et al., 2026, Eq. 10-15).  The
    paper's terms for the queries and for the keys have the same value; add
    this function twice, with the two coefficients, to follow its Eq. 20.
    """
    check_probability(p, "p")
    q, k = F.linear(x, w_q), F.linear(x, w_k)
    gram = (q.transpose(-2, -1) @ q) * (k.transpose(-2, -1) @ k)
    return _per_sequence(0.5 * p * p * gram.sum(dim=(-2, -1)))


def explicit_dropout_mixed(attention: Tensor, x: Tensor, w_v: Tensor, p: float = 0.2) -> Tensor:
    """Explicit-dropout penalty for dropout after the attention mixing: ``p^2 / 2 * |A X W_v^T|_F^2`` (Eq. 17).

    ``attention`` is the matrix of attention weights ``tokens x tokens`` (with
    the same leading batch dimensions as ``x``).
    """
    check_probability(p, "p")
    mixed = attention @ F.linear(x, w_v)
    return _per_sequence(0.5 * p * p * mixed.pow(2).sum(dim=(-2, -1)))


@register
class ExplicitDropout(nn.Module):
    """Explicit Dropout: the regularization of dropout as deterministic penalties (Agrawal et al., 2026).

    No mask is sampled.  For every component of a transformer layer the
    expected effect of dropping its input is added to the loss as a penalty::

        reg = ExplicitDropout(p=0.2)
        loss = task + lam_ff * reg(x, ffn.weight)                       # feed-forward or value projection
        loss = loss + (lam_q + lam_k) * reg.attention(x, w_q, w_k)      # queries and keys
        loss = loss + lam_av * reg.mixed(attention, x, w_v)             # after the attention mixing

    The paper gives every component of every layer its own coefficient, chosen
    from {0.0001, 0.0005, 0.001, 0.005}, and uses the ratio ``p = 0.2``.
    """

    info = MethodInfo(
        name="explicit_dropout", title="Explicit Dropout", family="transformer", distribution="none",
        granularity="input of a projection of a transformer layer", scaling="not applicable",
        source="Agrawal, Oleksiienko, Iosifidis, arXiv:2604.20505 (Eq. 10-22)",
        status="paper",
        notes="The penalties use the full projection matrices, as the equations are written; how "
              "they split over attention heads, how a batch is reduced (averaged here) and whether gradients "
              "pass through the input are not specified (they do here). The paper's derivation keeps p^2 on "
              "the diagonal of the second moment where the exact value is p; exact=True in "
              "explicit_dropout_linear adds the missing term.",
    )

    def __init__(self, p: float = 0.2, *, exact: bool = False) -> None:
        super().__init__()
        self.p = check_probability(p, "p")
        self.exact = bool(exact)

    def forward(self, x: Tensor, weight: Tensor) -> Tensor:
        return explicit_dropout_linear(x, weight, self.p, exact=self.exact)

    def attention(self, x: Tensor, w_q: Tensor, w_k: Tensor) -> Tensor:
        return explicit_dropout_attention(x, w_q, w_k, self.p)

    def mixed(self, attention: Tensor, x: Tensor, w_v: Tensor) -> Tensor:
        return explicit_dropout_mixed(attention, x, w_v, self.p)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, exact={self.exact}"
