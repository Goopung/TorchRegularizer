"""Regularizers for attention and token sequences: DropKey, DropHead, PatchDropout."""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer, resolve_drop_rate
from ..core.registry import register
from .attention import (
    DropAttention,
    ExplicitDropout,
    drop_attention,
    explicit_dropout_attention,
    explicit_dropout_linear,
    explicit_dropout_mixed,
)

__all__ = ["DropKey", "DropHead", "PatchDropout", "SelfAttention", "drop_key", "drop_head", "patch_dropout",
           "drop_attention", "DropAttention", "explicit_dropout_linear", "explicit_dropout_attention",
           "explicit_dropout_mixed", "ExplicitDropout"]


def drop_key(logits: Tensor, p: float, training: bool = True) -> Tensor:
    """Mask attention logits before the softmax (DropKey; Li et al., CVPR 2023).

    Every query-key entry is masked independently with probability ``p``; a
    masked key gets no attention and the softmax renormalises over the others.
    Nothing is rescaled and evaluation is the identity.  Masked logits are set
    to the smallest finite number of their dtype, which has the effect of the
    ``-1e12`` of the paper's code and stays finite in half precision; a query
    whose keys are all masked attends uniformly.
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p}")
    if not training or p == 0.0:
        return logits
    masked = torch.rand_like(logits, dtype=torch.float32) < p
    return logits.masked_fill(masked, torch.finfo(logits.dtype).min)


@register
class DropKey(Regularizer):
    """DropKey as a module: apply it to the attention logits, then take the softmax.

    The paper recommends a drop ratio that *decreases* with depth and gives no
    formula for the per-layer values;
    :func:`torchregularizer.schedulers.depth_profile` builds such profiles.  It
    uses a base ratio of 0.3 in its ablations and 0.05 to 0.1 on ImageNet, and
    finds its block-structured variants worse than the random one implemented
    here.
    """

    info = MethodInfo(
        name="drop_key", title="DropKey", family="transformer", distribution="bernoulli", granularity="key",
        scaling="none; the softmax renormalises over the surviving keys",
        source="Li et al., CVPR 2023, arXiv:2208.02646",
        status="paper",
        notes="The mask is drawn per query-key entry and nothing is rescaled, as in the code listing of the "
              "paper. Masked logits are set to the smallest finite number of their dtype, not to -1e12.",
    )
    scaling = "none"
    #: It replaces logits by a very negative number; in front of a layer that would be an input, not a mask.
    usable_as_gate = False

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.1)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, logits: Tensor) -> Tensor:
        return drop_key(logits, self.p, self.training)

    def extra_repr(self) -> str:
        return f"p={self.p:g}"


def drop_head(x: Tensor, p: float, training: bool = True, per_sample: bool = True) -> Tensor:
    """Drop whole attention heads (DropHead; Zhou et al., 2020).

    ``x`` holds the outputs of the heads with shape ``batch x heads x ...``.
    Each head is dropped with probability ``p`` and the surviving heads are
    multiplied by ``heads / kept``.  If every head of an example is dropped, one
    head chosen at random is kept (the paper does not cover this case).
    """
    if not 0.0 <= p <= 1.0:
        raise ValueError(f"p must lie in [0, 1], got {p}")
    if not training or p == 0.0:
        return x
    if x.ndim < 2:
        raise ValueError("expected a tensor of shape batch x heads x ...")
    batch, heads = x.shape[0], x.shape[1]
    rows = batch if per_sample else 1
    keep = (torch.rand(rows, heads, device=x.device) >= p)
    empty = ~keep.any(dim=1)
    if bool(empty.any()):
        chosen = torch.randint(heads, (int(empty.sum()),), device=x.device)
        keep[empty.nonzero(as_tuple=True)[0], chosen] = True
    scale = heads / keep.sum(dim=1, keepdim=True).to(x.dtype)
    mask = (keep.to(x.dtype) * scale).reshape((rows, heads) + (1,) * (x.ndim - 2))
    return x * mask


@register
class DropHead(Regularizer):
    """DropHead as a module for per-head outputs of shape ``batch x heads x ...``.

    The paper pairs it with a V-shaped schedule of the rate over training
    (:class:`torchregularizer.schedulers.VShapeSchedule`), with a rate such as 0.2.
    """

    info = MethodInfo(
        name="drop_head", title="Scheduled DropHead", family="transformer", distribution="bernoulli",
        granularity="head", scaling="surviving heads multiplied by heads / kept",
        source="Zhou, Ge, Xu, Wei, Zhou, Findings of EMNLP 2020, arXiv:2004.13342",
        status="paper",
        notes="The paper does not say whether the mask is drawn per example (the default here) or per batch, "
              "nor what happens when all heads are dropped (here one head is kept). It writes Bernoulli(p) "
              "for the mask while calling p the dropout rate; p is the drop probability here.",
    )
    scaling = "inverted"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, per_sample: bool = True) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep, default=0.1)
        self.per_sample = bool(per_sample)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return drop_head(x, self.p, self.training, self.per_sample)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, per_sample={self.per_sample}"


def patch_dropout(x: Tensor, p: float, training: bool = True, num_prefix_tokens: int = 1,
                  ordered: bool = False) -> Tensor:
    """Keep a random subset of the patch tokens of every example (``batch x tokens x dim``, or more feature axes).

    ``max(1, int(tokens * (1 - p)))`` patch tokens are kept per example; the
    first ``num_prefix_tokens`` tokens (class token) are always kept.  The
    sequence gets shorter, which is what saves computation.
    """
    if not 0.0 <= p < 1.0:
        raise ValueError(f"p must lie in [0, 1), got {p}")
    if not training or p == 0.0:
        return x
    if x.ndim < 3:
        raise ValueError(f"patch_dropout expects tokens of shape (batch, tokens, ...), got {tuple(x.shape)}")
    prefix, tokens = x[:, :num_prefix_tokens], x[:, num_prefix_tokens:]
    batch, length = tokens.shape[0], tokens.shape[1]
    num_keep = max(1, int(length * (1.0 - p)))
    index = torch.argsort(torch.randn(batch, length, device=x.device), dim=-1)[:, :num_keep]
    if ordered:
        index = index.sort(dim=-1)[0]
    trailing = tuple(tokens.shape[2:])
    tokens = tokens.gather(1, index.reshape((batch, num_keep) + (1,) * len(trailing)).expand((-1, -1) + trailing))
    return torch.cat((prefix, tokens), dim=1) if num_prefix_tokens else tokens


@register
class PatchDropout(Regularizer):
    """Drop input patch tokens of a Vision Transformer during training (Liu et al., WACV).

    Apply it after the patch and position embeddings, so that the kept tokens
    carry their position; the class token is always kept.  All tokens are used
    at inference and nothing is rescaled.  The paper highlights keep rates of
    0.5 and 0.25.
    """

    info = MethodInfo(
        name="patch_dropout", title="PatchDropout", family="transformer",
        distribution="uniform subset of fixed size", granularity="token", scaling="none",
        source="Liu, Matsoukas, Strand, Azizpour, Smith, WACV, arXiv:2208.07220",
        status="native",
        notes="Same computation as timm.layers.PatchDropout; with the same seed the numbers agree. A fixed "
              "number of tokens is kept per example, as timm does; the paper says only that tokens are "
              "sampled uniformly without replacement.",
    )
    scaling = "none"

    def __init__(self, p: Optional[float] = None, *, keep: Optional[float] = None, num_prefix_tokens: int = 1,
                 ordered: bool = False) -> None:
        super().__init__()
        self.p = resolve_drop_rate(p, keep)
        if self.p >= 1.0:
            raise ValueError("p must be smaller than 1")
        self.num_prefix_tokens = int(num_prefix_tokens)
        self.ordered = bool(ordered)

    def keep_probability(self) -> Tensor:
        return torch.tensor(1.0 - self.p)

    def forward(self, x: Tensor) -> Tensor:
        return patch_dropout(x, self.p, self.training, self.num_prefix_tokens, self.ordered)

    def extra_repr(self) -> str:
        return f"p={self.p:g}, num_prefix_tokens={self.num_prefix_tokens}"


class SelfAttention(nn.Module):
    """A plain multi-head self-attention block with every attention regularizer of this module.

    A reference block for experiments and tests, not a tuned architecture.  The
    order is: logits -> DropKey -> softmax -> DropAttention -> attention dropout
    -> per-head outputs -> DropHead -> merge heads -> projection -> projection
    dropout.
    Its projections are ``nn.Linear`` layers, so
    :func:`torchregularizer.convert` can gate them.
    """

    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0, drop_key: float = 0.0, drop_head: float = 0.0,
                 drop_attention: float = 0.0, attention_window: int = 1) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.drop_key = DropKey(drop_key)
        self.drop_attention = DropAttention(drop_attention, attention_window)
        self.attn_drop = nn.Dropout(attn_drop)
        self.drop_head = DropHead(drop_head)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: Tensor) -> Tensor:
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        logits = (q * self.scale) @ k.transpose(-2, -1)
        attention = self.attn_drop(self.drop_attention(self.drop_key(logits).softmax(dim=-1)))
        heads = self.drop_head(attention @ v)
        out = heads.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj_drop(self.proj(out))
