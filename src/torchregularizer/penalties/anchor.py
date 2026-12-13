"""Penalties that anchor the weights to a starting point: L2-SP and its variants."""
from __future__ import annotations

import fnmatch
from typing import Dict, Optional, Sequence

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo
from ..core.registry import register
from . import Selector, _selected

__all__ = ["L2SP"]


@register
class L2SP(nn.Module):
    """L2-SP: weight decay towards the pre-trained weights instead of towards zero (Li et al., ICML 2018).

    Build it from the pre-trained model *before* fine-tuning starts; it stores
    a copy of the weights as the starting point ``w0``::

        penalty = L2SP(model, alpha=0.1, novel=["fc.*"])
        ...
        loss = criterion(model(x), y) + penalty()

    The value is ``alpha / 2 * |w_S - w0_S|^2 + beta / 2 * |w_new|^2`` (the
    paper's Eq. 3), where ``S`` is the part of the network that was
    pre-trained and the rest, named by ``novel``, is the new part, which gets
    ordinary weight decay.

    Parameters
    ----------
    alpha, beta:
        The two coefficients.  The paper reports ``beta = 0.01`` throughout and
        an ``alpha`` that differs between experiments (its Fig. 1 scans 0.001
        to 1).
    novel:
        Glob patterns of the names of the new parameters (``"fc.*"``,
        ``"classifier.*"``).
    norm:
        ``"l2"`` (L2-SP), ``"l1"`` for L1-SP, ``alpha * |w - w0|_1`` (Eq. 5), or
        ``"group"`` for GL-SP, ``alpha * sum_g sqrt(p_g) * |w_g - w0_g|_2`` over
        the incoming weights of every output unit, ``p_g`` their number
        (Eq. 6).
    fisher:
        Optional dictionary from parameter names to non-negative weights of the
        same shape (the diagonal of the Fisher information estimated on the
        source task), which turns ``"l2"`` and ``"group"`` into the paper's
        L2-SP-Fisher (Eq. 4) and GL-SP-Fisher.
    weights_only:
        Skip parameters with fewer than two dimensions (biases, normalisation
        parameters).
    """

    info = MethodInfo(
        name="l2_sp", title="L2-SP", family="penalty", distribution="none",
        granularity="distance of the weights from their pre-trained values", scaling="not applicable",
        source="Li, Grandvalet, Davoine, ICML 2018, arXiv:1802.01483 (Eq. 3-6)",
        status="paper",
        notes="The paper does not say whether biases and normalisation parameters belong to the anchored "
              "part; by default they are left out (weights_only=True). The Fisher weights are not estimated "
              "here; pass them in.",
    )

    def __init__(self, model: nn.Module, alpha: float, beta: float = 0.01, *, novel: Sequence[str] = (),
                 norm: str = "l2", fisher: Optional[Dict[str, Tensor]] = None, include: Selector = None,
                 exclude: Selector = None, weights_only: bool = True) -> None:
        super().__init__()
        if norm not in ("l2", "l1", "group"):
            raise ValueError("norm must be 'l2', 'l1' or 'group'")
        if fisher is not None and norm == "l1":
            raise ValueError("the Fisher weights are defined for norm='l2' and norm='group'")
        self._model = [model]
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.norm = norm
        self.novel = [novel] if isinstance(novel, str) else list(novel)
        self.anchored, self.new = [], []
        for name, param in _selected(model, include, exclude, weights_only):
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in self.novel):
                self.new.append(name)
                continue
            index = len(self.anchored)
            self.anchored.append(name)
            self.register_buffer(f"start{index}", param.detach().clone())
            if fisher is not None:
                if name not in fisher:
                    raise KeyError(f"fisher has no entry for {name!r}")
                self.register_buffer(f"fisher{index}", fisher[name].detach().to(param).clone())
        self.has_fisher = fisher is not None

    def forward(self) -> Tensor:
        params = dict(self._model[0].named_parameters())
        terms = []
        for index, name in enumerate(self.anchored):
            difference = params[name] - getattr(self, f"start{index}")
            weight = getattr(self, f"fisher{index}") if self.has_fisher else None
            if self.norm == "l1":
                terms.append(self.alpha * difference.abs().sum())
                continue
            squared = difference.pow(2) if weight is None else weight * difference.pow(2)
            if self.norm == "l2":
                terms.append(0.5 * self.alpha * squared.sum())
            else:
                groups = squared.reshape(squared.shape[0], -1) if squared.ndim >= 2 else squared.reshape(1, -1)
                # the tiny constant keeps the gradient finite at the starting point, where the norm is zero
                norms = torch.sqrt(groups.sum(dim=1) + torch.finfo(groups.dtype).tiny)
                terms.append(self.alpha * (groups.shape[1] ** 0.5) * norms.sum())
        for name in self.new:
            terms.append(0.5 * self.beta * params[name].pow(2).sum())
        if not terms:
            for param in self._model[0].parameters():
                return param.new_zeros(())
            return torch.zeros(())
        return torch.stack(terms).sum()

    def extra_repr(self) -> str:
        return (f"alpha={self.alpha:g}, beta={self.beta:g}, norm={self.norm!r}, anchored={len(self.anchored)}, "
                f"new={len(self.new)}")
