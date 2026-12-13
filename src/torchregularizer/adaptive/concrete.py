"""Concrete Dropout: a learned dropout rate per layer (Gal, Hron, Kendall, NeurIPS 2017)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer
from ..core.registry import register

__all__ = ["ConcreteDropout", "concrete_regularizers"]


def concrete_regularizers(dataset_size: int, length_scale: float = 1e-4, precision: float = 1.0,
                          classification: bool = False) -> Tuple[float, float]:
    """Weight and dropout regularizer coefficients from the prior of the model.

    ``weight_regularizer = l^2 / (tau * N)`` and
    ``dropout_regularizer = 2 / (tau * N)``, with prior length-scale ``l``,
    model precision ``tau`` and dataset size ``N``; the reference code says that
    the factor of two is to be dropped for a cross-entropy loss.  The examples of
    the authors use ``l = 1e-4`` and ``tau = 1``.
    """
    if dataset_size <= 0:
        raise ValueError("dataset_size must be positive")
    weight = length_scale ** 2 / (precision * dataset_size)
    dropout = (1.0 if classification else 2.0) / (precision * dataset_size)
    return weight, dropout


@register
class ConcreteDropout(Regularizer):
    """Dropout with a drop probability ``p`` that is learned by gradient descent.

    The Bernoulli mask is replaced by its Concrete relaxation, which is
    differentiable in ``p``::

        z = sigmoid((logit(p) + logit(u)) / t),   u ~ Uniform(0, 1)     (drop indicator)
        y = x * (1 - z) / (1 - p)

    and the loss gets the regularizer of the reference implementation::

        weight_regularizer * sum(W^2) / (1 - p)  +  dropout_regularizer * K * (p log p + (1-p) log(1-p))

    where ``W`` is the weight of the layer that consumes the output and ``K``
    the number of its input features.  The second term is the negative entropy
    of the rate; it pushes ``p`` towards 1/2, and the weight term pushes it down.

    Parameters
    ----------
    weight_regularizer, dropout_regularizer:
        Coefficients of the two terms (defaults of the reference code); see
        :func:`concrete_regularizers` for how they follow from the dataset size.
    init_p:
        Initial drop probability (0.1 in the reference code).
    temperature:
        Temperature of the relaxation: 0.1 for dense inputs.  The reference code
        uses 2/3 for its channel-wise version, which is the default when
        ``channel_wise=True``.
    channel_wise:
        Drop whole channels (axis 1) with one noise value each, as the spatial
        version of the reference code does.

    Notes
    -----
    Used as the mask of a :class:`~torchregularizer.MaskedLinear`, the layer's
    weight and input size are found automatically and
    :func:`torchregularizer.penalty` returns the regularizer.  Used on its own,
    call ``penalty(weight)`` with the weight of the next layer.

    The reference Keras layer keeps the mask on at test time by default (Monte
    Carlo dropout).  Here evaluation mode is deterministic, as everywhere in
    PyTorch; use :func:`torchregularizer.mc_predict` for Monte Carlo prediction.
    """

    info = MethodInfo(
        name="concrete_dropout", title="Concrete Dropout", family="adaptive", distribution="relaxed-bernoulli",
        granularity="unit", scaling="inverted: output divided by 1 - p in training",
        source="Gal, Hron, Kendall, NeurIPS 2017 (Eq. 3, 5); reference code of yaringal/ConcreteDropout",
        status="paper+code",
        notes="The regularizer follows the reference code, which divides the weight term by 1 - p; Eq. 3 of the "
              "paper is written with the factor 1 - p on the other side. The weight term covers the kernel "
              "only, as in the Keras layer.",
    )
    distribution = "relaxed-bernoulli"
    scaling = "inverted"

    def __init__(self, weight_regularizer: float = 1e-6, dropout_regularizer: float = 1e-5, *,
                 init_p: float = 0.1, temperature: Optional[float] = None, channel_wise: bool = False,
                 eps: float = 1e-7) -> None:
        super().__init__()
        if not 0.0 < init_p < 1.0:
            raise ValueError("init_p must lie strictly between 0 and 1")
        self.weight_regularizer = float(weight_regularizer)
        self.dropout_regularizer = float(dropout_regularizer)
        self.channel_wise = bool(channel_wise)
        self._default_temperature = temperature is None
        self.temperature = float(temperature) if temperature is not None else (2.0 / 3.0 if channel_wise else 0.1)
        self.eps = float(eps)
        self.p_logit = nn.Parameter(torch.tensor(math.log(init_p) - math.log1p(-init_p)))
        self.input_dim: Optional[int] = None

    @property
    def p(self) -> Tensor:
        """Current drop probability (a tensor that carries the gradient)."""
        return torch.sigmoid(self.p_logit)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        self.input_dim = int(num_features)
        if feature_dim == 1 and not self.channel_wise:
            # in front of a convolution the natural unit is the channel
            self.channel_wise = True
            if self._default_temperature:
                self.temperature = 2.0 / 3.0

    def keep_probability(self) -> Tensor:
        return 1.0 - self.p.detach()

    def forward(self, x: Tensor) -> Tensor:
        if self.input_dim is None:
            self.input_dim = int(x.shape[1] if self.channel_wise else x.shape[-1])
        if not self.training:
            return x
        p = self.p
        if self.channel_wise:
            shape = tuple(x.shape[:2]) + (1,) * (x.ndim - 2)
            u = torch.rand(shape, dtype=x.dtype, device=x.device)
        else:
            u = torch.rand_like(x)
        eps = self.eps
        logit = (torch.log(p + eps) - torch.log(1.0 - p + eps) + torch.log(u + eps) - torch.log(1.0 - u + eps))
        drop = torch.sigmoid(logit / self.temperature)
        return x * (1.0 - drop) / (1.0 - p)

    def penalty(self, weight: Optional[Tensor] = None) -> Optional[Tensor]:
        p = self.p
        input_dim = self.input_dim
        if input_dim is None and weight is not None:
            input_dim = int(weight.shape[1])
        if input_dim is None:
            raise RuntimeError("the input size is unknown; run a forward pass or pass the weight of the next layer")
        entropy = p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p)
        total = self.dropout_regularizer * input_dim * entropy
        if weight is not None:
            total = total + self.weight_regularizer * weight.pow(2).sum() / (1.0 - p)
        return total

    def extra_repr(self) -> str:
        return (f"p={float(self.p.detach()):.4g}, temperature={self.temperature:g}, "
                f"channel_wise={self.channel_wise}, "
                f"weight_regularizer={self.weight_regularizer:g}, dropout_regularizer={self.dropout_regularizer:g}")
