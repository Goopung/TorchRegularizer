"""Dropout with a learned noise law: Advanced Dropout, Beta-Bernoulli Dropout, Information Dropout,
and the Gaussian variational dropout of Kingma et al. with a shared noise level.

All of them act on activations and learn the parameters of their noise by
gradient descent.  Modules with one parameter per unit need the number of units:
pass ``num_features``, or let a masked layer bind it (``tr.convert`` and
``tr.MaskedLinear`` do).  Trainable parameters are never created lazily in a
forward pass, because an optimizer built earlier would not know them.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..core.base import MethodInfo, Regularizer
from ..core.registry import register
from .variational import kl_kingma

__all__ = ["AdvancedDropout", "BetaBernoulliDropout", "kumaraswamy_mean", "kumaraswamy_beta_kl",
           "InformationDropout", "GaussianVariationalDropout"]

_EULER = 0.5772156649015329


def _shaped(value: Tensor, x: Tensor, feature_dim: int) -> Tensor:
    shape = [1] * x.ndim
    shape[feature_dim % x.ndim] = -1
    return value.reshape(shape)


# ------------------------------------------------------------------------- Advanced Dropout
@register
class AdvancedDropout(Regularizer):
    """Advanced Dropout: a logit-normal mask whose parameters are computed from the input (Xie et al., 2021).

    The mask of every unit is ``m = sigmoid(mu + sigma * eps)``, ``eps ~ N(0, 1)``
    (the paper's Eq. 5 and 23), with one ``mu`` and one ``sigma`` for the whole
    layer.  They come from a small network on the input ``x`` of the layer (the
    "parametric prior", Eq. 13-16)::

        h     = Omega_h x + b_h                      (width: num_features // reduction)
        mu    = mean over the batch of  Omega_mu h + b_mu
        sigma = mean over the batch of  softplus(Omega_sigma h + b_sigma)

    In training the output is ``x * m / E[m]`` with the approximation
    ``E[m] ~ sigmoid(mu / sqrt(1 + pi * sigma^2 / 8))`` (Eq. 7), treated as a
    constant; at inference the module is the identity.  Place it in front of a
    linear layer, on activations whose last axis holds the features.

    Parameters
    ----------
    num_features:
        Number of input features.
    reduction:
        Ratio between the number of features and the width of ``h`` (16).
    init_mu, init_sigma:
        Initial values of ``b_mu`` and ``b_sigma`` (0 and 1.2).
    rescale:
        Divide by ``E[m]`` in training.  ``False`` gives the plain product
        ``x * m`` of the paper's Eq. 1.
    """

    info = MethodInfo(
        name="advanced_dropout", title="Advanced Dropout", family="adaptive", distribution="logit-normal",
        granularity="unit; one mean and one deviation per layer, computed from the mini-batch",
        scaling="output divided by the approximate mean of the mask in training; identity at inference",
        source="Xie, Ma, Lei, Zhang, Xue, Tan, Guo, IEEE TPAMI 2021, arXiv:2010.05244 (Eq. 5, 7, 13-16, 23); "
               "authors' code (PRIS-CV/AdvancedDropout)",
        status="paper+code",
        notes="No KL term: the paper writes its regularization term symbolically (Eq. 21) without a closed "
              "form or a prior on the weights, and the authors' code has none. The rescaling in training, the "
              "identity at inference, the width of h, the initial values and the placement in front of a "
              "linear layer follow the code; the paper puts the mask on the outputs of a layer and states "
              "no rescaling. The code writes 3.14 for pi. Because mu and sigma are batch means, the layer "
              "depends on the composition of the mini-batch. Dense inputs only.",
    )
    distribution = "logit-normal"
    input_dependent = True

    def __init__(self, num_features: Optional[int] = None, *, reduction: int = 16, init_mu: float = 0.0,
                 init_sigma: float = 1.2, rescale: bool = True) -> None:
        super().__init__()
        if reduction < 1:
            raise ValueError("reduction must be at least 1")
        self.reduction = int(reduction)
        self.init_mu, self.init_sigma = float(init_mu), float(init_sigma)
        self.rescale = bool(rescale)
        self.weight_h: Optional[Tensor] = None
        self.last_mu: Optional[Tensor] = None
        self.last_sigma: Optional[Tensor] = None
        if num_features is not None:
            self.bind_features(num_features)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        if feature_dim != -1:
            raise NotImplementedError("Advanced Dropout is implemented for dense inputs (features on the last axis)")
        if self.weight_h is not None:
            if self.weight_h.shape[1] != num_features:
                raise ValueError(f"the module was built for {self.weight_h.shape[1]} features, not {num_features}")
            return
        hidden = max(1, int(num_features) // self.reduction)
        self.weight_h = nn.Parameter(torch.rand(hidden, int(num_features)) * 0.01)
        self.bias_h = nn.Parameter(torch.rand(1) * 0.01)
        self.weight_mu = nn.Parameter(torch.rand(1, hidden) * 0.01)
        self.bias_mu = nn.Parameter(torch.full((1,), self.init_mu))
        self.weight_sigma = nn.Parameter(torch.rand(1, hidden) * 0.01)
        self.bias_sigma = nn.Parameter(torch.full((1,), self.init_sigma))

    def parameters_of_mask(self, x: Tensor):
        """``(mu, sigma)`` of the mask for the batch ``x``, as scalars that carry the gradient."""
        if self.weight_h is None:
            raise RuntimeError("the number of features is unknown; build the module with num_features")
        h = F.linear(x, self.weight_h, self.bias_h)
        mu = F.linear(h, self.weight_mu, self.bias_mu).mean()
        sigma = F.softplus(F.linear(h, self.weight_sigma, self.bias_sigma)).mean()
        return mu, sigma

    @staticmethod
    def expected_mask(mu: Tensor, sigma: Tensor) -> Tensor:
        """``E[m] ~ sigmoid(mu / sqrt(1 + pi * sigma^2 / 8))`` (the paper's Eq. 7)."""
        return torch.sigmoid(mu / torch.sqrt(1.0 + math.pi / 8.0 * sigma.pow(2)))

    def keep_probability(self) -> Optional[Tensor]:
        """Approximate mean of the mask on the last training batch (``None`` before the first)."""
        if self.last_mu is None:
            return None
        return self.expected_mask(self.last_mu, self.last_sigma)

    def rate(self) -> Optional[Tensor]:
        """The dropout rate ``1 - E[m]`` of the paper's Eq. 27, on the last training batch."""
        keep = self.keep_probability()
        return None if keep is None else 1.0 - keep

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x
        mu, sigma = self.parameters_of_mask(x)
        self.last_mu, self.last_sigma = mu.detach(), sigma.detach()
        out = x * torch.sigmoid(mu + sigma * torch.randn_like(x))
        if self.rescale:
            out = out / self.expected_mask(self.last_mu, self.last_sigma)
        return out

    def extra_repr(self) -> str:
        return f"reduction={self.reduction}, init_mu={self.init_mu:g}, init_sigma={self.init_sigma:g}"


# ------------------------------------------------------------------- Beta-Bernoulli Dropout
def kumaraswamy_mean(a: Tensor, b: Tensor) -> Tensor:
    """Mean of the Kumaraswamy(a, b) law: ``b * Gamma(1 + 1/a) * Gamma(b) / Gamma(1 + 1/a + b)``."""
    return torch.exp(torch.log(b) + torch.lgamma(1.0 + 1.0 / a) + torch.lgamma(b) - torch.lgamma(1.0 + 1.0 / a + b))


def kumaraswamy_beta_kl(a: Tensor, b: Tensor, alpha: float) -> Tensor:
    """``KL(Kumaraswamy(a, b) || Beta(alpha, 1))``, element-wise.

    ``(a - alpha) / a * (-gamma - digamma(b) - 1 / b) + log(a * b / alpha) - (b - 1) / b``
    with Euler's constant ``gamma`` (Lee et al., 2018, Eq. 16, where ``alpha``
    stands for their ``alpha / K``).  The expression is exact for a
    ``Beta(alpha, 1)`` prior.
    """
    return (a - alpha) / a * (-_EULER - torch.digamma(b) - 1.0 / b) + torch.log(a * b / alpha) - (b - 1.0) / b


@register
class BetaBernoulliDropout(Regularizer):
    """Beta-Bernoulli Dropout: a learned keep probability per unit under a sparsity-inducing prior.

    Every unit ``k`` has a keep probability ``pi_k`` with a ``Beta(alpha/K, 1)``
    prior, which favours ``pi_k`` near zero, and a Kumaraswamy posterior with
    parameters ``a_k, b_k`` (Lee et al., 2018, Eq. 11-13).  In training
    ``pi_k = (1 - u^(1/b_k))^(1/a_k)`` is sampled once per forward pass and the
    mask of every example is the relaxed Bernoulli variable
    ``z = sigmoid((logit(pi_k) + logit(u')) / temperature)`` (Eq. 14-15); the
    output is ``x * z``.  At inference the output is ``x * E[pi_k]`` and units
    with ``E[pi_k]`` below ``prune_threshold`` are removed (Eq. 18-19).

    :meth:`penalty` is the KL divergence summed over the units (Eq. 16).  The
    paper's objective per example is
    ``loss + gamma * penalty / N`` with ``N`` the size of the training set and
    a trade-off ``gamma`` from {1, 2, 4, 6, 8}.

    Parameters
    ----------
    num_features:
        Number of units (channels for feature maps, with ``feature_dim=1``).
    alpha:
        The prior parameter ``alpha / K`` (``1e-4`` in the paper).
    temperature:
        Temperature of the relaxation (0.1 in the paper).
    init_a, init_b:
        Initial posterior parameters.  ``a = b = 1`` is the uniform law, with
        mean 0.5; with ``b = 1`` the mean is ``a / (a + 1)``.
    prune_threshold:
        Units with ``E[pi]`` below it are zero at inference (``1e-3``).
    """

    info = MethodInfo(
        name="beta_bernoulli_dropout", title="Beta-Bernoulli Dropout", family="adaptive",
        distribution="relaxed-bernoulli with a Kumaraswamy keep probability", granularity="unit or channel",
        scaling="expectation: unscaled relaxed mask in training, the mean keep probability at inference",
        source="Lee, Kim, Yoon, Lee, Yang, Hwang, arXiv:1805.10896 (Eq. 11-19)",
        status="paper",
        notes="The input-dependent version of the paper (dependent Beta-Bernoulli dropout, Eq. 20-25) is not "
              "implemented: its clamp constant and the estimates of the input statistics are not specified. "
              "The paper gives no initial values of a and b; the uniform law is this library's choice. The "
              "paper trains from a pre-trained network.",
    )
    distribution = "relaxed-bernoulli"
    scaling = "expectation"

    def __init__(self, num_features: Optional[int] = None, *, alpha: float = 1e-4, temperature: float = 0.1,
                 init_a: float = 1.0, init_b: float = 1.0, prune_threshold: Optional[float] = 1e-3,
                 feature_dim: int = -1, eps: float = 1e-6) -> None:
        super().__init__()
        if alpha <= 0 or temperature <= 0 or init_a <= 0 or init_b <= 0:
            raise ValueError("alpha, temperature, init_a and init_b must be positive")
        self.alpha, self.temperature = float(alpha), float(temperature)
        self.init_a, self.init_b = float(init_a), float(init_b)
        self.prune_threshold = prune_threshold
        self.feature_dim = int(feature_dim)
        self.eps = float(eps)
        self.log_a: Optional[Tensor] = None
        self.log_b: Optional[Tensor] = None
        if num_features is not None:
            self.bind_features(num_features, feature_dim)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        if self.log_a is not None:
            if self.log_a.numel() != num_features:
                raise ValueError(f"the module was built for {self.log_a.numel()} units, not {num_features}")
            return
        self.feature_dim = int(feature_dim)
        self.log_a = nn.Parameter(torch.full((int(num_features),), math.log(self.init_a)))
        self.log_b = nn.Parameter(torch.full((int(num_features),), math.log(self.init_b)))

    def _ab(self):
        if self.log_a is None:
            raise RuntimeError("the number of units is unknown; build the module with num_features")
        return torch.exp(self.log_a), torch.exp(self.log_b)

    def expected_keep(self) -> Tensor:
        """``E[pi_k]`` of every unit (carries the gradient)."""
        return kumaraswamy_mean(*self._ab())

    def keep_probability(self) -> Tensor:
        return self.expected_keep().detach()

    def inference_scale(self) -> Tensor:
        keep = self.expected_keep().detach()
        if self.prune_threshold is not None:
            keep = keep * (keep >= self.prune_threshold).to(keep.dtype)
        return keep

    def sparsity(self) -> float:
        """Fraction of units that are removed at inference."""
        if self.prune_threshold is None:
            return 0.0
        return (self.expected_keep().detach() < self.prune_threshold).to(torch.float32).mean().item()

    def penalty(self, weight: Optional[Tensor] = None) -> Tensor:
        a, b = self._ab()
        return kumaraswamy_beta_kl(a, b, self.alpha).sum()

    def forward(self, x: Tensor) -> Tensor:
        if not self.training:
            return x * _shaped(self.inference_scale().to(x.dtype), x, self.feature_dim)
        a, b = self._ab()
        eps = self.eps
        u = torch.rand_like(a).clamp(eps, 1.0 - eps)
        pi = (1.0 - u.pow(1.0 / b)).pow(1.0 / a).clamp(eps, 1.0 - eps)
        dim = self.feature_dim % x.ndim
        shape = [x.shape[0]] + [1] * (x.ndim - 1)
        shape[dim] = x.shape[dim]
        noise = torch.rand(shape, dtype=x.dtype, device=x.device).clamp(eps, 1.0 - eps)
        logit = _shaped(torch.log(pi) - torch.log1p(-pi), x, self.feature_dim) + torch.log(noise) - torch.log1p(-noise)
        return x * torch.sigmoid(logit / self.temperature)

    def extra_repr(self) -> str:
        units = "unbound" if self.log_a is None else self.log_a.numel()
        return f"units={units}, alpha={self.alpha:g}, temperature={self.temperature:g}"


# ---------------------------------------------------------------------- Information Dropout
@register
class InformationDropout(Regularizer):
    """Information Dropout for rectified activations (Achille & Soatto, 2018).

    The activations ``f(x)`` are multiplied by log-normal noise whose scale
    depends on the input: ``z = eps * f(x)``, ``log eps ~ N(0, alpha(x)^2)``.
    With a log-uniform prior on the activations, the KL term of an active unit
    is ``-log alpha(x)`` up to a constant, so the loss
    ``task + beta * penalty()`` trades accuracy against the amount of noise the
    representation tolerates; ``beta`` is tuned.

    ``alpha_net`` computes the noise scale from ``alpha_input`` (by default the
    activations themselves); its output must have the shape of the activations.
    The scale is squashed to ``(min_alpha, max_alpha)`` by a sigmoid; the paper
    constrains ``alpha(x) < 0.7`` without saying how.

    ::

        layer = nn.Linear(256, 128)
        info = InformationDropout(nn.Linear(256, 128))
        ...
        h = info(F.relu(layer(x)), alpha_input=x)
        loss = F.cross_entropy(head(h), y) + beta * info.penalty()

    :meth:`penalty` returns the KL term of the last training batch: summed over
    the units, averaged over the examples, with the constant chosen so that it
    is zero at the largest noise.  ``inference`` selects what evaluation mode
    does: ``"mean"`` removes the noise, ``"sample"`` keeps it; the paper
    reports both.
    """

    info = MethodInfo(
        name="information_dropout", title="Information Dropout", family="adaptive", distribution="log-normal",
        granularity="unit, with a noise scale computed from the input",
        scaling="none; the noise is removed at inference by default",
        source="Achille and Soatto, arXiv:1611.01353 (Sec. 6, Eq. 3, Proposition 2)",
        status="paper",
        notes="Only the case of rectified activations with a log-uniform prior; the softplus case with a "
              "log-normal prior is not implemented. The paper does not specify the network that computes "
              "alpha, how alpha is kept below 0.7, or the inference rule; the sigmoid squashing, the choice "
              "of the constant in the KL term and the default inference rule are this library's choices.",
    )
    distribution = "log-normal"
    input_dependent = True

    def __init__(self, alpha_net: nn.Module, *, max_alpha: float = 0.7, min_alpha: float = 1e-3,
                 active_only: bool = True, inference: str = "mean") -> None:
        super().__init__()
        if not 0.0 < min_alpha < max_alpha:
            raise ValueError("need 0 < min_alpha < max_alpha")
        if inference not in ("mean", "sample"):
            raise ValueError("inference must be 'mean' or 'sample'")
        self.alpha_net = alpha_net
        self.max_alpha, self.min_alpha = float(max_alpha), float(min_alpha)
        self.active_only = bool(active_only)
        self.inference = inference
        self.last_kl: Optional[Tensor] = None

    def alpha(self, alpha_input: Tensor) -> Tensor:
        """Noise scale ``alpha(x)`` in ``(min_alpha, max_alpha)``."""
        return self.min_alpha + (self.max_alpha - self.min_alpha) * torch.sigmoid(self.alpha_net(alpha_input))

    def penalty(self, weight: Optional[Tensor] = None) -> Optional[Tensor]:
        return self.last_kl

    def __getstate__(self):
        # The KL term of the last batch belongs to the graph of that batch.  A copy or a pickle of the module
        # starts without it, as a new module does; without this, copy.deepcopy fails after a forward pass.
        parent = getattr(super(), "__getstate__", None)
        state = dict(parent()) if parent is not None else self.__dict__.copy()
        state["last_kl"] = None
        return state

    def forward(self, activations: Tensor, alpha_input: Optional[Tensor] = None) -> Tensor:
        alpha = self.alpha(activations if alpha_input is None else alpha_input)
        if alpha.shape != activations.shape:
            raise ValueError("alpha_net must return a tensor of the shape of the activations")
        kl = -torch.log(alpha / self.max_alpha)
        if self.active_only:
            kl = kl * (activations.detach() != 0).to(kl.dtype)
        self.last_kl = kl.flatten(1).sum(dim=1).mean()
        if not self.training and self.inference == "mean":
            return activations
        return activations * torch.exp(alpha * torch.randn_like(activations))

    def extra_repr(self) -> str:
        return f"max_alpha={self.max_alpha:g}, min_alpha={self.min_alpha:g}, inference={self.inference!r}"


# ------------------------------------------------- Gaussian variational dropout (Kingma et al.)
@register
class GaussianVariationalDropout(Regularizer):
    """Gaussian dropout with a learned noise level (variational dropout of Kingma et al., 2015).

    The input of a layer is multiplied by ``N(1, alpha)`` noise, drawn per
    example and per unit, which is the paper's variant A: all weights leaving
    an input unit share one noise variable.  ``alpha`` is learned through the
    KL divergence to a log-uniform prior and kept at or below ``max_alpha``
    (the paper restricts ``alpha <= 1``, a dropout rate of 0.5).

    Parameters
    ----------
    num_features:
        Number of units, needed for ``sharing="unit"``.
    sharing:
        ``"layer"``: one ``alpha`` for the layer; ``"unit"``: one per unit.
    init_alpha:
        Initial noise variance; ``alpha = p / (1 - p)`` corresponds to a
        Bernoulli dropout rate ``p``.
    max_alpha:
        Upper bound of ``alpha`` during training.
    kl_scale:
        Factor on the KL term; the paper's variant "A2" divides it by 3.

    :meth:`penalty` returns ``kl_scale`` times the polynomial approximation of
    the paper (:func:`~torchregularizer.adaptive.kl_kingma`, defined up to a
    constant) summed over the noise variables: one per unit.  Per-weight noise
    with a noise level for every weight is
    :class:`~torchregularizer.VariationalDropout`.
    """

    info = MethodInfo(
        name="gaussian_variational_dropout", title="Variational Dropout (Gaussian, shared alpha)",
        family="adaptive", distribution="gaussian", granularity="unit",
        scaling="none in training (the noise has mean one); no noise at inference",
        source="Kingma, Salimans, Welling, NeurIPS 2015, arXiv:1506.02557 (Sec. 3.2-3.4)",
        status="paper",
        notes="Variant A (correlated weight noise) with alpha shared by the layer or learned per unit. How "
              "the KL term is counted for variant A, the parameterisation and initial value of alpha and the "
              "inference rule are not given in the paper; here the KL term is counted once per noise "
              "variable, alpha is the exponential of a free parameter, and inference uses no noise.",
    )
    distribution = "gaussian"

    def __init__(self, num_features: Optional[int] = None, *, sharing: str = "layer", init_alpha: float = 0.1,
                 max_alpha: float = 1.0, kl_scale: float = 1.0, feature_dim: int = -1) -> None:
        super().__init__()
        if sharing not in ("layer", "unit"):
            raise ValueError("sharing must be 'layer' or 'unit'")
        if not 0.0 < init_alpha <= max_alpha:
            raise ValueError("need 0 < init_alpha <= max_alpha")
        self.sharing = sharing
        self.init_alpha, self.max_alpha = float(init_alpha), float(max_alpha)
        self.kl_scale = float(kl_scale)
        self.feature_dim = int(feature_dim)
        self.num_units: Optional[int] = None
        self.log_alpha: Optional[Tensor] = None
        if sharing == "layer":
            self.log_alpha = nn.Parameter(torch.tensor(math.log(self.init_alpha)))
        if num_features is not None:
            self.bind_features(num_features, feature_dim)

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        self.feature_dim = int(feature_dim)
        self.num_units = int(num_features)
        if self.sharing == "unit" and self.log_alpha is None:
            self.log_alpha = nn.Parameter(torch.full((int(num_features),), math.log(self.init_alpha)))

    def _log_alpha(self) -> Tensor:
        if self.log_alpha is None:
            raise RuntimeError("the number of units is unknown; build the module with num_features")
        return self.log_alpha.clamp(max=math.log(self.max_alpha))

    def alpha(self) -> Tensor:
        """Current noise variance (detached)."""
        return torch.exp(self._log_alpha()).detach()

    def keep_probability(self) -> Tensor:
        return 1.0 / (1.0 + self.alpha())

    def penalty(self, weight: Optional[Tensor] = None) -> Tensor:
        log_alpha = self._log_alpha()
        if log_alpha.ndim:
            return self.kl_scale * kl_kingma(log_alpha).sum()
        if self.num_units is None:
            raise RuntimeError("the number of units is unknown; run a forward pass or pass num_features")
        return self.kl_scale * self.num_units * kl_kingma(log_alpha)

    def forward(self, x: Tensor) -> Tensor:
        dim = self.feature_dim % x.ndim
        if self.num_units is None:
            self.num_units = int(x.shape[dim])
        if not self.training:
            return x
        log_alpha = self._log_alpha()
        std = torch.exp(0.5 * log_alpha)
        if std.ndim:
            std = _shaped(std, x, self.feature_dim)
        return x * (1.0 + std * torch.randn_like(x))

    def extra_repr(self) -> str:
        return f"sharing={self.sharing!r}, init_alpha={self.init_alpha:g}, max_alpha={self.max_alpha:g}"
