"""Penalties and constraints on the weights and on derivatives of the network.

* this file: norms, group sparsity, soft orthogonality, weight-decay groups;
* :mod:`.spectral`: spectral norm regularization, the orthogonality regularizers,
  and the constraints applied after a step (max-norm, Parseval retraction,
  spectral projection);
* :mod:`.derivative`: Jacobian, input-gradient and Hessian penalties, and the
  kernel-based bounds;
* :mod:`.anchor`: L2-SP, the penalty towards pre-trained weights.

A penalty is a function ``model -> scalar tensor`` that is added to the loss.
Note the difference between an L2 *penalty* and *decoupled weight decay*: with
plain SGD they coincide, but with an adaptive optimizer such as Adam they do
not (Loshchilov & Hutter, ICLR 2019).  ``l2`` below is the penalty;
:func:`decay_groups` prepares the parameter groups for the decoupled form of
``torch.optim.AdamW``.  Report them under different names.
"""
from __future__ import annotations

import fnmatch
from typing import Callable, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

import torch
from torch import Tensor, nn

from ..core.layers import gate_parameters

__all__ = ["l1", "l2", "elastic_net", "group_lasso", "orthogonal", "decay_groups", "WeightPenalty",
           "spectral_norm_penalty", "SpectralNormPenalty", "spectral_projection_", "spectral_radius_schedule",
           "SpectralProjection", "max_norm_", "MaxNorm", "parseval_retraction_", "Parseval", "simplex_projection",
           "orthogonality", "OrthogonalityPenalty", "BigGANOrthogonality",
           "jacobian_penalty", "JacobianRegularizer", "input_gradient_penalty", "InputGradientPenalty",
           "hessian_penalty", "HessianPenalty", "perturbation_penalty", "RKHSLowerBound", "L2SP"]

Selector = Union[None, str, Sequence[str], Callable[[str, nn.Parameter], bool]]
Source = Union[nn.Module, Tensor, Iterable[Tensor]]


def _selected(model: nn.Module, include: Selector, exclude: Selector, weights_only: bool
              ) -> Iterator[Tuple[str, nn.Parameter]]:
    gates = {id(p) for p in gate_parameters(model)}
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in gates:
            continue
        if weights_only and param.ndim < 2:
            continue
        if include is not None and not _match(include, name, param):
            continue
        if exclude is not None and _match(exclude, name, param):
            continue
        yield name, param


def _match(selector: Selector, name: str, param: nn.Parameter) -> bool:
    if callable(selector):
        return bool(selector(name, param))
    patterns = [selector] if isinstance(selector, str) else list(selector)  # type: ignore[arg-type]
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _tensors(source: Source, include: Selector, exclude: Selector, weights_only: bool) -> List[Tensor]:
    if isinstance(source, nn.Module):
        return [p for _, p in _selected(source, include, exclude, weights_only)]
    if isinstance(source, Tensor):
        return [source]
    return list(source)


def _zero(source: Source) -> Tensor:
    if isinstance(source, nn.Module):
        for param in source.parameters():
            return param.new_zeros(())
    return torch.zeros(())


def l1(source: Source, *, include: Selector = None, exclude: Selector = None, weights_only: bool = True) -> Tensor:
    """Sum of absolute values of the selected parameters.

    ``source`` is a model, a tensor or an iterable of tensors.  For a model,
    biases and normalisation parameters (everything with fewer than two
    dimensions) are skipped unless ``weights_only=False``, and the parameters of
    gates are never included.
    """
    tensors = _tensors(source, include, exclude, weights_only)
    if not tensors:
        return _zero(source)
    return torch.stack([t.abs().sum() for t in tensors]).sum()


def l2(source: Source, *, include: Selector = None, exclude: Selector = None, weights_only: bool = True) -> Tensor:
    """Sum of squares of the selected parameters (no factor 1/2).

    ``loss + 0.5 * wd * l2(model)`` has the gradient ``wd * w``, which is what
    the ``weight_decay`` argument of ``torch.optim.SGD`` adds.
    """
    tensors = _tensors(source, include, exclude, weights_only)
    if not tensors:
        return _zero(source)
    return torch.stack([t.pow(2).sum() for t in tensors]).sum()


def elastic_net(source: Source, l1_ratio: float = 0.5, *, include: Selector = None, exclude: Selector = None,
                weights_only: bool = True) -> Tensor:
    """``l1_ratio * |w|_1 + (1 - l1_ratio) / 2 * |w|_2^2`` (Zou & Hastie, 2005, in the scikit-learn form)."""
    if not 0.0 <= l1_ratio <= 1.0:
        raise ValueError("l1_ratio must lie in [0, 1]")
    return (l1_ratio * l1(source, include=include, exclude=exclude, weights_only=weights_only)
            + 0.5 * (1.0 - l1_ratio) * l2(source, include=include, exclude=exclude, weights_only=weights_only))


def group_lasso(source: Source, groups: str = "output", *, include: Selector = None, exclude: Selector = None,
                scale_by_size: bool = True, eps: float = 0.0) -> Tensor:
    """Sum of the Euclidean norms of groups of weights (Yuan & Lin, 2006).

    ``groups="output"`` groups the incoming weights of every output unit
    (filter), ``"input"`` the outgoing weights of every input unit (channel).
    With ``scale_by_size`` every norm is multiplied by the square root of the
    group size, the usual correction for groups of different size.  ``eps`` is
    added under the square root; a small positive value keeps the gradient
    finite for groups that are exactly zero.
    """
    if groups not in ("output", "input"):
        raise ValueError("groups must be 'output' or 'input'")
    tensors = [t for t in _tensors(source, include, exclude, True) if t.ndim >= 2]
    if not tensors:
        return _zero(source)
    total = []
    for weight in tensors:
        axis = 0 if groups == "output" else 1
        flat = weight.transpose(0, axis).reshape(weight.shape[axis], -1)
        norms = torch.sqrt(flat.pow(2).sum(dim=1) + eps)
        factor = flat.shape[1] ** 0.5 if scale_by_size else 1.0
        total.append(factor * norms.sum())
    return torch.stack(total).sum()


def orthogonal(source: Source, *, include: Selector = None, exclude: Selector = None) -> Tensor:
    """Soft orthogonality penalty ``|W W^T - I|_F^2`` summed over the selected weight matrices.

    Convolution kernels are flattened to ``out x (in * k * k)``.  For a matrix
    with more rows than columns the Gram matrix of the columns is used, so the
    penalty can reach zero.
    """
    tensors = [t for t in _tensors(source, include, exclude, True) if t.ndim >= 2]
    if not tensors:
        return _zero(source)
    total = []
    for weight in tensors:
        flat = weight.reshape(weight.shape[0], -1)
        if flat.shape[0] > flat.shape[1]:
            flat = flat.t()
        gram = flat @ flat.t()
        eye = torch.eye(gram.shape[0], dtype=gram.dtype, device=gram.device)
        total.append((gram - eye).pow(2).sum())
    return torch.stack(total).sum()


def decay_groups(model: nn.Module, weight_decay: float, *, no_decay: Sequence[str] = (),
                 gate_lr: Optional[float] = None) -> List[dict]:
    """Parameter groups for decoupled weight decay (``torch.optim.AdamW``).

    Weights with two or more dimensions get ``weight_decay``; biases,
    normalisation parameters, parameters whose name matches a pattern of
    ``no_decay`` (for example ``"*pos_embed"``, ``"*cls_token"``) and the
    parameters of gates get none.  Gate parameters form their own group, which
    takes the learning rate ``gate_lr`` if given.
    """
    gates = gate_parameters(model)
    gate_ids = {id(p) for p in gates}
    decay, plain = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in gate_ids:
            continue
        skip = param.ndim < 2 or any(fnmatch.fnmatchcase(name, pattern) for pattern in no_decay)
        (plain if skip else decay).append(param)
    groups: List[dict] = []
    if decay:
        groups.append({"params": decay, "weight_decay": float(weight_decay)})
    if plain:
        groups.append({"params": plain, "weight_decay": 0.0})
    trainable_gates = [p for p in gates if p.requires_grad]
    if trainable_gates:
        group: dict = {"params": trainable_gates, "weight_decay": 0.0}
        if gate_lr is not None:
            group["lr"] = float(gate_lr)
        groups.append(group)
    return groups


class WeightPenalty(nn.Module):
    """A penalty with its coefficient as a module, for use in a config or a list of loss terms.

    ``WeightPenalty("l1", 1e-5)(model)`` returns ``1e-5 * l1(model)``.  ``kind``
    is ``"l1"``, ``"l2"``, ``"elastic_net"``, ``"group_lasso"`` or ``"orthogonal"``;
    further keyword arguments go to the penalty function.
    """

    _KINDS = {"l1": l1, "l2": l2, "elastic_net": elastic_net, "group_lasso": group_lasso, "orthogonal": orthogonal}

    def __init__(self, kind: str, coefficient: float, **options) -> None:
        super().__init__()
        if kind not in self._KINDS:
            raise ValueError(f"kind must be one of {sorted(self._KINDS)}")
        self.kind = kind
        self.coefficient = float(coefficient)
        self.options = options

    def forward(self, source: Source) -> Tensor:
        return self.coefficient * self._KINDS[self.kind](source, **self.options)

    def extra_repr(self) -> str:
        return f"{self.kind!r}, coefficient={self.coefficient:g}"


from .anchor import L2SP  # noqa: E402
from .derivative import (  # noqa: E402
    HessianPenalty,
    InputGradientPenalty,
    JacobianRegularizer,
    RKHSLowerBound,
    hessian_penalty,
    input_gradient_penalty,
    jacobian_penalty,
    perturbation_penalty,
)
from .spectral import (  # noqa: E402
    BigGANOrthogonality,
    MaxNorm,
    OrthogonalityPenalty,
    Parseval,
    SpectralNormPenalty,
    SpectralProjection,
    max_norm_,
    orthogonality,
    parseval_retraction_,
    simplex_projection,
    spectral_norm_penalty,
    spectral_projection_,
    spectral_radius_schedule,
)