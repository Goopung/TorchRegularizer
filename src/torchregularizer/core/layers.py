"""Layers whose weights are masked, and the tools that gate an existing model.

``MaskedLinear`` is an ``nn.Linear`` and ``MaskedConv2d`` an ``nn.Conv2d``: code
that looks for these types (weight initialisation, weight-decay groups,
checkpoints) keeps working, and the names of the weight and the bias in the
state dict do not change.
"""
from __future__ import annotations

import copy
import fnmatch
import warnings
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import Regularizer
from .mask_generator import InputGate, MaskGenerator, as_mask_generator

__all__ = [
    "MaskedLinear",
    "MaskedConv2d",
    "convert",
    "masked_layers",
    "gate_parameters",
    "weight_parameters",
    "param_groups",
    "penalty",
    "fold",
    "fixed_gate",
]

Selector = Union[None, str, Sequence[str], Callable[[str, nn.Module], bool]]
MaskSpec = Union[None, nn.Module, Callable[[str, nn.Module], Optional[nn.Module]]]


class _Masked:
    """What masked layers have in common (mixed into ``nn.Linear`` / ``nn.Conv2d``)."""

    mask: MaskGenerator
    _feature_dim: int = -1

    def _init_mask(self, mask: Union[None, nn.Module], activation: Optional[Callable[[Tensor], Tensor]]) -> None:
        self.mask = as_mask_generator(mask)
        if self.mask.bound:
            raise ValueError(
                "this mask generator already belongs to another layer; build one generator per layer "
                "(convert() does this for you)")
        self.activation = activation
        self._fixed: Union[None, float, Tensor] = None
        self._probe: Optional[Callable[[Tensor, Tensor], Tensor]] = None
        self.mask.bind(self.weight, self._feature_dim)

    def _op(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:  # type: ignore[override]
        if self._fixed is not None:
            fixed = torch.as_tensor(self._fixed, dtype=self.weight.dtype, device=self.weight.device)
            x = self.mask.fixed_input(x)
            out = self._op(x, self.weight * fixed, self.mask.fixed_bias(self.bias, fixed))
            if self._probe is not None:
                # the analysis tools read the input and the pre-activation of the layer here; the probe
                # returns the tensor to pass on, so that later in-place operations cannot touch its record
                out = self._probe(x, out)
            return out if self.activation is None else self.activation(out)
        return self.mask(x, self.weight, self.bias, self._op, self.activation)

    def reference_scale(self, keep: float) -> Tensor:
        """Inference multiplier of the uniform control of this layer with keep probability ``keep``."""
        return self.mask.reference_scale(self.weight, keep)

    @torch.no_grad()
    def keep_probability(self) -> Tensor:
        """Equivalent keep probability of every connection, with the shape of the weight."""
        return self.mask.keep_probability(self.weight).expand(self.weight.shape).clone()

    @torch.no_grad()
    def expected_mask(self) -> Tensor:
        """The mask the layer uses at inference, with the shape of the weight."""
        return self.mask.expected(self.weight).expand(self.weight.shape).clone()

    @torch.no_grad()
    def effective_weight(self) -> Tensor:
        """The weight the layer uses at inference (the gate folded into the weight)."""
        return self.weight * self.mask.expected(self.weight)

    def penalty(self) -> Optional[Tensor]:
        """Auxiliary loss of the gate of this layer, or ``None``."""
        return self.mask.penalty(self.weight)


class MaskedLinear(_Masked, nn.Linear):
    """``nn.Linear`` whose weight is multiplied by the mask of a :class:`MaskGenerator`.

    Parameters
    ----------
    in_features, out_features, bias:
        As in ``nn.Linear``.
    mask:
        A mask generator, an activation-level regularizer (applied to the input
        of the layer), or ``None`` for no regularization.
    activation:
        Optional activation applied to the output.  Only needed for methods whose
        inference rule involves the non-linearity, such as DropConnect in its
        original form; otherwise apply the activation outside as usual.
    """

    _feature_dim = -1

    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 mask: Union[None, nn.Module] = None,
                 activation: Optional[Callable[[Tensor], Tensor]] = None,
                 device=None, dtype=None) -> None:
        nn.Linear.__init__(self, in_features, out_features, bias=bias, device=device, dtype=dtype)
        self._init_mask(mask, activation)

    def _op(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return F.linear(x, weight, bias)

    def extra_repr(self) -> str:
        return nn.Linear.extra_repr(self)


class MaskedConv2d(_Masked, nn.Conv2d):
    """``nn.Conv2d`` whose weight is multiplied by the mask of a :class:`MaskGenerator`.

    Connection-level generators mask single kernel entries.  Unit-level
    generators act on the input channels and need ``groups == 1``.  The analysis
    tools of :mod:`torchregularizer.analysis` cover linear layers only.
    """

    _feature_dim = 1

    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, dilation=1,
                 groups: int = 1, bias: bool = True, padding_mode: str = "zeros",
                 mask: Union[None, nn.Module] = None,
                 activation: Optional[Callable[[Tensor], Tensor]] = None,
                 device=None, dtype=None) -> None:
        nn.Conv2d.__init__(self, in_channels, out_channels, kernel_size, stride=stride, padding=padding,
                           dilation=dilation, groups=groups, bias=bias, padding_mode=padding_mode,
                           device=device, dtype=dtype)
        if groups != 1 and isinstance(as_mask_generator(mask), InputGate):
            raise NotImplementedError("unit-level gates on grouped convolutions are not supported")
        self._init_mask(mask, activation)

    def _op(self, x: Tensor, weight: Tensor, bias: Optional[Tensor]) -> Tensor:
        return self._conv_forward(x, weight, bias)

    def extra_repr(self) -> str:
        return nn.Conv2d.extra_repr(self)


MaskedLayer = Union[MaskedLinear, MaskedConv2d]


# --------------------------------------------------------------------------- selection
def _matches(selector: Selector, name: str, module: nn.Module, default: bool) -> bool:
    if selector is None:
        return default
    if callable(selector):
        return bool(selector(name, module))
    patterns = [selector] if isinstance(selector, str) else list(selector)
    return any(fnmatch.fnmatchcase(name, pattern) for pattern in patterns)


def _make_mask(spec: MaskSpec, name: str, module: nn.Module) -> Union[None, nn.Module, bool]:
    """Build the mask for one layer; ``False`` means 'leave this layer alone'."""
    if spec is None:
        return None
    if isinstance(spec, nn.Module):
        if isinstance(spec, MaskGenerator) and spec.bound:
            raise ValueError("the prototype mask is already attached to a layer; pass a fresh one")
        return copy.deepcopy(spec)
    if callable(spec):
        made = spec(name, module)
        return False if made is None else made
    raise TypeError("mask must be a module (used as a prototype), a callable (name, layer) -> module, or None")


def _masked_copy(module: nn.Module, mask: Union[None, nn.Module]) -> MaskedLayer:
    """A masked layer that shares the parameters of ``module``."""
    activation = getattr(module, "activation", None) if isinstance(module, _Masked) else None
    if isinstance(module, nn.Linear):
        new: MaskedLayer = MaskedLinear(module.in_features, module.out_features, bias=module.bias is not None,
                                        mask=None, activation=activation,
                                        device=module.weight.device, dtype=module.weight.dtype)
    elif isinstance(module, nn.Conv2d):
        new = MaskedConv2d(module.in_channels, module.out_channels, module.kernel_size, stride=module.stride,
                           padding=module.padding, dilation=module.dilation, groups=module.groups,
                           bias=module.bias is not None, padding_mode=module.padding_mode,
                           mask=None, activation=activation,
                           device=module.weight.device, dtype=module.weight.dtype)
    else:  # pragma: no cover - guarded by the caller
        raise TypeError(f"cannot mask a {type(module).__name__}")
    new.weight = module.weight
    new.bias = module.bias
    generator = as_mask_generator(mask)
    if isinstance(generator, InputGate) and isinstance(new, MaskedConv2d) and new.groups != 1:
        raise NotImplementedError("unit-level gates on grouped convolutions are not supported")
    generator.to(device=module.weight.device)
    generator.bind(new.weight, new._feature_dim)
    generator.to(device=module.weight.device)
    new.mask = generator
    new.train(module.training)
    return new


def convert(model: nn.Module, mask: MaskSpec, *, include: Selector = None, exclude: Selector = None,
            types: Tuple[type, ...] = (nn.Linear,)) -> nn.Module:
    """Gate the selected layers of ``model`` and return the model.

    Every selected ``nn.Linear`` (and ``nn.Conv2d`` if listed in ``types``) is
    replaced by a masked layer that *shares its parameters*, so pretrained
    weights are kept and the keys of the weights in the state dict do not change.
    Layers that are already masked get the new mask.

    Parameters
    ----------
    model:
        The network; it is modified in place.
    mask:
        A module used as a prototype (it is deep-copied for every layer), or a
        callable ``(name, layer) -> module`` that may return ``None`` to leave a
        layer alone, or ``None`` to remove the regularization of the selected
        layers.
    include, exclude:
        Which layers to gate, by qualified name: a glob pattern, a list of
        patterns, or a callable ``(name, layer) -> bool``.  ``exclude`` wins.
    types:
        Layer types to consider.

    Notes
    -----
    Linear layers inside ``nn.MultiheadAttention`` are skipped, because that
    module reads their weights directly and would ignore the mask.
    """
    if isinstance(model, types) and isinstance(model, (nn.Linear, nn.Conv2d)):
        made = _make_mask(mask, "", model)
        return model if made is False else _masked_copy(model, made)

    inside_attention = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.MultiheadAttention):
            for child_name, _ in module.named_modules():
                if child_name:
                    inside_attention.add(f"{name}.{child_name}" if name else child_name)

    skipped: List[str] = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if not isinstance(child, types) or not isinstance(child, (nn.Linear, nn.Conv2d)):
                continue
            name = f"{parent_name}.{child_name}" if parent_name else child_name
            if not _matches(include, name, child, True) or _matches(exclude, name, child, False):
                continue
            if name in inside_attention:
                skipped.append(name)
                continue
            if isinstance(child, nn.modules.lazy.LazyModuleMixin):
                skipped.append(name)
                continue
            made = _make_mask(mask, name, child)
            if made is False:
                continue
            setattr(parent, child_name, _masked_copy(child, made))
    if skipped:
        warnings.warn(
            "not gated (inside nn.MultiheadAttention, or lazy): " + ", ".join(skipped), stacklevel=2)
    return model


def masked_layers(model: nn.Module) -> Iterator[Tuple[str, MaskedLayer]]:
    """Yield ``(name, layer)`` for every masked layer of ``model``."""
    for name, module in model.named_modules():
        if isinstance(module, _Masked):
            yield name, module  # type: ignore[misc]


# -------------------------------------------------------------------------- parameters
def gate_parameters(model: nn.Module) -> List[nn.Parameter]:
    """Trainable parameters that belong to gates and regularizers, not to the network."""
    seen: Dict[int, nn.Parameter] = {}
    for module in model.modules():
        if isinstance(module, (MaskGenerator, Regularizer)):
            for param in module.parameters():
                seen.setdefault(id(param), param)
    return list(seen.values())


def weight_parameters(model: nn.Module) -> List[nn.Parameter]:
    """All parameters of ``model`` except those of gates and regularizers."""
    gates = {id(p) for p in gate_parameters(model)}
    return [p for p in model.parameters() if id(p) not in gates]


def param_groups(model: nn.Module, *, gate_lr: Optional[float] = None,
                 gate_weight_decay: Optional[float] = 0.0) -> List[dict]:
    """Parameter groups for an optimizer: the network, then the gates.

    Gate parameters usually want their own learning rate and no weight decay.
    Options left at
    ``None`` fall back to the defaults of the optimizer.
    """
    groups: List[dict] = [{"params": weight_parameters(model)}]
    gates = gate_parameters(model)
    if gates:
        group: dict = {"params": gates}
        if gate_lr is not None:
            group["lr"] = gate_lr
        if gate_weight_decay is not None:
            group["weight_decay"] = gate_weight_decay
        groups.append(group)
    return groups


def penalty(model: nn.Module) -> Tensor:
    """Sum of the auxiliary losses of all gates and regularizers of ``model``.

    Add it to the task loss with the weight the method asks for (see the method
    cards: for a KL term this is usually ``1 / N`` with ``N`` the size of the
    training set, times an annealing factor).  Returns a zero that carries no
    gradient when no method has an auxiliary loss.
    """
    total: Optional[Tensor] = None
    owned = set()
    for module in model.modules():
        if isinstance(module, _Masked):
            if isinstance(module.mask, InputGate):
                owned.add(id(module.mask.module))
            term = module.penalty()
            if term is not None:
                total = term if total is None else total + term
    for module in model.modules():
        if isinstance(module, Regularizer) and id(module) not in owned:
            term = module.penalty()
            if term is not None:
                total = term if total is None else total + term
    if total is None:
        try:
            ref = next(model.parameters())
            return ref.new_zeros(())
        except StopIteration:
            return torch.zeros(())
    return total


# ------------------------------------------------------------------------- deployment
def fold(model: nn.Module, *, inplace: bool = False) -> nn.Module:
    """Fold every gate into its weight and return a network of plain layers.

    The result computes what the gated network computes at inference and has the
    size and the cost of the unregularized network.  Gates whose inference rule
    depends on the input cannot be folded and raise an error.
    """
    if not inplace:
        model = copy.deepcopy(model)

    def plain(layer: MaskedLayer) -> nn.Module:
        if layer.mask.input_dependent or not getattr(layer.mask, "foldable", True):
            raise ValueError(
                f"{type(layer.mask).__name__} is random or depends on the input at inference and cannot be folded")
        if (layer.activation is not None and getattr(layer.mask, "mode", None) == "original"
                and getattr(layer.mask, "samples", 0) > 0):
            raise ValueError(
                "DropConnect in its original form averages sampled activations at inference; "
                "set samples=0 (mean inference) before folding")
        if isinstance(layer, MaskedLinear):
            new: nn.Module = nn.Linear(layer.in_features, layer.out_features, bias=layer.bias is not None,
                                       device=layer.weight.device, dtype=layer.weight.dtype)
        else:
            new = nn.Conv2d(layer.in_channels, layer.out_channels, layer.kernel_size, stride=layer.stride,
                            padding=layer.padding, dilation=layer.dilation, groups=layer.groups,
                            bias=layer.bias is not None, padding_mode=layer.padding_mode,
                            device=layer.weight.device, dtype=layer.weight.dtype)
        with torch.no_grad():
            was_training = layer.training
            layer.eval()
            fixed = layer._fixed
            if fixed is not None:
                weight = layer.weight * torch.as_tensor(fixed, dtype=layer.weight.dtype, device=layer.weight.device)
            else:
                weight = layer.effective_weight()
            new.weight.copy_(weight)
            if layer.bias is not None:
                new.bias.copy_(layer.mask.effective_bias(layer.bias) if hasattr(layer.mask, "effective_bias")
                               else layer.bias)
            layer.train(was_training)
        new.train(layer.training)
        if layer.activation is None:
            return new
        if isinstance(layer.activation, nn.Module):
            return nn.Sequential(new, copy.deepcopy(layer.activation))
        raise ValueError("a masked layer with a functional activation cannot be folded; use an nn.Module")

    if isinstance(model, _Masked):
        return plain(model)  # type: ignore[arg-type]
    for _, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, _Masked):
                setattr(parent, child_name, plain(child))  # type: ignore[arg-type]
    return model


@contextmanager
def fixed_gate(model: nn.Module, keep: Union[float, Tensor, Mapping[str, Union[float, Tensor]]]):
    """Temporarily replace every gate by a fixed, deterministic multiplier.

    Inside the ``with`` block every masked layer computes ``(keep * W) x + b`` in
    training and in evaluation mode alike.  ``keep`` is one number for all
    layers or a mapping from layer names to numbers or tensors (layers that are
    not named keep their gate).  This is how the room and the alignment are
    measured "with the gate replaced by ``kappa_bar * 1``".

    The multiplier replaces the whole gate.  For the uniform control of a gate
    in its own scaling convention, which is ``W`` and not ``keep * W`` under
    inverted scaling, pass ``{name: layer.reference_scale(keep)}``; the analysis
    tools do this.
    """
    layers = dict(masked_layers(model))
    if isinstance(keep, Mapping):
        unknown = sorted(set(keep) - set(layers))
        if unknown:
            raise KeyError(f"not masked layers of this model: {unknown}")
        chosen = {name: keep[name] for name in keep}
    else:
        chosen = {name: keep for name in layers}
    previous = {name: layers[name]._fixed for name in chosen}
    try:
        for name, value in chosen.items():
            layers[name]._fixed = value
        yield model
    finally:
        for name, value in previous.items():
            layers[name]._fixed = value
