"""The unified masking framework.

Every method that perturbs the weights of a layer multiplicatively can be written
as::

    W~ = W * M,        M ~ D(theta)

and the methods differ in the law ``D`` of the mask, in what one mask entry
switches (a connection or all connections of an input unit), in where the
parameters ``theta`` come from (fixed, learned, read off the weights or the
gradients) and in how training and inference are made to agree.  A
:class:`MaskGenerator` answers exactly these questions, and
:class:`~torchregularizer.core.layers.MaskedLinear` does the rest.

Terminology.  The vector of keep probabilities of all connections is called the
*gate* and written ``kappa``.  Its
mean is the *scale* of the gate, its deviation from the mean the *allocation*.

Scaling conventions.  ``scaling="expectation"`` is the convention of the
original Dropout and DropConnect papers: the mask is applied as it
is during training and replaced by its expectation at inference, so the layer
uses ``kappa * W``.  ``scaling="inverted"`` is the convention of
``torch.nn.Dropout``: the mask is divided by the keep probability during
training and the layer uses ``W`` at inference.  For a uniform gate the two
describe the same family of functions (rescale ``W`` by ``kappa``), but they
differ in what weight decay, initialisation and the learning rate mean, so a
gate and its scale-matched control must use the same one.
"""
from __future__ import annotations

import inspect
from typing import Callable, Optional, Union

import torch
from torch import Tensor, nn

from .base import MethodInfo, Regularizer
from .registry import register

__all__ = ["MaskGenerator", "NoDrop", "FixedGate", "InputGate", "as_mask_generator", "straight_through"]

Op = Callable[[Tensor, Tensor, Optional[Tensor]], Tensor]


def straight_through(keep: Tensor) -> Tensor:
    """Sample ``M ~ Bernoulli(keep)`` with the straight-through gradient ``dM/dkeep = 1``.

    The forward value is the hard sample; the backward pass treats the mask as
    ``keep``, which matches the derivative of the expected masked pre-activation
    (Bengio et al., 2013).
    """
    hard = torch.bernoulli(keep.detach())
    return hard + keep - keep.detach()


class MaskGenerator(nn.Module):
    """Rule that produces the multiplicative mask of a weight tensor.

    Sub-classes implement :meth:`keep_probability` and :meth:`sample`; they may
    override :meth:`expected`, :meth:`penalty`, :meth:`bind` and, when the method
    does not sample weights at all (local reparameterisation, per-example masks),
    :meth:`forward`.

    Masks returned by a generator must broadcast against the weight.
    """

    info: Optional[MethodInfo] = None
    #: Law of one mask entry (see :class:`~torchregularizer.core.base.MethodInfo`).
    distribution: str = "bernoulli"
    #: ``"connection"`` (one entry per weight) or ``"unit"`` (one per input unit).
    granularity: str = "connection"
    #: ``True`` if the keep probabilities depend on the input batch.
    input_dependent: bool = False
    #: ``False`` if inference is random, so that the gate cannot be folded into the weight.
    foldable: bool = True

    def __init__(self, scaling: str = "expectation") -> None:
        super().__init__()
        if scaling not in ("expectation", "inverted"):
            raise ValueError(f"scaling must be 'expectation' or 'inverted', got {scaling!r}")
        self.scaling = scaling
        self.weight_shape: Optional[tuple] = None
        self.feature_dim: int = -1

    # ------------------------------------------------------------------ life cycle
    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        """Create the state that depends on the shape of the weight.

        Called once by the masked layer, before the optimizer is built, so that
        parameters of the gate are never created lazily.
        """
        self.weight_shape = tuple(weight.shape)
        self.feature_dim = feature_dim

    @property
    def bound(self) -> bool:
        return self.weight_shape is not None

    # --------------------------------------------------------------- the questions
    def keep_probability(self, weight: Tensor) -> Tensor:
        """Equivalent keep probability of every connection, broadcastable to ``weight``."""
        raise NotImplementedError

    def sample(self, weight: Tensor) -> Tensor:
        """One random mask for a training step, broadcastable to ``weight``."""
        raise NotImplementedError

    def expected(self, weight: Tensor) -> Tensor:
        """The mask used at inference."""
        if self.scaling == "inverted":
            return weight.new_ones(())
        return self.keep_probability(weight)

    def penalty(self, weight: Tensor) -> Optional[Tensor]:
        """Auxiliary loss of the method for this layer, or ``None``."""
        return None

    def reference_scale(self, weight: Tensor, keep: float) -> Tensor:
        """Inference multiplier of the *uniform control* of this gate with keep probability ``keep``.

        The control is uniform DropConnect in the scaling convention of the
        gate: it uses ``keep * W`` at inference under ``"expectation"`` and ``W``
        under ``"inverted"``.  The analysis tools evaluate the network "with the
        gate replaced by ``keep * 1``" through this method.
        """
        if self.scaling == "expectation":
            return weight.new_tensor(float(keep))
        return weight.new_ones(())

    def fixed_input(self, x: Tensor) -> Tensor:
        """What the gate does to the input of the layer apart from gating it (nothing, by default)."""
        return x

    def fixed_bias(self, bias: Optional[Tensor], multiplier: Tensor) -> Optional[Tensor]:
        """Bias of the layer when the gate is replaced by the constant ``multiplier`` (unchanged, by default)."""
        return bias

    # --------------------------------------------------------------------- forward
    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        mask = self.sample(weight) if self.training else self.expected(weight)
        out = op(x, weight * mask, bias)
        return out if activation is None else activation(out)

    # --------------------------------------------------------------------- helpers
    def _bernoulli(self, keep: Union[float, Tensor], weight: Tensor) -> Tensor:
        """Bernoulli mask with keep probability ``keep``, scaled by the generator's convention."""
        if isinstance(keep, Tensor):
            mask = torch.bernoulli(keep.detach().expand(weight.shape))
            if self.scaling == "inverted":
                mask = mask / keep.detach().clamp_min(torch.finfo(weight.dtype).tiny)
            return mask
        mask = torch.empty_like(weight).bernoulli_(keep)
        if self.scaling == "inverted" and keep > 0.0:
            mask = mask / keep
        return mask

    def extra_repr(self) -> str:
        return f"scaling={self.scaling!r}"


@register
class NoDrop(MaskGenerator):
    """No stochastic regularization: the mask is one."""

    info = MethodInfo(
        name="no_drop", title="No Drop", family="stochastic", distribution="none", granularity="connection",
        scaling="none needed", source="-", status="generic",
        notes="The reference point of every comparison; weight decay is applied by the optimizer as usual.",
    )
    distribution = "none"

    def keep_probability(self, weight: Tensor) -> Tensor:
        return weight.new_ones(())

    def sample(self, weight: Tensor) -> Tensor:
        return weight.new_ones(())

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        out = op(x, weight, bias)
        return out if activation is None else activation(out)


@register
class FixedGate(MaskGenerator):
    """Bernoulli mask with fixed keep probabilities, one number or one per connection.

    With a single number this is uniform DropConnect.  With a tensor it is the
    gate of an *oracle check*: fix the gate at ``kappa_bar * 1 + delta_star`` and
    retrain.  The probabilities are stored in a buffer, so they follow the module
    to another device and into the checkpoint, and they are never trained.
    """

    info = MethodInfo(
        name="fixed_gate", title="Fixed gate", family="stochastic", distribution="bernoulli",
        granularity="connection",
        scaling="expectation (default): mask in training, kappa * W at inference; or inverted",
        source="Wan et al., ICML 2013, for the uniform case; a fixed keep probability per connection for the general one",
        status="generic",
    )

    def __init__(self, keep: Union[float, Tensor] = 0.5, scaling: str = "expectation") -> None:
        super().__init__(scaling)
        keep_t = torch.as_tensor(keep)
        if not keep_t.is_floating_point():
            keep_t = keep_t.to(torch.get_default_dtype())
        keep_t = keep_t.detach().clone()              # a tensor keeps its precision (an oracle gate in double)
        if keep_t.numel() == 0 or bool((keep_t < 0).any()) or bool((keep_t > 1).any()):
            raise ValueError("keep probabilities must lie in [0, 1]")
        self.register_buffer("keep", keep_t)

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        if self.keep.ndim > 0:
            try:
                torch.broadcast_shapes(tuple(self.keep.shape), tuple(weight.shape))
            except RuntimeError as err:
                raise ValueError(
                    f"keep has shape {tuple(self.keep.shape)}, which does not broadcast to the weight "
                    f"{tuple(weight.shape)}") from err

    def keep_probability(self, weight: Tensor) -> Tensor:
        return self.keep.to(weight.dtype)

    def sample(self, weight: Tensor) -> Tensor:
        if self.keep.ndim == 0:
            return self._bernoulli(float(self.keep), weight)
        return self._bernoulli(self.keep.to(weight.dtype), weight)

    def extra_repr(self) -> str:
        shown = f"{float(self.keep):g}" if self.keep.ndim == 0 else f"tensor{tuple(self.keep.shape)}"
        return f"keep={shown}, scaling={self.scaling!r}"


class InputGate(MaskGenerator):
    """Adapter that lets an activation-level regularizer act as the gate of a masked layer.

    Dropping an input unit is the same as dropping every connection that leaves
    it, so ``Dropout`` in front of a linear layer is a mask on the weights whose
    entries are shared by all connections of one input unit.  The adapter applies
    the wrapped module to the input of the layer and reports the keep
    probabilities in the common connection-wise format, which is what lets the
    analysis tools compare unit-level and connection-level methods.

    The wrapped module is called with the input of the layer and nothing else.
    A module whose ``forward`` needs more than that (two residual branches, a
    weight, a network) is refused with a ``TypeError`` here rather than at the
    first forward pass; a class can also opt out with ``usable_as_gate = False``.
    """

    granularity = "unit"

    def __init__(self, module: nn.Module) -> None:
        super().__init__("inverted")
        if not getattr(module, "usable_as_gate", True):
            raise TypeError(f"{type(module).__name__} cannot be the gate of a layer: it does not multiply the "
                            f"input of a layer by a mask. Use it as a module of its own, as its docstring shows.")
        needed = _required_inputs(module)
        if needed is not None and needed != 1:
            what = "has no forward()" if needed < 0 else f"needs {needed} arguments in forward()"
            raise TypeError(
                f"{type(module).__name__} cannot be the gate of a layer: a gate is called with the input of the "
                f"layer alone, and {type(module).__name__} {what}. Use it as a module of its own, as its "
                f"docstring shows.")
        self.module = module
        self.scaling = str(getattr(module, "scaling", "inverted"))
        self.distribution = str(getattr(module, "distribution", "bernoulli"))
        self.input_dependent = bool(getattr(module, "input_dependent", False))
        self.info = getattr(module, "info", None)

    def bind(self, weight: Tensor, feature_dim: int = -1) -> None:
        super().bind(weight, feature_dim)
        if isinstance(self.module, Regularizer):
            self.module.bind_features(int(weight.shape[1]), feature_dim)

    def _per_unit(self, value, weight: Tensor) -> Tensor:
        """Shape a scalar or one value per input unit so that it broadcasts against the weight."""
        value = torch.as_tensor(value, dtype=weight.dtype, device=weight.device)
        if value.ndim == 0:
            return value
        if value.numel() != weight.shape[1]:
            raise ValueError(
                f"{type(self.module).__name__} reports {value.numel()} values for a layer "
                f"with {weight.shape[1]} input units")
        return value.reshape((weight.shape[1],) + (1,) * (weight.ndim - 2))

    def keep_probability(self, weight: Tensor) -> Tensor:
        keep = None
        if hasattr(self.module, "keep_probability"):
            keep = self.module.keep_probability()
        if keep is None and hasattr(self.module, "p"):
            keep = 1.0 - float(self.module.p)
        if keep is None:
            raise TypeError(
                f"{type(self.module).__name__} does not define a keep probability"
                + (" yet; run a forward pass first" if self.input_dependent else ""))
        return self._per_unit(keep, weight)

    def sample(self, weight: Tensor) -> Tensor:
        raise RuntimeError("an InputGate masks the input of the layer; it has no weight mask to sample")

    def expected(self, weight: Tensor) -> Tensor:
        scale = self.module.inference_scale() if isinstance(self.module, Regularizer) else None
        if scale is None:
            return weight.new_ones(())
        return self._per_unit(scale, weight)

    def penalty(self, weight: Tensor) -> Optional[Tensor]:
        if isinstance(self.module, Regularizer):
            return self.module.penalty(weight)
        return None

    def reference_scale(self, weight: Tensor, keep: float) -> Tensor:
        if self.scaling == "expectation":
            return weight.new_tensor(float(keep))
        # a deterministic per-unit factor of the module (the strength of Guided Dropout) stays in place
        return self.expected(weight).detach()

    def fixed_input(self, x: Tensor) -> Tensor:
        return self.module.fixed_input(x) if isinstance(self.module, Regularizer) else x

    def forward(self, x: Tensor, weight: Tensor, bias: Optional[Tensor], op: Op,
                activation: Optional[Callable[[Tensor], Tensor]] = None) -> Tensor:
        out = op(self.module(x), weight, bias)
        return out if activation is None else activation(out)

    def extra_repr(self) -> str:
        return ""


def _required_inputs(module: nn.Module) -> Optional[int]:
    """Number of arguments ``module.forward`` cannot do without: -1 without a forward, ``None`` if unknown."""
    if type(module).forward is nn.Module.forward:
        return -1
    try:
        parameters = list(inspect.signature(module.forward).parameters.values())
    except (TypeError, ValueError):
        return None
    if any(p.kind is p.VAR_POSITIONAL for p in parameters):
        return None
    return sum(1 for p in parameters
               if p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))


def as_mask_generator(obj: Union[None, MaskGenerator, nn.Module]) -> MaskGenerator:
    """Turn ``obj`` into a mask generator.

    ``None`` becomes :class:`NoDrop`; a mask generator is returned as it is; any
    other module (a :class:`~torchregularizer.core.base.Regularizer`, or a plain
    ``torch.nn.Dropout``) is wrapped in an :class:`InputGate`.
    """
    if obj is None:
        return NoDrop()
    if isinstance(obj, MaskGenerator):
        return obj
    if isinstance(obj, nn.Module):
        return InputGate(obj)
    raise TypeError(f"cannot use {type(obj).__name__} as a mask; give a MaskGenerator or a module")
