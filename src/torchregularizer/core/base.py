"""Common ground of every regularizer in the library.

Three things live here:

* :class:`MethodInfo`, the machine-readable part of a method card.  Every public
  method carries one, and the tables in ``docs/`` are generated from them, so the
  documentation cannot drift away from the code.
* :class:`Regularizer`, the base class of regularizers that act on *activations*
  (Dropout and its relatives).
* Small helpers shared by all modules: rate handling and the definition of the
  *equivalent keep probability* that makes Bernoulli and continuous noise
  comparable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn

__all__ = [
    "MethodInfo",
    "Regularizer",
    "STATUS",
    "check_probability",
    "equivalent_keep",
    "resolve_drop_rate",
]

#: What the ``status`` field of a method card means: what the implementation was written from.
STATUS: Dict[str, str] = {
    "paper": "implemented from the equations of the primary source",
    "paper+code": "as 'paper'; details the paper leaves open follow the authors' reference code",
    "native": "same computation as PyTorch, torchvision or timm; the tests compare the numbers where "
              "those packages are installed. The reference given is the usual citation of the method",
    "generic": "a standard technique written from its textbook definition; the reference given is the usual "
               "citation",
}


@dataclass(frozen=True)
class MethodInfo:
    """The machine-readable part of a method card.

    Parameters
    ----------
    name:
        Registry key, lower case (``"dropconnect"``).
    title:
        Name as printed in papers (``"DropConnect"``).
    family:
        One of :data:`torchregularizer.core.FAMILY_ORDER`: ``stochastic``,
        ``adaptive``, ``structured``, ``transformer``, ``recurrent``,
        ``graph``, ``data``, ``schedule``, ``penalty``, ``loss`` or
        ``optimization``.
    distribution:
        Law of one mask entry or of the noise, in a few words: ``bernoulli``,
        ``relaxed-bernoulli``, ``gaussian``, ``uniform``, ``hard-concrete``
        and so on.  ``none`` for a method without randomness of its own, such
        as a penalty.
    granularity:
        What one mask entry switches (``connection``, ``unit``, ``channel``,
        ``block``, ``path``, ``layer``, ``head``, ``key``, ``token``, ``edge``,
        ``node``), or, for a method without a mask, what it acts on.
    scaling:
        How training and inference are made to agree, in words; ``not
        applicable`` where the question does not arise.
    source:
        Citation of the primary source.
    status:
        A key of :data:`STATUS`.
    notes:
        Deviations from the source, open points, and warnings.
    """

    name: str
    title: str
    family: str
    distribution: str
    granularity: str
    scaling: str
    source: str
    status: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUS:
            raise ValueError(f"unknown status {self.status!r}; use one of {sorted(STATUS)}")

    def as_dict(self) -> Dict[str, str]:
        return asdict(self)


def check_probability(value: float, name: str = "p", *, allow_one: bool = True) -> float:
    """Return ``value`` as a float after checking that it is a probability."""
    value = float(value)
    upper_ok = value <= 1.0 if allow_one else value < 1.0
    if not (value >= 0.0 and upper_ok):
        bound = "[0, 1]" if allow_one else "[0, 1)"
        raise ValueError(f"{name} must lie in {bound}, got {value}")
    return value


def resolve_drop_rate(p: Optional[float] = None, keep: Optional[float] = None, default: float = 0.5) -> float:
    """Turn ``p`` (drop probability) or ``keep`` (keep probability) into a drop probability.

    PyTorch names the drop probability ``p``; the DropConnect paper and the
    scale-matched analysis work with the keep probability.  Every stochastic
    regularizer of this library accepts either, and it is an error to give both.
    """
    if p is not None and keep is not None:
        raise ValueError("give either p (drop probability) or keep (keep probability), not both")
    if keep is not None:
        return 1.0 - check_probability(keep, "keep")
    if p is None:
        p = default
    return check_probability(p, "p")


def equivalent_keep(mean: Tensor, second_moment: Tensor, eps: float = 1e-12) -> Tensor:
    """Equivalent keep probability of a multiplicative noise variable ``M``.

    Defined as ``E[M]^2 / E[M^2]``.  For a Bernoulli mask with keep probability
    ``k`` this is ``k`` whatever the rescaling (``M`` or ``M / k``); for Gaussian
    noise ``N(1, a)`` it is ``1 / (1 + a)``, the usual correspondence between
    Gaussian dropout and Bernoulli dropout (Srivastava et al., 2014).  It matches
    the *relative variance* of the noise, which is the quantity that enters the
    implicit penalty of multiplicative noise; it does not say that two noise laws
    with the same value regularize identically.
    """
    return mean.pow(2) / second_moment.clamp_min(eps)


class Regularizer(nn.Module):
    """Base class of regularizers that act on activations.

    Sub-classes implement ``forward(x)``.  The optional hooks let the analysis
    tools and :func:`torchregularizer.penalty` treat all methods alike:

    ``keep_probability()``
        Equivalent keep probability of the units, a scalar tensor or a tensor
        with one entry per unit; ``None`` if the notion does not apply.
    ``penalty(weight=None)``
        Auxiliary loss of the method (a KL term, an expected L0 norm, ...) as a
        scalar tensor, or ``None``.  ``weight`` is the weight of the layer that
        consumes the regularized activations when the method needs it.
    ``bind_features(num_features, feature_dim)``
        Called once when the module is attached to a masked layer, so that
        per-unit parameters can be created with the right size.
    ``inference_scale()``
        Per-unit multiplier of the module at inference, if it is not one.
    ``fixed_input(x)``
        What the module does to its input apart from gating it (the activation
        function inside Standout); the identity for most methods.
    """

    info: Optional[MethodInfo] = None
    #: Law of one mask entry, see :class:`MethodInfo`.
    distribution: str = "bernoulli"
    #: ``True`` if the keep probabilities depend on the input batch.
    input_dependent: bool = False

    def keep_probability(self) -> Optional[Tensor]:
        return None

    def penalty(self, weight: Optional[Tensor] = None) -> Optional[Tensor]:
        return None

    def bind_features(self, num_features: int, feature_dim: int = -1) -> None:
        """Hook for modules with per-unit state; the default does nothing."""

    def inference_scale(self) -> Optional[Tensor]:
        """What multiplies each unit at inference (``None`` for the identity).

        Needed to fold a unit-level method into the weights of the next layer.
        """
        return None

    def fixed_input(self, x: Tensor) -> Tensor:
        """The part of the module that stays when its gate is replaced by a constant.

        The analysis tools evaluate a network "with the gate replaced by
        ``kappa_bar * 1``".  A module that does more than gate, such as
        Standout, which contains the activation function of the layer, returns
        that remaining computation here.
        """
        return x

    @staticmethod
    def _as_tensor(value: float, like: Optional[Tensor] = None) -> Tensor:
        if like is None:
            return torch.tensor(float(value))
        return torch.tensor(float(value), dtype=like.dtype, device=like.device)
