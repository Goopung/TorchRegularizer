"""Name -> class registry, so that methods can be chosen from a config file."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, TypeVar

from .base import MethodInfo

__all__ = ["register", "create", "available", "info", "get", "method_table", "FAMILY_ORDER"]

#: The families of methods, in the order in which tables list them.
FAMILY_ORDER = ("stochastic", "adaptive", "structured", "transformer", "recurrent", "graph", "data", "schedule",
                "penalty", "loss", "optimization")

_REGISTRY: Dict[str, type] = {}
_T = TypeVar("_T", bound=type)


def register(cls: _T) -> _T:
    """Class decorator: add ``cls`` to the registry under ``cls.info.name``."""
    card = getattr(cls, "info", None)
    if not isinstance(card, MethodInfo):
        raise TypeError(f"{cls.__name__} needs a MethodInfo in its 'info' attribute before it can be registered")
    if card.name in _REGISTRY and _REGISTRY[card.name] is not cls:
        raise ValueError(f"the name {card.name!r} is already registered for {_REGISTRY[card.name].__name__}")
    _REGISTRY[card.name] = cls
    return cls


def get(name: str) -> type:
    """Class registered under ``name`` (case and ``-``/``_`` are ignored)."""
    key = name.lower().replace("-", "_").replace(" ", "_")
    if key not in _REGISTRY:
        raise KeyError(f"unknown method {name!r}; available: {', '.join(available())}")
    return _REGISTRY[key]


def create(name: str, **kwargs: Any) -> Any:
    """Build the method registered under ``name`` with the given arguments."""
    return get(name)(**kwargs)


def available(family: Optional[str] = None) -> List[str]:
    """Sorted names of the registered methods, optionally of one family."""
    names = [n for n, c in _REGISTRY.items() if family is None or c.info.family == family]
    return sorted(names)


def info(name: str) -> MethodInfo:
    """Method card of the method registered under ``name``."""
    return get(name).info


def method_table(family: Optional[str] = None, *, key: Optional[Callable[[MethodInfo], Any]] = None) -> List[MethodInfo]:
    """Method cards of all registered methods, ordered by family and title."""
    cards = [_REGISTRY[n].info for n in available(family)]
    order = list(FAMILY_ORDER)

    def default_key(card: MethodInfo) -> Any:
        rank = order.index(card.family) if card.family in order else len(order)
        return (rank, card.title.lower())

    return sorted(cards, key=key or default_key)
