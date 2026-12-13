"""Adaptive stochastic regularization: the mask depends on the weights, the data or learned parameters."""
from __future__ import annotations

from .bayesian import (
    AdvancedDropout,
    BetaBernoulliDropout,
    GaussianVariationalDropout,
    InformationDropout,
    kumaraswamy_beta_kl,
    kumaraswamy_mean,
)
from .concrete import ConcreteDropout, concrete_regularizers
from .data_dependent import (
    EvolutionalDropout,
    LayerAdaptiveDropout,
    NestedDropout,
    evolutional_dropout,
    nested_dropout,
)
from .dynamic_dropconnect import DynamicDropConnect
from .guided import GuidedDropout
from .l0 import L0Gate
from .soft_dropconnect import SoftDropConnect
from .free_gate import FreeGate, relaxed_bernoulli
from .standout import Standout
from .targeted import TargetedDropout
from .variational import VariationalDropout, kl_kingma, kl_molchanov

__all__ = [
    "FreeGate",
    "Standout",
    "ConcreteDropout",
    "concrete_regularizers",
    "VariationalDropout",
    "kl_molchanov",
    "kl_kingma",
    "GuidedDropout",
    "SoftDropConnect",
    "DynamicDropConnect",
    "TargetedDropout",
    "L0Gate",
    "relaxed_bernoulli",
    "AdvancedDropout",
    "BetaBernoulliDropout",
    "kumaraswamy_mean",
    "kumaraswamy_beta_kl",
    "InformationDropout",
    "GaussianVariationalDropout",
    "EvolutionalDropout",
    "evolutional_dropout",
    "NestedDropout",
    "nested_dropout",
    "LayerAdaptiveDropout",
]
