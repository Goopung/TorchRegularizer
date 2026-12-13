"""Classical stochastic regularization: dropout, DropConnect, noise, Monte Carlo dropout."""
from __future__ import annotations

from .dropconnect import DropConnect
from .dropout import AlphaDropout, Dropout, FeatureAlphaDropout, GaussianDropout, SpatialDropout
from .fast import FastDropoutLinear, expected_log_sigmoid, fast_relu, fast_sigmoid, sample_gaussian
from .mixout import Mixout, mixout
from .monte_carlo import (
    mc_dropout,
    mc_predict,
    mc_samples,
    mutual_information,
    predictive_entropy,
    stochastic_modules,
)
from .noise import GaussianActivationNoise, GaussianWeightNoise

__all__ = [
    "Dropout",
    "GaussianDropout",
    "SpatialDropout",
    "AlphaDropout",
    "FeatureAlphaDropout",
    "DropConnect",
    "GaussianActivationNoise",
    "GaussianWeightNoise",
    "mc_dropout",
    "mc_samples",
    "mc_predict",
    "predictive_entropy",
    "mutual_information",
    "stochastic_modules",
    "Mixout",
    "mixout",
    "FastDropoutLinear",
    "fast_relu",
    "fast_sigmoid",
    "expected_log_sigmoid",
    "sample_gaussian",
]
