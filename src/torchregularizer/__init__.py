"""TorchRegularizer: regularization for PyTorch, and the tools to tell whether it helped.

Three layers, each usable on its own:

1. **Regularizers** behind one interface.  Masks and noise on weights and
   activations are at the top level (Dropout, DropConnect, Concrete,
   Variational, Guided, Targeted and Advanced Dropout, SoftDropConnect,
   Dynamic DropConnect, L0 gates, DropPath, Shake-Shake, ShakeDrop,
   DropBlock, LayerDrop, DropKey, DropHead, DropAttention, PatchDropout, ...).
   The other families have a sub-package each: ``penalties`` (weights,
   Jacobians, spectra), ``losses`` (consistency and representation terms),
   ``recurrent`` (sequence models), ``graph``, ``data`` (mixing and erasing a
   batch) and ``optim`` (sharpness-aware steps, gradient noise, early stopping).
2. **Schedules** of the regularization strength over training time and over
   depth (``schedulers``).
3. **Analysis**: the scale-matched uniform control, the split of a gain into
   structure and scale, the structural room of a data set and the alignment of
   a learned gate with it (``analysis``).

Quick start::

    import torch.nn as nn
    import torchregularizer as tr

    model = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 10))
    tr.convert(model, tr.TargetedDropout(0.5, 0.5))      # gate every linear layer
    optimizer = torch.optim.AdamW(tr.param_groups(model, gate_lr=1e-3), lr=1e-3)
    ...
    loss = criterion(model(x), y) + tr.penalty(model)    # penalty() is zero for methods without one
    ...
    print(tr.analysis.keep_statistics(model))
    deployed = tr.fold(model)                            # plain nn.Linear layers again

Every method carries a method card (``tr.info("dropconnect")``) that says where it
comes from and what it does to the network.
"""
from __future__ import annotations

from . import analysis, data, graph, losses, optim, penalties, recurrent, schedulers
from ._catalog import Candidate, catalog
from .adaptive import (
    AdvancedDropout,
    BetaBernoulliDropout,
    ConcreteDropout,
    DynamicDropConnect,
    EvolutionalDropout,
    FreeGate,
    GaussianVariationalDropout,
    GuidedDropout,
    InformationDropout,
    L0Gate,
    LayerAdaptiveDropout,
    NestedDropout,
    SoftDropConnect,
    Standout,
    TargetedDropout,
    VariationalDropout,
    concrete_regularizers,
)
from .core import (
    STATUS,
    FixedGate,
    InputGate,
    MaskedConv2d,
    MaskedLinear,
    MaskGenerator,
    MethodInfo,
    NoDrop,
    Regularizer,
    available,
    convert,
    create,
    equivalent_keep,
    fixed_gate,
    fold,
    frozen_running_stats,
    gate_parameters,
    get,
    info,
    masked_layers,
    method_table,
    param_groups,
    penalty,
    register,
    straight_through,
    weight_parameters,
)
from .losses import RDropLoss, confidence_penalty, rdrop_loss
from .schedulers import RegularizationScheduler
from .stochastic import (
    AlphaDropout,
    DropConnect,
    Dropout,
    FastDropoutLinear,
    FeatureAlphaDropout,
    GaussianActivationNoise,
    GaussianDropout,
    GaussianWeightNoise,
    Mixout,
    SpatialDropout,
    mc_dropout,
    mc_predict,
    mc_samples,
    mutual_information,
    predictive_entropy,
)
from .structured import (
    AdversarialDropout,
    DropBlock2d,
    DropPath,
    LayerDrop,
    LockedDropout,
    MaxDropout,
    ShakeDrop,
    ShakeShake,
    SpectralDropout,
    StochasticDepth,
    Swapout,
    drop_block2d,
    drop_path,
    drop_path_mask,
    residual_drop_path,
    shake_drop,
    shake_shake,
)
from .transformer import (
    DropAttention,
    DropHead,
    DropKey,
    ExplicitDropout,
    PatchDropout,
    SelfAttention,
    drop_attention,
    drop_head,
    drop_key,
    patch_dropout,
)

__version__ = "0.3.3"

__all__ = [
    "__version__",
    # sub-packages
    "analysis", "schedulers", "penalties", "losses", "recurrent", "graph", "data", "optim",
    # core
    "MaskGenerator", "Regularizer", "MethodInfo", "STATUS", "MaskedLinear", "MaskedConv2d", "FixedGate",
    "NoDrop", "InputGate", "convert", "fold", "fixed_gate", "masked_layers", "gate_parameters",
    "weight_parameters", "param_groups", "penalty", "straight_through", "equivalent_keep",
    "register", "create", "available", "info", "get", "method_table", "catalog", "Candidate",
    "frozen_running_stats",
    # classical stochastic
    "Dropout", "GaussianDropout", "SpatialDropout", "AlphaDropout", "FeatureAlphaDropout", "DropConnect",
    "GaussianActivationNoise", "GaussianWeightNoise", "Mixout", "FastDropoutLinear", "mc_dropout",
    "mc_samples", "mc_predict", "predictive_entropy", "mutual_information",
    # adaptive
    "FreeGate", "Standout", "ConcreteDropout", "concrete_regularizers", "VariationalDropout",
    "GaussianVariationalDropout", "GuidedDropout", "SoftDropConnect", "DynamicDropConnect", "TargetedDropout",
    "L0Gate", "AdvancedDropout", "BetaBernoulliDropout", "InformationDropout", "EvolutionalDropout",
    "NestedDropout", "LayerAdaptiveDropout",
    # structured
    "DropPath", "StochasticDepth", "DropBlock2d", "LayerDrop", "LockedDropout", "ShakeShake", "ShakeDrop",
    "Swapout", "MaxDropout", "SpectralDropout", "AdversarialDropout", "drop_path", "drop_path_mask",
    "residual_drop_path", "drop_block2d", "shake_shake", "shake_drop",
    # transformer
    "DropKey", "DropHead", "DropAttention", "PatchDropout", "ExplicitDropout", "SelfAttention", "drop_key",
    "drop_head", "drop_attention", "patch_dropout",
    # losses and schedules most often needed at the top level
    "rdrop_loss", "RDropLoss", "confidence_penalty", "RegularizationScheduler",
]
