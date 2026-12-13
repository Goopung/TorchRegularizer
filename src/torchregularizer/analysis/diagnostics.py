"""Small diagnostics: empirical mask statistics, effective rank, overhead, generalization gap."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn

from ..core.layers import MaskedConv2d, MaskedLinear, gate_parameters, masked_layers, weight_parameters
from ..core.mask_generator import InputGate

__all__ = ["MaskStatistics", "mask_statistics", "effective_rank", "layer_effective_ranks", "overhead",
           "time_forward", "generalization_gap"]


@dataclass
class MaskStatistics:
    """Moments of the multiplicative noise of one layer, estimated by sampling.

    ``mean`` and ``variance`` are the mean and the variance of one mask entry,
    averaged over the entries of the layer; ``zeros`` is the fraction of exact
    zeros; ``equivalent_keep`` is ``E[M]^2 / E[M^2]`` computed per entry and
    averaged, next to the mean keep probability that the gate reports.
    """

    mean: float
    variance: float
    zeros: float
    equivalent_keep: float
    reported_keep: float
    samples: int

    def __str__(self) -> str:
        return (f"mean {self.mean:.4f}, variance {self.variance:.4f}, zeros {self.zeros:.1%}, "
                f"equivalent keep {self.equivalent_keep:.4f} (reported {self.reported_keep:.4f})")


@torch.no_grad()
def mask_statistics(layer: nn.Module, samples: int = 256) -> MaskStatistics:
    """Sample the mask of a gated layer and summarise it (see :class:`MaskStatistics`).

    Useful to check a new method, and to see how far continuous noise is from a
    Bernoulli mask.  With ``S`` samples the equivalent keep probability carries
    a sampling error of order ``1 / sqrt(S)`` per entry.

    Not supported: methods that never build a weight mask (local
    reparameterisation, per-example masks, additive noise) and gates that
    depend on the input.
    """
    if not isinstance(layer, (MaskedLinear, MaskedConv2d)):
        raise TypeError("expected a MaskedLinear or MaskedConv2d layer")
    if samples < 1:
        raise ValueError("samples must be at least 1")
    mask, weight = layer.mask, layer.weight
    if mask.input_dependent:
        raise TypeError(f"{type(mask).__name__} depends on the input; its mask has no fixed distribution")
    was_training = mask.training
    mask.train()
    unit_level = isinstance(mask, InputGate)
    if unit_level:
        units = weight.shape[1]
        shape = (1, units) if isinstance(layer, MaskedLinear) else (1, units, 1, 1)
        ones = torch.ones(shape, dtype=weight.dtype, device=weight.device)
        size = units
    else:
        size = weight.numel()
    first = torch.zeros(size, dtype=torch.float64, device=weight.device)
    second = torch.zeros_like(first)
    zeros = torch.zeros_like(first)
    try:
        for _ in range(samples):
            if unit_level:
                draw = mask.module(ones).reshape(-1)
            else:
                draw = mask.sample(weight).expand(weight.shape).reshape(-1)
            draw = draw.double()
            first += draw
            second += draw.pow(2)
            zeros += (draw == 0).double()
    finally:
        mask.train(was_training)
    mean, square = first / samples, second / samples
    equivalent = torch.where(square > 0, mean.pow(2) / square.clamp_min(1e-300), torch.zeros_like(square))
    reported = float(layer.keep_probability().double().mean())
    return MaskStatistics(mean=float(mean.mean()), variance=float((square - mean.pow(2)).mean()),
                          zeros=float(zeros.mean() / samples), equivalent_keep=float(equivalent.mean()),
                          reported_keep=reported, samples=samples)


@torch.no_grad()
def effective_rank(matrix: Tensor, eps: float = 1e-12) -> float:
    """Effective rank of a matrix: the exponential of the entropy of its normalised singular values.

    Between 1 (rank one) and ``min(rows, columns)`` (all singular values equal);
    Roy and Vetterli (2007).  Tensors with more than two axes are flattened to
    ``rows x rest``.
    """
    flat = matrix.reshape(matrix.shape[0], -1).double()
    singular = torch.linalg.svdvals(flat)
    total = singular.sum()
    if float(total) <= eps:
        return 0.0
    p = singular / total
    entropy = -(p * torch.log(p.clamp_min(eps))).sum()
    return float(torch.exp(entropy))


def layer_effective_ranks(model: nn.Module) -> Dict[str, float]:
    """Effective rank of the inference weight of every gated layer."""
    return {name: effective_rank(layer.effective_weight()) for name, layer in masked_layers(model)}


def overhead(model: nn.Module) -> Dict[str, float]:
    """Number of parameters of the network and of its gates.

    ``ratio`` is the number of gate parameters per network parameter.  Gates
    add parameters and computation during training only:
    :func:`torchregularizer.fold` removes them for deployment.
    """
    weights = sum(p.numel() for p in weight_parameters(model))
    gates = sum(p.numel() for p in gate_parameters(model))
    gated = sum(layer.weight.numel() for _, layer in masked_layers(model))
    return {"network_parameters": weights, "gate_parameters": gates, "gated_weights": gated,
            "ratio": gates / weights if weights else float("nan")}


def time_forward(model: nn.Module, inputs: Tensor, repeats: int = 10, warmup: int = 2,
                 train: Optional[bool] = None) -> float:
    """Median wall-clock time of one forward pass in seconds.

    ``train`` sets the mode for the measurement (default: leave it as it is);
    the mode is restored afterwards.  A rough number for comparing a gated
    model with its plain counterpart on the same machine, not a benchmark.
    """
    was_training = model.training
    if train is not None:
        model.train(train)
    times = []
    try:
        with torch.no_grad():
            for index in range(warmup + repeats):
                start = time.perf_counter()
                model(inputs)
                if inputs.is_cuda:
                    torch.cuda.synchronize()
                if index >= warmup:
                    times.append(time.perf_counter() - start)
    finally:
        model.train(was_training)
    times.sort()
    return times[len(times) // 2]


def generalization_gap(train_risk: float, test_risk: float) -> float:
    """Test risk minus training risk (positive when the model fits the training data better)."""
    return float(test_risk) - float(train_risk)
