"""Monte Carlo dropout: keep the noise on at test time and average the predictions."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator, Optional, Tuple

import torch
from torch import Tensor, nn

from ..core.base import Regularizer
from ..core.mask_generator import MaskGenerator

__all__ = ["stochastic_modules", "mc_dropout", "mc_samples", "mc_predict", "predictive_entropy",
           "mutual_information"]


def stochastic_modules(model: nn.Module) -> Iterator[nn.Module]:
    """Modules of ``model`` that inject noise: this library's and PyTorch's dropout layers."""
    for module in model.modules():
        if isinstance(module, (Regularizer, MaskGenerator, nn.modules.dropout._DropoutNd)):
            yield module


@contextmanager
def mc_dropout(model: nn.Module):
    """Evaluation mode for the network, training mode for its noise.

    Inside the block the model is in ``eval()`` (batch normalization uses its
    running statistics) while every stochastic regularizer keeps sampling.  The
    previous modes are restored on exit.
    """
    previous = {module: module.training for module in model.modules()}
    try:
        model.eval()
        for module in stochastic_modules(model):
            module.train()
        yield model
    finally:
        for module, mode in previous.items():
            module.training = mode


@torch.no_grad()
def mc_samples(model: nn.Module, x: Tensor, samples: int = 20) -> Tensor:
    """Outputs of ``samples`` stochastic forward passes, stacked along a new first axis."""
    if samples < 1:
        raise ValueError("samples must be at least 1")
    with mc_dropout(model):
        return torch.stack([model(x) for _ in range(samples)])


@torch.no_grad()
def mc_predict(model: nn.Module, x: Tensor, samples: int = 20,
               transform: Optional[Callable[[Tensor], Tensor]] = None) -> Tuple[Tensor, Tensor]:
    """Mean and standard deviation of the outputs over stochastic forward passes.

    ``transform`` is applied to every pass before averaging; for a classifier
    pass ``lambda z: z.softmax(-1)`` so that probabilities are averaged, as in
    Gal and Ghahramani (2016).
    """
    draws = mc_samples(model, x, samples)
    if transform is not None:
        draws = transform(draws)
    std = draws.std(dim=0) if samples > 1 else torch.zeros_like(draws[0])
    return draws.mean(dim=0), std


def predictive_entropy(probabilities: Tensor, eps: float = 1e-12) -> Tensor:
    """Entropy (in nats) of the mean prediction; ``probabilities`` is ``samples x ... x classes``."""
    mean = probabilities.mean(dim=0)
    return -(mean * torch.log(mean.clamp_min(eps))).sum(dim=-1)


def mutual_information(probabilities: Tensor, eps: float = 1e-12) -> Tensor:
    """Epistemic uncertainty: entropy of the mean prediction minus the mean entropy of the passes."""
    per_pass = -(probabilities * torch.log(probabilities.clamp_min(eps))).sum(dim=-1)
    return predictive_entropy(probabilities, eps) - per_pass.mean(dim=0)
