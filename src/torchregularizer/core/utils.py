"""Small tools shared by methods that pass a batch through the network more than once."""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, List, Optional

from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.modules.instancenorm import _InstanceNorm

__all__ = ["frozen_running_stats"]


@contextmanager
def frozen_running_stats(*modules: Optional[nn.Module]) -> Iterator[None]:
    """Inside the block, normalisation layers do not update their running statistics.

    In training mode the layers still normalise with the statistics of the
    batch; only the update of ``running_mean`` and ``running_var`` (and of the
    batch counter) is switched off.  Methods that run extra forward passes on
    perturbed weights or inputs (the second pass of SAM, the adversarial passes
    of virtual adversarial training, the second view of a consistency loss) use
    it so that the perturbed passes do not leak into the statistics used at
    inference.  Evaluation mode is not affected.
    """
    touched: List[nn.Module] = []
    for module in modules:
        if module is None:
            continue
        for layer in module.modules():
            if isinstance(layer, (_BatchNorm, _InstanceNorm)) and layer.track_running_stats:
                layer.track_running_stats = False
                touched.append(layer)
    try:
        yield
    finally:
        for layer in touched:
            layer.track_running_stats = True
