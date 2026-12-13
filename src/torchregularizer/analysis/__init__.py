"""Tools that tell *whether* and *why* a regularizer helps, not only how to apply it.

* :mod:`~torchregularizer.analysis.keep` - the keep probabilities of a gate and their mean (its scale);
* :mod:`~torchregularizer.analysis.scale_matching` - the scale-matched uniform control, and the
  budget-matched operating point;
* :mod:`~torchregularizer.analysis.structure_gain` - structure gain, scale cost and net gain;
* :mod:`~torchregularizer.analysis.room` - the structural room of a data set and the oracle gate;
* :mod:`~torchregularizer.analysis.alignment` - alignment of a learned gate with the optimal allocation;
* :mod:`~torchregularizer.analysis.landscape` - risk as a function of the uniform keep rate;
* :mod:`~torchregularizer.analysis.diagnostics` - mask statistics, effective rank, overhead.
"""
from __future__ import annotations

from .alignment import AlignmentEstimate, allocation_alignment, estimate_alignment
from .diagnostics import (MaskStatistics, effective_rank, generalization_gap, layer_effective_ranks,
                          mask_statistics, overhead, time_forward)
from .keep import (KeepStatistics, LayerKeep, gate_distributions, gate_scalings, keep_probabilities,
                   keep_statistics, mean_keep, select_layers)
from .landscape import Landscape, keep_rate_sweep
from .room import Curvature, RoomEstimate, collect_curvature, estimate_room, per_example_cross_entropy
from .scale_matching import ScaleMatchedControl, budget_matched
from .structure_gain import GainDecomposition, decompose_gain, gain_bound, predicted_gain

__all__ = [
    "keep_probabilities", "mean_keep", "keep_statistics", "KeepStatistics", "LayerKeep", "select_layers",
    "gate_scalings", "gate_distributions",
    "ScaleMatchedControl", "budget_matched",
    "GainDecomposition", "decompose_gain", "predicted_gain", "gain_bound",
    "Curvature", "RoomEstimate", "collect_curvature", "estimate_room", "per_example_cross_entropy",
    "AlignmentEstimate", "allocation_alignment", "estimate_alignment",
    "Landscape", "keep_rate_sweep",
    "MaskStatistics", "mask_statistics", "effective_rank", "layer_effective_ranks", "overhead", "time_forward",
    "generalization_gap",
]
