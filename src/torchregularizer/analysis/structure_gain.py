"""Structure gain, scale cost and net gain of a gate.

With risks ``R`` (an error rate or a loss; lower is better) of three trained
models on the same test data,

* ``R(kappa)``: the gate,
* ``R(kappa_bar * 1)``: uniform DropConnect retrained at the mean keep
  probability of the gate (the scale-matched control),
* ``R(kappa_star * 1)``: uniform DropConnect at the keep rate selected on
  validation data (the tuned baseline),

the three quantities are::

    structure gain = R(kappa_bar * 1)  - R(kappa)             what the allocation buys
    scale cost     = R(kappa_bar * 1)  - R(kappa_star * 1)    what uniform masking loses at the gate's scale
    net gain       = R(kappa_star * 1) - R(kappa)  =  structure gain - scale cost

The net gain is the quantity that matters in practice.  A large structure gain
far from the tuned rate mostly measures the failure of the control at that
rate, which is why the two terms are reported together.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple, Union

__all__ = ["GainDecomposition", "decompose_gain", "predicted_gain", "gain_bound"]

Runs = Union[float, Sequence[float]]


def _as_list(values: Runs) -> list:
    if isinstance(values, (int, float)):
        return [float(values)]
    out = [float(v) for v in values]
    if not out:
        raise ValueError("an empty list of risks was given")
    return out


def _mean(values: list) -> float:
    return sum(values) / len(values)


def _variance(values: list) -> float:
    if len(values) < 2:
        return float("nan")
    m = _mean(values)
    return sum((v - m) ** 2 for v in values) / (len(values) - 1)


def _difference(a: list, b: list, paired: bool) -> Tuple[float, float]:
    """Mean of ``a - b`` and its standard error (``nan`` with fewer than two runs)."""
    diff = _mean(a) - _mean(b)
    if paired:
        d = [x - y for x, y in zip(a, b)]
        return diff, math.sqrt(_variance(d) / len(d)) if len(d) > 1 else float("nan")
    return diff, math.sqrt(_variance(a) / len(a) + _variance(b) / len(b))


@dataclass
class GainDecomposition:
    """Result of :func:`decompose_gain`.  Standard errors are ``nan`` when a model has a single run."""

    risk_gate: float
    risk_matched: float
    risk_tuned: float
    structure_gain: float
    scale_cost: float
    net_gain: float
    structure_gain_se: float
    scale_cost_se: float
    net_gain_se: float
    runs: Tuple[int, int, int]
    paired: bool

    @property
    def structure_share(self) -> float:
        """Share of the net gain that is due to structure (``nan`` if the net gain is zero)."""
        return self.structure_gain / self.net_gain if self.net_gain != 0 else float("nan")

    def as_dict(self) -> dict:
        data = dict(self.__dict__)
        data["structure_share"] = self.structure_share
        return data

    def __str__(self) -> str:
        def pm(value: float, se: float) -> str:
            return f"{value:+#.4g}" + ("" if math.isnan(se) else f" +- {se:.2g}")

        lines = [
            f"risk of the gate               {self.risk_gate:#.4g}",
            f"risk of the matched control    {self.risk_matched:#.4g}",
            f"risk of the tuned baseline     {self.risk_tuned:#.4g}",
            f"structure gain                 {pm(self.structure_gain, self.structure_gain_se)}",
            f"scale cost                     {pm(self.scale_cost, self.scale_cost_se)}",
            f"net gain                       {pm(self.net_gain, self.net_gain_se)}",
        ]
        if not math.isnan(self.structure_gain_se):
            kind = "paired differences" if self.paired else "independent runs"
            lines.append(f"(+- one standard error, {kind}; runs: {self.runs[0]}, {self.runs[1]}, {self.runs[2]})")
        return "\n".join(lines)


def decompose_gain(gate: Runs, matched: Runs, tuned: Runs, *, paired: bool = False) -> GainDecomposition:
    """Split the advantage of a gate over tuned uniform DropConnect into structure and scale.

    Parameters
    ----------
    gate, matched, tuned:
        Risk of the gate, of its scale-matched uniform control and of the tuned
        uniform baseline, on the same test data: one number each, or one number
        per run (seed).  Lower is better.
    paired:
        ``True`` if run ``i`` of the three models shares its seed (data order
        and initialisation), so that standard errors are computed from the
        per-run differences.  The lists must then have the same length.

    The identity ``net gain = structure gain - scale cost`` holds exactly for
    the means.  The standard errors describe the spread over runs only; for
    significance tests use a statistics package on the per-run risks.
    """
    g, m, t = _as_list(gate), _as_list(matched), _as_list(tuned)
    if paired and not (len(g) == len(m) == len(t)):
        raise ValueError("paired=True needs the same number of runs for the three models")
    structure, structure_se = _difference(m, g, paired)
    cost, cost_se = _difference(m, t, paired)
    net, net_se = _difference(t, g, paired)
    return GainDecomposition(
        risk_gate=_mean(g), risk_matched=_mean(m), risk_tuned=_mean(t),
        structure_gain=structure, scale_cost=cost, net_gain=net,
        structure_gain_se=structure_se, scale_cost_se=cost_se, net_gain_se=net_se,
        runs=(len(g), len(m), len(t)), paired=paired)


def predicted_gain(rho: float, ratio: float, room: float) -> float:
    """Structure gain of a gate under the quadratic model: ``(2 * rho * r - r^2) * room``.

    ``rho`` is the alignment of the allocation of the gate with the optimal
    allocation, ``ratio`` the size ``r`` of its allocation relative to the
    optimal one, both in the curvature-weighted norm, and ``room`` the
    structural room.  The gain is negative when ``rho <= 0`` and is largest,
    ``rho^2 * room``, at ``r = rho``.
    """
    return (2.0 * rho * ratio - ratio * ratio) * room


def gain_bound(rho: float, room: float) -> float:
    """Upper bound on the structure gain of a gate with alignment ``rho``: ``rho^2 * room``.

    For ``rho <= 0`` no size of the allocation gives a positive gain, and the
    bound is zero.
    """
    return rho * rho * room if rho > 0 else 0.0
