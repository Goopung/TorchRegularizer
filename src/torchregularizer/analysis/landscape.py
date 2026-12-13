"""The regularization landscape: risk as a function of the uniform keep rate.

The landscape of uniform DropConnect is what the scale-matched analysis is read
against.  Its minimum on validation data is the tuned rate ``kappa_star``; its
value at the mean keep rate of a gate gives the scale cost of that gate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Union

__all__ = ["Landscape", "keep_rate_sweep"]


@dataclass
class Landscape:
    """Risk of uniform masking at several keep rates (lower risk is better)."""

    keeps: List[float]
    runs: List[List[float]] = field(default_factory=list)

    @property
    def risks(self) -> List[float]:
        """Mean risk at every keep rate."""
        return [sum(r) / len(r) for r in self.runs]

    @property
    def stds(self) -> List[float]:
        """Standard deviation over runs at every keep rate (``nan`` for a single run)."""
        out = []
        for r in self.runs:
            if len(r) < 2:
                out.append(float("nan"))
            else:
                m = sum(r) / len(r)
                out.append(math.sqrt(sum((v - m) ** 2 for v in r) / (len(r) - 1)))
        return out

    @property
    def best_keep(self) -> float:
        """Keep rate with the lowest mean risk (the tuned rate, if the risks are validation risks)."""
        risks = self.risks
        return self.keeps[risks.index(min(risks))]

    @property
    def best_risk(self) -> float:
        return min(self.risks)

    def risk_at(self, keep: float) -> float:
        """Mean risk at ``keep``, linearly interpolated between the rates of the sweep.

        Interpolation is a convenience for plots.  For a reported scale cost,
        retrain uniform DropConnect at exactly the rate of the gate.
        """
        pairs = sorted(zip(self.keeps, self.risks))
        if not pairs[0][0] <= keep <= pairs[-1][0]:
            raise ValueError(f"keep={keep:g} lies outside the sweep [{pairs[0][0]:g}, {pairs[-1][0]:g}]")
        for (k0, r0), (k1, r1) in zip(pairs, pairs[1:]):
            if k0 <= keep <= k1:
                return r0 if k1 == k0 else r0 + (r1 - r0) * (keep - k0) / (k1 - k0)
        return pairs[-1][1]

    def scale_cost(self, keep: float) -> float:
        """Risk of uniform masking at ``keep`` minus its risk at the best rate of the sweep."""
        return self.risk_at(keep) - self.best_risk

    def rows(self) -> List[dict]:
        """One record per keep rate, for a table or a plot."""
        return [{"keep": k, "risk": r, "std": s, "runs": len(v)}
                for k, r, s, v in zip(self.keeps, self.risks, self.stds, self.runs)]

    def __str__(self) -> str:
        lines = [f"{'keep':>6}  {'risk':>10}  {'std':>8}  runs"]
        for row in self.rows():
            mark = "  <- best" if row["keep"] == self.best_keep else ""
            std = "" if math.isnan(row["std"]) else f"{row['std']:.3g}"
            lines.append(f"{row['keep']:>6.3g}  {row['risk']:>10.5g}  {std:>8}  {row['runs']}{mark}")
        return "\n".join(lines)


def keep_rate_sweep(evaluate: Callable[[float], Union[float, Sequence[float]]], keeps: Sequence[float]
                    ) -> Landscape:
    """Evaluate uniform masking at every keep rate of ``keeps``.

    ``evaluate(keep)`` trains uniform DropConnect with that keep rate and
    returns its risk, one number or one per run (seed).  Use the validation
    risk when the sweep is meant to select the tuned rate.  A typical
    ``evaluate`` builds the model, calls
    ``convert(model, FixedGate(keep))``, trains it and returns the error.
    """
    keeps = [float(k) for k in keeps]
    if not keeps:
        raise ValueError("no keep rates given")
    if len(set(keeps)) != len(keeps):
        raise ValueError("the keep rates must be distinct")
    runs = []
    for keep in keeps:
        value = evaluate(keep)
        values = [float(value)] if isinstance(value, (int, float)) else [float(v) for v in value]
        if not values:
            raise ValueError(f"evaluate({keep:g}) returned no risk")
        runs.append(values)
    return Landscape(keeps=keeps, runs=runs)
