"""Measuring convergence rates rather than assuming them.

A scheme's theoretical order is a claim about the leading term of its
truncation error. The only way to know the implementation attains it is to
refine the grid and fit the slope on a log-log plot.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConvergenceStudy:
    """Errors measured across a refinement sequence, plus the fitted order."""

    steps: np.ndarray
    errors: np.ndarray
    order: float
    label: str

    def table(self) -> str:
        """Markdown table with the pairwise (Richardson) order estimates."""
        lines = ["| steps | abs error | pairwise order |", "|---:|---:|---:|"]
        for i, (n, err) in enumerate(zip(self.steps, self.errors, strict=True)):
            if i == 0:
                rate = ""
            else:
                ratio = self.errors[i - 1] / err if err > 0 else np.inf
                base = self.steps[i] / self.steps[i - 1]
                rate = f"{np.log(ratio) / np.log(base):.2f}"
            lines.append(f"| {int(n)} | {err:.3e} | {rate} |")
        return "\n".join(lines)


def observed_order(steps: Sequence[float], errors: Sequence[float]) -> float:
    """Least-squares slope of ``log(error)`` against ``log(1/steps)``.

    Returns the positive convergence order: 1.0 means halving the step halves
    the error, 2.0 means it quarters it.
    """
    steps = np.asarray(steps, dtype=float)
    errors = np.asarray(errors, dtype=float)
    mask = errors > 0.0
    if mask.sum() < 2:
        raise ValueError("need at least two positive errors to fit an order")
    slope, _ = np.polyfit(np.log(steps[mask]), np.log(errors[mask]), 1)
    return float(-slope)


def run_study(
    pricer: Callable[[int], float],
    reference: float,
    steps: Sequence[int],
    label: str = "",
) -> ConvergenceStudy:
    """Price at each refinement level and fit the observed order."""
    steps = np.asarray(list(steps), dtype=float)
    errors = np.array([abs(pricer(int(n)) - reference) for n in steps])
    return ConvergenceStudy(
        steps=steps, errors=errors, order=observed_order(steps, errors), label=label
    )
