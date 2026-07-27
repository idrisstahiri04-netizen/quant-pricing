"""Finite-difference solver for the Black-Scholes PDE.

Works in log-space :math:`x = \\ln S`, which turns the operator into a
constant-coefficient one:

.. math::
    \\frac{\\partial V}{\\partial \\tau} =
        \\tfrac{1}{2}\\sigma^2 \\frac{\\partial^2 V}{\\partial x^2}
        + \\nu \\frac{\\partial V}{\\partial x} - rV,
    \\qquad \\nu = r - q - \\tfrac{1}{2}\\sigma^2,

integrated backwards from expiry in :math:`\\tau = T - t`.

A single ``theta`` parameter selects the scheme:

=========  =======  ==========================  ====================
``theta``  Scheme   Truncation error            Stability
=========  =======  ==========================  ====================
0.0        explicit :math:`O(\\Delta\\tau + \\Delta x^2)`  conditional
0.5        CN       :math:`O(\\Delta\\tau^2 + \\Delta x^2)` unconditional
1.0        implicit :math:`O(\\Delta\\tau + \\Delta x^2)`  unconditional
=========  =======  ==========================  ====================
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .instruments import VanillaOption
from .linalg import psor, thomas

EXPLICIT = 0.0
CRANK_NICOLSON = 0.5
IMPLICIT = 1.0


@dataclass(frozen=True)
class PdeSolution:
    """Solver output, retaining the whole grid so Greeks come out for free."""

    spots: np.ndarray
    values: np.ndarray
    spot_index: int

    @property
    def price(self) -> float:
        return float(self.values[self.spot_index])

    @property
    def delta(self) -> float:
        """Central difference in ``S`` at the spot node."""
        i = self.spot_index
        return float(
            (self.values[i + 1] - self.values[i - 1])
            / (self.spots[i + 1] - self.spots[i - 1])
        )

    @property
    def gamma(self) -> float:
        """Non-uniform central second difference (the ``S`` grid is geometric)."""
        i = self.spot_index
        h_up = self.spots[i + 1] - self.spots[i]
        h_dn = self.spots[i] - self.spots[i - 1]
        return float(
            2.0
            * (
                h_dn * self.values[i + 1]
                - (h_up + h_dn) * self.values[i]
                + h_up * self.values[i - 1]
            )
            / (h_up * h_dn * (h_up + h_dn))
        )


def _boundary(opt: VanillaOption, spot: float, tau: float) -> float:
    """European boundary value, floored at intrinsic for American exercise."""
    df_r = math.exp(-opt.rate * tau)
    df_q = math.exp(-opt.div_yield * tau)
    if opt.option_type == "call":
        value = max(spot * df_q - opt.strike * df_r, 0.0)
    else:
        value = max(opt.strike * df_r - spot * df_q, 0.0)
    if opt.exercise == "american":
        value = max(value, float(opt.payoff(spot)))
    return value


def solve(
    opt: VanillaOption,
    *,
    space_steps: int = 400,
    time_steps: int = 400,
    theta: float = CRANK_NICOLSON,
    num_std: float = 6.0,
    omega: float = 1.5,
) -> PdeSolution:
    """Integrate the PDE and return the full terminal grid.

    Parameters
    ----------
    space_steps : number of space intervals ``M``. Forced even so that
        :math:`\\ln S_0` lands exactly on a node and no interpolation error
        contaminates the convergence study.
    num_std : half-width of the log-space domain in standard deviations.
        Six is enough that the Dirichlet truncation error sits far below the
        discretisation error for the grids used here.
    """
    if not 0.0 <= theta <= 1.0:
        raise ValueError("theta must lie in [0, 1]")
    if space_steps < 4 or time_steps < 1:
        raise ValueError("need space_steps >= 4 and time_steps >= 1")

    m = space_steps + (space_steps % 2)  # even, so the spot sits on a node
    log_spot = math.log(opt.spot)
    half_width = max(num_std * opt.vol * math.sqrt(opt.maturity), 1e-3)
    x = np.linspace(log_spot - half_width, log_spot + half_width, m + 1)
    dx = x[1] - x[0]
    spots = np.exp(x)
    spot_index = m // 2

    dtau = opt.maturity / time_steps
    nu = opt.rate - opt.div_yield - 0.5 * opt.vol**2
    diff = 0.5 * opt.vol**2 / dx**2
    adv = nu / (2.0 * dx)

    a = diff - adv  # coefficient on V_{i-1}
    b = -2.0 * diff - opt.rate  # coefficient on V_i
    c = diff + adv  # coefficient on V_{i+1}

    if theta < 0.5:
        # Von Neumann: the amplification factor stays inside the unit disc iff
        # (1 - 2*theta) * dtau * lambda_max <= 2. The largest eigenvalue of -L
        # is 4*diff + r, attained by the highest representable wavenumber.
        # For theta >= 1/2 the condition is vacuous -- unconditional stability.
        limit = 2.0 / ((1.0 - 2.0 * theta) * (4.0 * diff + opt.rate))
        if dtau > limit * (1.0 + 1e-12):
            raise ValueError(
                f"time step {dtau:.3e} exceeds the stability limit {limit:.3e} "
                f"for theta={theta}: refine time_steps or use theta >= 0.5"
            )

    lhs_lower = -theta * dtau * a
    lhs_diag = 1.0 - theta * dtau * b
    lhs_upper = -theta * dtau * c

    values = opt.payoff(spots)
    obstacle = opt.payoff(spots[1:m]) if opt.exercise == "american" else None

    for n in range(1, time_steps + 1):
        tau_new = n * dtau
        lo_new = _boundary(opt, spots[0], tau_new)
        hi_new = _boundary(opt, spots[m], tau_new)

        # Explicit contribution from the known layer, including its boundaries.
        rhs = values[1:m] + (1.0 - theta) * dtau * (
            a * values[0 : m - 1] + b * values[1:m] + c * values[2 : m + 1]
        )
        # Implicit contribution from the new layer's known boundary nodes.
        rhs[0] += theta * dtau * a * lo_new
        rhs[-1] += theta * dtau * c * hi_new

        if theta == 0.0:
            interior = rhs
            if obstacle is not None:
                interior = np.maximum(interior, obstacle)
        elif obstacle is None:
            interior = thomas(lhs_lower, lhs_diag, lhs_upper, rhs)
        else:
            interior = psor(
                lhs_lower,
                lhs_diag,
                lhs_upper,
                rhs,
                obstacle,
                guess=values[1:m],
                omega=omega,
            )

        values = np.concatenate(([lo_new], interior, [hi_new]))

    return PdeSolution(spots=spots, values=values, spot_index=spot_index)


def price(opt: VanillaOption, **kwargs) -> float:
    """Convenience wrapper returning only the price at spot."""
    return solve(opt, **kwargs).price
