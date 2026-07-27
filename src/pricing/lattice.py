"""Cox-Ross-Rubinstein binomial trees.

Handles American exercise natively, which is why it doubles as an independent
check on the PDE solver's free-boundary treatment.
"""

from __future__ import annotations

import math

import numpy as np

from .instruments import VanillaOption


def price(opt: VanillaOption, steps: int = 1000) -> float:
    """CRR binomial price using backward induction on a recombining tree.

    Parameters
    ----------
    steps : number of time steps :math:`N`. Error is :math:`O(1/N)` with the
        well-known oscillation in :math:`N` caused by the strike drifting
        between adjacent terminal nodes.
    """
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if opt.maturity <= 0.0:
        return float(opt.payoff(opt.spot))

    dt = opt.maturity / steps
    up = math.exp(opt.vol * math.sqrt(dt))
    down = 1.0 / up
    disc = math.exp(-opt.rate * dt)
    p = (math.exp((opt.rate - opt.div_yield) * dt) - down) / (up - down)
    if not 0.0 <= p <= 1.0:
        raise ValueError(
            f"risk-neutral probability {p:.4f} outside [0,1]: "
            "time step too coarse for this rate/vol combination"
        )

    # Terminal layer: node j has had j up-moves and steps-j down-moves.
    j = np.arange(steps + 1)
    spot_T = opt.spot * up ** (2 * j - steps)
    values = opt.payoff(spot_T)

    american = opt.exercise == "american"
    for n in range(steps - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        if american:
            j = np.arange(n + 1)
            spot_n = opt.spot * up ** (2 * j - n)
            np.maximum(values, opt.payoff(spot_n), out=values)

    return float(values[0])


def price_averaged(opt: VanillaOption, steps: int = 1000) -> float:
    """Average of the ``steps`` and ``steps+1`` trees.

    The CRR error oscillates with the parity of ``steps``; averaging two
    adjacent trees cancels the leading oscillatory term and is the cheapest
    way to recover clean first-order convergence.
    """
    return 0.5 * (price(opt, steps) + price(opt, steps + 1))
