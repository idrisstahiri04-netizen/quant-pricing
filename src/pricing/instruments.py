"""Contract description shared by every pricing method.

Keeping the contract separate from the numerics is what makes the
cross-method validation harness possible: each pricer consumes the same
:class:`VanillaOption` and must agree on the answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

OptionType = Literal["call", "put"]
Exercise = Literal["european", "american"]


@dataclass(frozen=True)
class VanillaOption:
    """A vanilla call or put under Black-Scholes dynamics.

    Attributes
    ----------
    spot : initial underlying price :math:`S_0`
    strike : strike :math:`K`
    maturity : time to expiry in years :math:`T`
    rate : continuously compounded risk-free rate :math:`r`
    vol : lognormal volatility :math:`\\sigma`
    div_yield : continuous dividend yield :math:`q`
    option_type : ``"call"`` or ``"put"``
    exercise : ``"european"`` or ``"american"``
    """

    spot: float
    strike: float
    maturity: float
    rate: float
    vol: float
    div_yield: float = 0.0
    option_type: OptionType = "call"
    exercise: Exercise = "european"

    def __post_init__(self) -> None:
        if self.spot <= 0.0:
            raise ValueError("spot must be positive")
        if self.strike <= 0.0:
            raise ValueError("strike must be positive")
        if self.maturity < 0.0:
            raise ValueError("maturity must be non-negative")
        if self.vol < 0.0:
            raise ValueError("vol must be non-negative")
        if self.option_type not in ("call", "put"):
            raise ValueError(f"unknown option_type: {self.option_type!r}")
        if self.exercise not in ("european", "american"):
            raise ValueError(f"unknown exercise: {self.exercise!r}")

    @property
    def sign(self) -> float:
        """+1 for a call, -1 for a put."""
        return 1.0 if self.option_type == "call" else -1.0

    def payoff(self, spot):
        """Intrinsic value at the given underlying level(s)."""
        return np.maximum(self.sign * (np.asarray(spot, dtype=float) - self.strike), 0.0)

    def replace(self, **changes) -> VanillaOption:
        """Return a copy with the given fields overridden (used for bumping)."""
        import dataclasses

        return dataclasses.replace(self, **changes)
