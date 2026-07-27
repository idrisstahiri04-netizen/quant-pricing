"""A vanilla option pricing library built four independent ways.

The point of the package is not any single pricer -- those are textbook. It is
that four methods with completely different error structures are made to agree
to a stated tolerance, and that each one's convergence is measured rather than
assumed.

>>> from pricing import VanillaOption, analytic, lattice, pde, montecarlo
>>> opt = VanillaOption(spot=100, strike=100, maturity=1.0, rate=0.05, vol=0.2)
>>> round(analytic.price(opt), 6)
10.450584
"""

from . import analytic, greeks, lattice, montecarlo, pde
from .instruments import VanillaOption

__all__ = [
    "VanillaOption",
    "analytic",
    "lattice",
    "montecarlo",
    "pde",
    "greeks",
]

__version__ = "0.1.0"
