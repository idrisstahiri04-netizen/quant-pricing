"""Bump-and-revalue Greeks.

The method of last resort: it works against any pricer, including ones with no
tractable derivative (the binomial tree, the PSOR-based American solver), which
makes it the common yardstick in the reconciliation study.

The cost is a bias/noise trade-off in the bump size. Central differences give
:math:`O(h^2)` truncation error, but on a Monte Carlo pricer the variance grows
like :math:`O(h^{-2})` unless the same random numbers are reused across the
bumped valuations -- hence ``common_random_numbers``.
"""

from __future__ import annotations

from collections.abc import Callable

from .instruments import VanillaOption

Pricer = Callable[[VanillaOption], float]


def _bumped(pricer: Pricer, opt: VanillaOption, field: str, delta: float) -> float:
    return pricer(opt.replace(**{field: getattr(opt, field) + delta}))


def bump_delta(pricer: Pricer, opt: VanillaOption, *, h: float | None = None) -> float:
    """Central-difference delta. Default bump is 1% of spot."""
    h = 0.01 * opt.spot if h is None else h
    return (_bumped(pricer, opt, "spot", h) - _bumped(pricer, opt, "spot", -h)) / (2 * h)


def bump_gamma(pricer: Pricer, opt: VanillaOption, *, h: float | None = None) -> float:
    """Second-order central difference."""
    h = 0.01 * opt.spot if h is None else h
    up = _bumped(pricer, opt, "spot", h)
    mid = pricer(opt)
    down = _bumped(pricer, opt, "spot", -h)
    return (up - 2.0 * mid + down) / (h * h)


def bump_vega(pricer: Pricer, opt: VanillaOption, *, h: float = 1e-4) -> float:
    """Vega per unit volatility (not per vol point)."""
    return (_bumped(pricer, opt, "vol", h) - _bumped(pricer, opt, "vol", -h)) / (2 * h)


def bump_rho(pricer: Pricer, opt: VanillaOption, *, h: float = 1e-4) -> float:
    return (_bumped(pricer, opt, "rate", h) - _bumped(pricer, opt, "rate", -h)) / (2 * h)


def bump_theta(pricer: Pricer, opt: VanillaOption, *, h: float = 1e-4) -> float:
    """Per-year theta. Time to maturity shrinks as calendar time advances, so
    the sign is flipped relative to a maturity bump."""
    up = _bumped(pricer, opt, "maturity", h)
    down = _bumped(pricer, opt, "maturity", -h)
    return -(up - down) / (2 * h)


def common_random_numbers(pricer_factory: Callable[[int], Pricer], seed: int) -> Pricer:
    """Pin a Monte Carlo pricer to one seed so bumped valuations stay correlated.

    Without this, differencing two independent Monte Carlo runs produces a
    delta estimate whose standard error dwarfs the quantity being measured.
    """
    return pricer_factory(seed)
