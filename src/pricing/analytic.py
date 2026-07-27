"""Closed-form Black-Scholes-Merton prices and Greeks.

This module is the reference every other method is validated against, so it
carries no approximations beyond floating point.
"""

from __future__ import annotations

import math

from .distributions import norm_cdf, norm_pdf
from .instruments import VanillaOption


def _d1_d2(opt: VanillaOption) -> tuple[float, float]:
    vol_sqrt_t = opt.vol * math.sqrt(opt.maturity)
    d1 = (
        math.log(opt.spot / opt.strike)
        + (opt.rate - opt.div_yield + 0.5 * opt.vol**2) * opt.maturity
    ) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def _is_degenerate(opt: VanillaOption) -> bool:
    return opt.maturity <= 0.0 or opt.vol <= 0.0


def price(opt: VanillaOption) -> float:
    """Black-Scholes price. American options are rejected: no closed form exists."""
    if opt.exercise != "european":
        raise ValueError(
            "no closed form for American exercise -- use lattice or pde instead"
        )
    if _is_degenerate(opt):
        # Zero vol or zero time: the option is worth its discounted forward intrinsic.
        fwd = opt.spot * math.exp((opt.rate - opt.div_yield) * opt.maturity)
        return math.exp(-opt.rate * opt.maturity) * max(
            opt.sign * (fwd - opt.strike), 0.0
        )

    d1, d2 = _d1_d2(opt)
    df_r = math.exp(-opt.rate * opt.maturity)
    df_q = math.exp(-opt.div_yield * opt.maturity)
    w = opt.sign
    return float(
        w * opt.spot * df_q * norm_cdf(w * d1) - w * opt.strike * df_r * norm_cdf(w * d2)
    )


def delta(opt: VanillaOption) -> float:
    d1, _ = _d1_d2(opt)
    df_q = math.exp(-opt.div_yield * opt.maturity)
    w = opt.sign
    return float(w * df_q * norm_cdf(w * d1))


def gamma(opt: VanillaOption) -> float:
    d1, _ = _d1_d2(opt)
    df_q = math.exp(-opt.div_yield * opt.maturity)
    return float(
        df_q * norm_pdf(d1) / (opt.spot * opt.vol * math.sqrt(opt.maturity))
    )


def vega(opt: VanillaOption) -> float:
    """Sensitivity to a unit (i.e. 1.00, not 1%) change in volatility."""
    d1, _ = _d1_d2(opt)
    df_q = math.exp(-opt.div_yield * opt.maturity)
    return float(opt.spot * df_q * norm_pdf(d1) * math.sqrt(opt.maturity))


def theta(opt: VanillaOption) -> float:
    """Per-year time decay (negative for most long positions)."""
    d1, d2 = _d1_d2(opt)
    df_r = math.exp(-opt.rate * opt.maturity)
    df_q = math.exp(-opt.div_yield * opt.maturity)
    w = opt.sign
    decay = -opt.spot * df_q * norm_pdf(d1) * opt.vol / (2.0 * math.sqrt(opt.maturity))
    carry = opt.div_yield * w * opt.spot * df_q * norm_cdf(w * d1)
    disc = -opt.rate * w * opt.strike * df_r * norm_cdf(w * d2)
    return float(decay + carry + disc)


def rho(opt: VanillaOption) -> float:
    _, d2 = _d1_d2(opt)
    df_r = math.exp(-opt.rate * opt.maturity)
    w = opt.sign
    return float(w * opt.strike * opt.maturity * df_r * norm_cdf(w * d2))


def greeks(opt: VanillaOption) -> dict[str, float]:
    """All first- and second-order Greeks in one call."""
    return {
        "price": price(opt),
        "delta": delta(opt),
        "gamma": gamma(opt),
        "vega": vega(opt),
        "theta": theta(opt),
        "rho": rho(opt),
    }


def implied_vol(
    target: float,
    opt: VanillaOption,
    *,
    tol: float = 1e-10,
    max_iter: int = 100,
) -> float:
    """Invert the Black-Scholes price for volatility.

    Newton on vega with a bisection safeguard, so it still converges for deep
    wings where vega collapses and pure Newton stalls.
    """
    lo, hi = 1e-9, 5.0
    if price(opt.replace(vol=hi)) < target:
        raise ValueError("target price above the range attainable up to vol=500%")
    if price(opt.replace(vol=lo)) > target:
        raise ValueError("target price below the no-arbitrage lower bound")

    sigma = max(opt.vol, 0.2)
    for _ in range(max_iter):
        trial = opt.replace(vol=sigma)
        diff = price(trial) - target
        if abs(diff) < tol:
            return sigma
        if diff > 0.0:
            hi = sigma
        else:
            lo = sigma
        v = vega(trial)
        if v > 1e-12:
            step = sigma - diff / v
            if lo < step < hi:
                sigma = step
                continue
        sigma = 0.5 * (lo + hi)
    return sigma
