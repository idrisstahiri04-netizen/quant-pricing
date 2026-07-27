"""Monte Carlo pricing with variance reduction and pathwise / likelihood-ratio Greeks.

European payoffs under Black-Scholes need no time stepping: the terminal law
of :math:`S_T` is known exactly, so every estimate here is free of
discretisation bias and the only error is statistical. That matters for the
convergence study -- the observed RMS error should track :math:`O(N^{-1/2})`
with no bias floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .instruments import VanillaOption


@dataclass(frozen=True)
class McResult:
    """An estimate together with the uncertainty attached to it.

    Reporting a Monte Carlo number without its standard error is how people
    fool themselves, so the estimator always returns both.
    """

    estimate: float
    std_error: float
    paths: int

    @property
    def ci95(self) -> tuple[float, float]:
        half = 1.959963984540054 * self.std_error
        return (self.estimate - half, self.estimate + half)

    def __repr__(self) -> str:
        return (
            f"McResult({self.estimate:.6f} +/- {self.std_error:.6f}, "
            f"paths={self.paths})"
        )


def _draw_normals(
    paths: int, rng: np.random.Generator, antithetic: bool
) -> tuple[np.ndarray, int]:
    """Return the normal draws and the antithetic block size.

    Antithetic draws are laid out as ``[z, -z]``, so partners sit ``half``
    apart. The block size is what tells :func:`_summarise` that consecutive
    blocks are *not* independent. The count is rounded up to an even number
    rather than truncated, which would break the pairing.
    """
    if not antithetic:
        return rng.standard_normal(paths), 1
    half = (paths + 1) // 2
    z = rng.standard_normal(half)
    return np.concatenate([z, -z]), 2


def terminal_spots(
    opt: VanillaOption, z: np.ndarray
) -> np.ndarray:
    """Exact terminal underlying under the risk-neutral GBM."""
    drift = (opt.rate - opt.div_yield - 0.5 * opt.vol**2) * opt.maturity
    return opt.spot * np.exp(drift + opt.vol * math.sqrt(opt.maturity) * z)


def _summarise(samples: np.ndarray, block: int = 1) -> McResult:
    """Mean and standard error, respecting the independence structure.

    With antithetic sampling the individual draws are negatively correlated,
    so ``std(samples) / sqrt(n)`` is not the standard error of the mean -- it
    reports roughly the plain-sampling figure and hides the entire benefit of
    the technique. Folding each antithetic block into its average restores a
    genuinely i.i.d. sample of ``n / block`` observations, which is what the
    standard error must be computed from.
    """
    total = samples.size
    if block > 1:
        samples = samples.reshape(block, -1).mean(axis=0)
    n = samples.size
    return McResult(
        estimate=float(samples.mean()),
        std_error=float(samples.std(ddof=1) / math.sqrt(n)),
        paths=total,
    )


def price(
    opt: VanillaOption,
    paths: int = 100_000,
    *,
    seed: int | None = None,
    antithetic: bool = False,
    control_variate: bool = False,
) -> McResult:
    """Monte Carlo price of a European option.

    Parameters
    ----------
    antithetic : pair each draw with its negation. Because the call payoff is
        monotone in ``z``, the paired samples are negatively correlated and
        the variance falls -- typically by 1.5-2x here, not the 2x a naive
        reading of "half the draws" suggests.
    control_variate : use the discounted underlying as a control. Its mean is
        known exactly (:math:`S_0 e^{-qT}`), and the optimal coefficient is
        estimated from the same sample.
    """
    if opt.exercise != "european":
        raise ValueError(
            "this estimator handles European exercise only -- American "
            "exercise needs regression on continuation values"
        )

    rng = np.random.default_rng(seed)
    z, block = _draw_normals(paths, rng, antithetic)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    samples = df * opt.payoff(spot_T)

    if control_variate:
        control = df * spot_T
        control_mean = opt.spot * math.exp(-opt.div_yield * opt.maturity)
        var = control.var(ddof=1)
        if var > 0.0:
            beta = np.cov(samples, control, ddof=1)[0, 1] / var
            samples = samples - beta * (control - control_mean)

    return _summarise(samples, block)


def delta_pathwise(
    opt: VanillaOption, paths: int = 100_000, *, seed: int | None = None
) -> McResult:
    """Pathwise (infinitesimal perturbation) delta.

    Differentiates the payoff along each path. Valid because the vanilla
    payoff is Lipschitz; it would fail for a digital, where the likelihood
    ratio estimator below is the fallback.
    """
    rng = np.random.default_rng(seed)
    z, _ = _draw_normals(paths, rng, antithetic=False)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    in_money = (opt.sign * (spot_T - opt.strike)) > 0.0
    samples = df * opt.sign * in_money * spot_T / opt.spot
    return _summarise(samples)


def vega_pathwise(
    opt: VanillaOption, paths: int = 100_000, *, seed: int | None = None
) -> McResult:
    """Pathwise vega, using :math:`\\partial S_T/\\partial\\sigma =
    S_T(\\sqrt{T}Z - \\sigma T)`."""
    rng = np.random.default_rng(seed)
    z, _ = _draw_normals(paths, rng, antithetic=False)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    in_money = (opt.sign * (spot_T - opt.strike)) > 0.0
    dst_dsigma = spot_T * (math.sqrt(opt.maturity) * z - opt.vol * opt.maturity)
    samples = df * opt.sign * in_money * dst_dsigma
    return _summarise(samples)


def delta_likelihood_ratio(
    opt: VanillaOption, paths: int = 100_000, *, seed: int | None = None
) -> McResult:
    """Likelihood-ratio delta: differentiate the density, not the payoff.

    Works for discontinuous payoffs, at the cost of markedly higher variance
    than the pathwise estimator -- which is exactly what the reconciliation
    study is meant to expose.
    """
    rng = np.random.default_rng(seed)
    z, _ = _draw_normals(paths, rng, antithetic=False)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    weight = z / (opt.spot * opt.vol * math.sqrt(opt.maturity))
    samples = df * opt.payoff(spot_T) * weight
    return _summarise(samples)


def gamma_likelihood_ratio(
    opt: VanillaOption, paths: int = 100_000, *, seed: int | None = None
) -> McResult:
    """Likelihood-ratio gamma. The pathwise estimator does not exist here,
    since the second derivative of the payoff is a Dirac mass."""
    rng = np.random.default_rng(seed)
    z, _ = _draw_normals(paths, rng, antithetic=False)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    vol_sqrt_t = opt.vol * math.sqrt(opt.maturity)
    weight = (z * z - z * vol_sqrt_t - 1.0) / (opt.spot**2 * vol_sqrt_t**2)
    samples = df * opt.payoff(spot_T) * weight
    return _summarise(samples)


def vega_likelihood_ratio(
    opt: VanillaOption, paths: int = 100_000, *, seed: int | None = None
) -> McResult:
    """Likelihood-ratio vega."""
    rng = np.random.default_rng(seed)
    z, _ = _draw_normals(paths, rng, antithetic=False)
    spot_T = terminal_spots(opt, z)
    df = math.exp(-opt.rate * opt.maturity)
    weight = (z * z - 1.0) / opt.vol - z * math.sqrt(opt.maturity)
    samples = df * opt.payoff(spot_T) * weight
    return _summarise(samples)
