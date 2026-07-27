"""Every scheme must attain its theoretical order, not merely converge.

These are the tests that would catch a subtly wrong coefficient: a scheme with
a sign error in the advection term still converges, just at the wrong rate or
to the wrong answer.
"""

import numpy as np
import pytest

from pricing import VanillaOption, analytic, lattice, montecarlo, pde
from pricing.convergence import observed_order, run_study

OPT = VanillaOption(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2)
REFERENCE = analytic.price(OPT)


def test_binomial_is_first_order():
    study = run_study(
        lambda n: lattice.price_averaged(OPT, n),
        REFERENCE,
        [50, 100, 200, 400, 800, 1600],
        "CRR (averaged)",
    )
    assert study.order == pytest.approx(1.0, abs=0.15)
    assert np.all(np.diff(study.errors) < 0.0), "errors must fall monotonically"


def test_crank_nicolson_is_second_order():
    """With dt proportional to dx, the O(dt^2) + O(dx^2) error collapses to
    second order overall."""
    study = run_study(
        lambda m: pde.price(OPT, space_steps=m, time_steps=m, theta=pde.CRANK_NICOLSON),
        REFERENCE,
        [50, 100, 200, 400, 800],
        "Crank-Nicolson",
    )
    assert study.order == pytest.approx(2.0, abs=0.15)


def test_implicit_scheme_degrades_to_first_order():
    """The O(dt) time error dominates once dt is tied to dx -- the whole point
    of preferring Crank-Nicolson."""
    study = run_study(
        lambda m: pde.price(OPT, space_steps=m, time_steps=m, theta=pde.IMPLICIT),
        REFERENCE,
        [100, 200, 400, 800],
        "implicit",
    )
    assert 0.9 < study.order < 1.7
    # And it must be decisively worse than Crank-Nicolson at equal work.
    cn = pde.price(OPT, space_steps=400, time_steps=400, theta=pde.CRANK_NICOLSON)
    im = pde.price(OPT, space_steps=400, time_steps=400, theta=pde.IMPLICIT)
    assert abs(cn - REFERENCE) < abs(im - REFERENCE)


def test_monte_carlo_is_half_order_in_paths():
    """RMS error over independent seeds must track N^{-1/2}. A bias would show
    up as the curve flattening at large N."""
    paths = [1_000, 4_000, 16_000, 64_000]
    rms = []
    for n in paths:
        errors = [
            montecarlo.price(OPT, n, seed=s).estimate - REFERENCE for s in range(40)
        ]
        rms.append(float(np.sqrt(np.mean(np.square(errors)))))
    assert observed_order(paths, rms) == pytest.approx(0.5, abs=0.12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"antithetic": True},
        {"antithetic": True, "control_variate": True},
    ],
    ids=["plain", "antithetic", "antithetic+control"],
)
def test_reported_standard_error_matches_the_realised_spread(kwargs):
    """The reported error bar must equal the actual dispersion of the estimator.

    This is the regression test for the antithetic standard error: computing
    it as ``std(samples)/sqrt(n)`` over negatively correlated draws understates
    the true spread, and no amount of cross-method price checking would catch
    it -- the price is right, only the error bar is a lie.
    """
    # The empirical spread is itself an estimate: with S seeds its relative
    # uncertainty is ~1/sqrt(2S), so 400 seeds are needed before a 15% band is
    # a real test rather than a coin flip. Measured ratios are 0.96-1.01.
    estimates, reported = [], []
    for seed in range(400):
        result = montecarlo.price(OPT, 20_000, seed=seed, **kwargs)
        estimates.append(result.estimate)
        reported.append(result.std_error)

    empirical = float(np.std(estimates, ddof=1))
    assert float(np.mean(reported)) == pytest.approx(empirical, rel=0.15)


def test_reported_standard_error_is_honest():
    """The estimator's own error bar must actually cover the truth at roughly
    the advertised rate."""
    covered = sum(
        abs(montecarlo.price(OPT, 20_000, seed=s).estimate - REFERENCE)
        <= 1.959963984540054 * montecarlo.price(OPT, 20_000, seed=s).std_error
        for s in range(80)
    )
    assert covered >= 68  # 95% nominal, allowing for binomial sampling noise
