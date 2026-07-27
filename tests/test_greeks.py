"""Greeks computed three ways must reconcile.

Closed form is the reference. Bump-and-revalue must match it to the accuracy
its truncation error allows; the Monte Carlo estimators must match it to within
their own sampling error. Anything else means one of the three is wrong.
"""

import pytest

from pricing import VanillaOption, analytic, greeks, lattice, montecarlo, pde


def base(**kwargs) -> VanillaOption:
    params = dict(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2, div_yield=0.02
    )
    params.update(kwargs)
    return VanillaOption(**params)


# --- bump-and-revalue against closed form ---


@pytest.mark.parametrize("spot", [85.0, 100.0, 115.0])
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bump_greeks_match_closed_form(spot, option_type):
    opt = base(spot=spot, option_type=option_type)
    assert greeks.bump_delta(analytic.price, opt, h=1e-3) == pytest.approx(
        analytic.delta(opt), abs=1e-6
    )
    assert greeks.bump_gamma(analytic.price, opt, h=1e-2) == pytest.approx(
        analytic.gamma(opt), abs=1e-6
    )
    assert greeks.bump_vega(analytic.price, opt) == pytest.approx(
        analytic.vega(opt), abs=1e-5
    )
    assert greeks.bump_rho(analytic.price, opt) == pytest.approx(
        analytic.rho(opt), abs=1e-5
    )
    assert greeks.bump_theta(analytic.price, opt) == pytest.approx(
        analytic.theta(opt), abs=1e-4
    )


def test_bump_greeks_work_on_the_binomial_tree():
    """The tree has no analytic derivative, so bumping is the only route --
    but the tree's own O(1/N) noise sets the achievable accuracy."""
    opt = base()
    pricer = lambda o: lattice.price_averaged(o, 800)  # noqa: E731
    assert greeks.bump_delta(pricer, opt, h=1.0) == pytest.approx(
        analytic.delta(opt), abs=5e-3
    )


# --- PDE grid Greeks come free from the solved surface ---


def test_pde_grid_greeks_match_closed_form():
    opt = base()
    solution = pde.solve(opt, space_steps=800, time_steps=400)
    assert solution.price == pytest.approx(analytic.price(opt), abs=1e-3)
    assert solution.delta == pytest.approx(analytic.delta(opt), abs=1e-3)
    assert solution.gamma == pytest.approx(analytic.gamma(opt), abs=1e-4)


# --- Monte Carlo pathwise and likelihood ratio ---


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_pathwise_delta_within_sampling_error(option_type):
    opt = base(option_type=option_type)
    result = montecarlo.delta_pathwise(opt, 400_000, seed=2024)
    assert abs(result.estimate - analytic.delta(opt)) <= 3.5 * result.std_error


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_likelihood_ratio_delta_within_sampling_error(option_type):
    opt = base(option_type=option_type)
    result = montecarlo.delta_likelihood_ratio(opt, 400_000, seed=2024)
    assert abs(result.estimate - analytic.delta(opt)) <= 3.5 * result.std_error


def test_pathwise_vega_within_sampling_error():
    opt = base()
    result = montecarlo.vega_pathwise(opt, 400_000, seed=7)
    assert abs(result.estimate - analytic.vega(opt)) <= 3.5 * result.std_error


def test_likelihood_ratio_vega_and_gamma_within_sampling_error():
    opt = base()
    v = montecarlo.vega_likelihood_ratio(opt, 400_000, seed=7)
    g = montecarlo.gamma_likelihood_ratio(opt, 400_000, seed=7)
    assert abs(v.estimate - analytic.vega(opt)) <= 3.5 * v.std_error
    assert abs(g.estimate - analytic.gamma(opt)) <= 3.5 * g.std_error


def test_pathwise_delta_beats_likelihood_ratio_on_variance():
    """The known ordering for a Lipschitz payoff. If this ever flips, the
    estimators are not doing what the docstrings claim."""
    opt = base()
    pathwise = montecarlo.delta_pathwise(opt, 200_000, seed=31)
    lr = montecarlo.delta_likelihood_ratio(opt, 200_000, seed=31)
    assert pathwise.std_error < lr.std_error
