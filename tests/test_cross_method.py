"""The core of the project: four independent methods, one answer.

Each method has a different error structure -- lattice discretisation,
PDE truncation, Monte Carlo sampling -- so agreement to a stated tolerance is
meaningful evidence that all four are right, not just mutually consistent.
"""

import itertools

import pytest

from pricing import VanillaOption, analytic, lattice, montecarlo, pde

GRID = list(
    itertools.product(
        [80.0, 100.0, 120.0],  # spot
        [0.15, 0.35],  # vol
        [0.25, 1.5],  # maturity
        ["call", "put"],
    )
)


def european(spot, vol, maturity, option_type) -> VanillaOption:
    return VanillaOption(
        spot=spot,
        strike=100.0,
        maturity=maturity,
        rate=0.04,
        vol=vol,
        div_yield=0.02,
        option_type=option_type,
    )


@pytest.mark.parametrize("spot,vol,maturity,option_type", GRID)
def test_binomial_matches_closed_form(spot, vol, maturity, option_type):
    opt = european(spot, vol, maturity, option_type)
    assert lattice.price_averaged(opt, 2000) == pytest.approx(
        analytic.price(opt), abs=2e-3
    )


@pytest.mark.parametrize("spot,vol,maturity,option_type", GRID)
def test_crank_nicolson_matches_closed_form(spot, vol, maturity, option_type):
    opt = european(spot, vol, maturity, option_type)
    value = pde.price(opt, space_steps=400, time_steps=200)
    assert value == pytest.approx(analytic.price(opt), abs=2e-3)


@pytest.mark.parametrize("theta", [pde.EXPLICIT, pde.CRANK_NICOLSON, pde.IMPLICIT])
def test_all_theta_schemes_agree(theta):
    opt = european(100.0, 0.2, 1.0, "call")
    # Time steps are chosen per scheme because the schemes are not equally
    # accurate at equal work -- that is the whole point of the comparison.
    # Explicit is bounded by the CFL limit; implicit is only O(dt), so it
    # needs an order of magnitude more steps than Crank-Nicolson to reach the
    # same tolerance.
    time_steps = {pde.EXPLICIT: 20_000, pde.IMPLICIT: 4_000}.get(theta, 400)
    value = pde.price(opt, space_steps=200, time_steps=time_steps, theta=theta)
    assert value == pytest.approx(analytic.price(opt), abs=5e-3)


def test_explicit_scheme_refuses_unstable_time_step():
    opt = european(100.0, 0.2, 1.0, "call")
    with pytest.raises(ValueError, match="stability limit"):
        pde.price(opt, space_steps=400, time_steps=100, theta=pde.EXPLICIT)


@pytest.mark.parametrize("spot,vol,maturity,option_type", GRID)
def test_monte_carlo_within_three_standard_errors(spot, vol, maturity, option_type):
    opt = european(spot, vol, maturity, option_type)
    result = montecarlo.price(
        opt, 200_000, seed=12345, antithetic=True, control_variate=True
    )
    error = abs(result.estimate - analytic.price(opt))
    assert error <= 3.0 * result.std_error + 1e-9


def test_variance_reduction_actually_reduces_variance():
    opt = european(100.0, 0.2, 1.0, "call")
    plain = montecarlo.price(opt, 100_000, seed=99)
    anti = montecarlo.price(opt, 100_000, seed=99, antithetic=True)
    both = montecarlo.price(opt, 100_000, seed=99, antithetic=True, control_variate=True)
    # Measured reduction in RMS error at 256k paths is roughly 1.4x for
    # antithetic alone and 1.9x with the control variate added -- i.e. ~3.5x
    # in variance. The thresholds below are deliberately looser than that so
    # the test asserts the effect exists without pinning it to one seed.
    assert anti.std_error < 0.9 * plain.std_error
    assert both.std_error < 0.7 * plain.std_error


# --- American exercise: no closed form, so tree and PDE check each other ---

AMERICAN_GRID = [(80.0, "put"), (100.0, "put"), (120.0, "put"), (100.0, "call")]


@pytest.mark.parametrize("spot,option_type", AMERICAN_GRID)
def test_american_tree_matches_psor_pde(spot, option_type):
    opt = VanillaOption(
        spot=spot,
        strike=100.0,
        maturity=1.0,
        rate=0.05,
        vol=0.25,
        div_yield=0.03,
        option_type=option_type,
        exercise="american",
    )
    tree = lattice.price(opt, 1500)
    grid = pde.price(opt, space_steps=200, time_steps=200)
    assert grid == pytest.approx(tree, abs=1e-2)


def test_american_put_reference_value():
    # S=K=100, r=5%, sigma=20%, T=1, q=0. Widely quoted benchmark: 6.0903.
    opt = VanillaOption(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2,
        option_type="put", exercise="american",
    )
    assert lattice.price(opt, 5000) == pytest.approx(6.0903, abs=2e-3)


def test_american_dominates_european():
    for option_type in ("call", "put"):
        euro = VanillaOption(
            spot=95.0, strike=100.0, maturity=1.0, rate=0.06, vol=0.3,
            div_yield=0.04, option_type=option_type,
        )
        amer = euro.replace(exercise="american")
        assert lattice.price(amer, 1000) >= lattice.price(euro, 1000) - 1e-10


def test_american_call_without_dividends_equals_european():
    """Merton: early exercise of a call on a non-dividend-paying stock is never
    optimal, so the American premium must vanish."""
    euro = VanillaOption(
        spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2,
        div_yield=0.0, option_type="call",
    )
    amer = euro.replace(exercise="american")
    assert lattice.price(amer, 1000) == pytest.approx(
        lattice.price(euro, 1000), abs=1e-10
    )
