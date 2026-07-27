# quant-pricing

Vanilla option pricing implemented **four independent ways** — closed-form
Black–Scholes, a CRR binomial tree, a finite-difference PDE solver, and Monte
Carlo — with a validation harness that forces all four to agree to a stated
tolerance and measures each one's convergence rate rather than assuming it.

The pricers themselves are textbook. The point of the repository is the
**evidence**: every scheme's observed order of convergence is fitted from data,
every Monte Carlo number carries a standard error that has been checked against
its realised spread, and every Greek is computed three ways and reconciled.

[![CI](https://github.com/idrisstahiri04-netizen/quant-pricing/actions/workflows/ci.yml/badge.svg)](https://github.com/idrisstahiri04-netizen/quant-pricing/actions/workflows/ci.yml)

---

## Results

### Convergence

![Convergence of all four methods](docs/figures/convergence.png)

Reference contract: European call, `S = K = 100`, `r = 5%`, `σ = 20%`, `T = 1`,
closed-form value **10.4505835722**. Space and time steps are refined together
(`Δτ ∝ Δx`), so the fitted slope is the overall order.

| Scheme | Theoretical order | **Measured** | Error at 800 steps |
|---|---:|---:|---:|
| Crank–Nicolson | 2 | **2.004** | 2.03 × 10⁻⁴ |
| Implicit (backward Euler) | 1 | **1.40** → 1.18 | 1.51 × 10⁻³ |
| Binomial CRR (step-averaged) | 1 | **1.03** | 1.55 × 10⁻⁴ |
| Monte Carlo | ½ | **0.535** | — |

Pairwise orders for Crank–Nicolson — the leading error term quarters on every
grid halving, exactly as `O(Δτ² + Δx²)` predicts:

| steps | abs error | pairwise order |
|---:|---:|---:|
| 50 | 5.244e-02 | |
| 100 | 1.299e-02 | 2.01 |
| 200 | 3.242e-03 | 2.00 |
| 400 | 8.100e-04 | 2.00 |
| 800 | 2.025e-04 | 2.00 |

The implicit scheme's fitted order of 1.40 is **pre-asymptotic**, not a defect:
its pairwise estimates decay 1.65 → 1.47 → 1.31 → 1.18 as the `O(Δx²)` term
stops contributing and the `O(Δτ)` term takes over. Reporting the single fitted
number without that caveat would overstate the scheme.

### Variance reduction

RMS error over 40 independent seeds:

| paths | Plain | Antithetic | Antithetic + control |
|---:|---:|---:|---:|
| 1,000 | 4.97e-01 | 2.98e-01 | 2.21e-01 |
| 4,000 | 2.62e-01 | 1.43e-01 | 1.04e-01 |
| 16,000 | 1.09e-01 | 7.70e-02 | 5.72e-02 |
| 64,000 | 5.53e-02 | 4.69e-02 | 3.53e-02 |
| 256,000 | 2.65e-02 | 1.90e-02 | 1.41e-02 |

**1.87× lower RMS error (3.5× in variance)** at 256k paths. Note this is well
short of a 10× speedup — antithetic sampling on a call payoff is helpful, not
transformative, and the honest number is the one worth reporting.

### Greeks, reconciled three ways

![Standard error of the two Monte Carlo delta estimators](docs/figures/greeks_variance.png)

Contract: `S = K = 100`, `T = 1`, `r = 5%`, `q = 2%`, `σ = 20%`, call.

| quantity | method | value | std error | error vs closed form |
|---|---|---:|---:|---:|
| price | Closed form | 9.227006 | | *reference* |
| price | Binomial tree (1500 steps) | 9.226973 | | −3.29e-05 |
| price | Crank–Nicolson (800×400) | 9.226800 | | −2.05e-04 |
| price | Monte Carlo (400k, anti+CV) | 9.219244 | 1.25e-02 | −7.76e-03 |
| delta | Closed form | 0.586851 | | *reference* |
| delta | Bump-and-revalue on closed form | 0.586851 | | −6.72e-11 |
| delta | Bump-and-revalue on tree | 0.586808 | | −4.35e-05 |
| delta | Crank–Nicolson grid | 0.586853 | | +1.68e-06 |
| delta | Monte Carlo pathwise | 0.585573 | 9.07e-04 | −1.28e-03 |
| delta | Monte Carlo likelihood ratio | 0.585314 | 2.18e-03 | −1.54e-03 |
| gamma | Closed form | 0.018951 | | *reference* |
| gamma | Crank–Nicolson grid | 0.018951 | | +4.88e-07 |
| gamma | Monte Carlo likelihood ratio | 0.018752 | 2.03e-04 | −1.98e-04 |
| vega | Monte Carlo pathwise | 37.837051 | 1.16e-01 | −6.41e-02 |
| vega | Monte Carlo likelihood ratio | 37.504602 | 4.06e-01 | −3.97e-01 |

Every Monte Carlo figure sits within 3.5 standard errors of the closed form.
The **pathwise estimator is 2.3× less noisy than the likelihood ratio** (≈6× in
variance) for delta — the expected ordering for a Lipschitz payoff, and the
reason production risk engines prefer it where the payoff admits it.

### American exercise

No closed form exists, so the tree and the PSOR-based PDE solver check each
other. For `S = K = 100`, `r = 5%`, `σ = 20%`, `T = 1`, `q = 0`, the tree gives
**6.0900** against the widely quoted benchmark of **6.0903**. The suite also
verifies Merton's result that an American call on a non-dividend-paying stock
is never exercised early — its value matches the European price to 10⁻¹⁰.

---

## What is actually implemented

| Module | Contents |
|---|---|
| `analytic.py` | Black–Scholes–Merton price, all five Greeks, implied vol by safeguarded Newton |
| `lattice.py` | CRR binomial tree, European and American, plus step-averaging to cancel the parity oscillation |
| `pde.py` | θ-scheme in log-space (explicit / Crank–Nicolson / implicit), von Neumann stability guard, PSOR for the American free boundary, grid Greeks |
| `montecarlo.py` | Exact terminal sampling, antithetic variates, control variate, pathwise and likelihood-ratio Greeks |
| `linalg.py` | Thomas algorithm and PSOR, written by hand — no SciPy dependency |
| `greeks.py` | Bump-and-revalue against any pricer |
| `convergence.py` | Order fitting and Richardson-style pairwise tables |

The PDE works in `x = ln S`, which makes the operator constant-coefficient:

```
∂V/∂τ = ½σ² ∂²V/∂x² + ν ∂V/∂x − rV,     ν = r − q − ½σ²
```

integrated backwards in `τ = T − t`. The θ-scheme's stability condition is
enforced from the von Neumann amplification factor: unconditional for θ ≥ ½,
and `Δτ ≤ 2/((1−2θ)(4·½σ²/Δx² + r))` below that. Asking for an unstable
explicit step raises rather than silently returning garbage.

---

## Quickstart

```bash
git clone https://github.com/idrisstahiri04-netizen/quant-pricing
cd quant-pricing
pip install -e ".[dev]"
pytest                                    # 149 tests
python studies/convergence.py             # regenerates the figures and tables
python studies/greeks_reconciliation.py
```

```python
from pricing import VanillaOption, analytic, lattice, pde, montecarlo

opt = VanillaOption(spot=100, strike=100, maturity=1.0, rate=0.05, vol=0.2)

analytic.price(opt)                                    # 10.450584
lattice.price(opt, steps=2000)                         # 10.449584
pde.price(opt, space_steps=400, time_steps=400)        # 10.449774
montecarlo.price(opt, 200_000, seed=7, antithetic=True, control_variate=True)
# McResult(10.432164 +/- 0.017506, paths=200000)

american = opt.replace(option_type="put", exercise="american")
lattice.price(american, 2000)                          # 6.089990
```

---

## Limitations

Stated plainly, because a repository that claims no limitations is not being
honest about its scope:

- **Crank–Nicolson's second-order accuracy depends on grid alignment.** The
  measured 2.004 is obtained with the payoff kink sitting exactly on a grid
  node (`S₀ = K = 100`). With an off-node strike (`K = 103.7`) the fitted order
  drops to **1.387** — the classic interaction between Crank–Nicolson and
  non-smooth initial data. The standard remedy, Rannacher startup, is not
  implemented here.
- **Black–Scholes dynamics only.** Constant volatility and rates. There is no
  local or stochastic volatility, no term structure, no jumps. Real vol
  surfaces are not flat, so these prices are not market prices.
- **Vanillas only.** No path-dependent payoffs (Asians, barriers,
  autocallables) and no Bermudan/American Monte Carlo — Longstaff–Schwartz is
  not implemented here.
- **PSOR is a pure-Python loop**, so American PDE pricing is the slow path
  (~1s for a 200×200 grid). A red–black or vectorised sweep would fix this;
  it is not done because clarity mattered more than speed for this component.
- **Dirichlet boundaries at ±6σ.** Adequate for the tolerances quoted above,
  but a far-wing or very long-dated contract would need a wider domain or
  proper asymptotic boundary conditions.
- **No calibration.** Implied vol inversion exists, but nothing fits a surface.
  That is the next project, not this one.
- **Implied volatility is not identifiable in the deep wings.** At `S = 140`,
  `K = 100`, `σ = 5%`, vega is ~5 × 10⁻¹², and the solver returns a vol 20%
  away from the truth that still reprices to within 5 × 10⁻¹¹. This is a
  property of the problem, and the test suite asserts it explicitly rather
  than hiding it behind a loose tolerance.

## Notes on two things that were easy to get wrong

Recorded because both were caught by the harness, not by inspection:

1. **The antithetic standard error.** Computing it as `std(samples)/√n` over
   antithetic draws is wrong — the samples are negatively correlated by
   construction, so that formula reports roughly the plain-sampling figure and
   conceals the entire benefit of the technique. The estimator folds each
   antithetic pair into its average first. The reported error bar now tracks
   the realised spread to within 4% (`test_reported_standard_error_matches_the_realised_spread`).
2. **The θ-scheme stability bound.** The condition is `θ < ½`, not `θ < 1`.
   Gating on the latter rejects perfectly valid Crank–Nicolson time steps.

## Licence

MIT.
