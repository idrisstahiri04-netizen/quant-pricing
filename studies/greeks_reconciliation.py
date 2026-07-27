"""Reconcile Greeks computed every way the library supports.

Run::

    python studies/greeks_reconciliation.py --outdir docs/figures

Prints the reconciliation table used in the README and plots how the standard
error of the two Monte Carlo delta estimators scales with the path count --
the practical reason to prefer pathwise differentiation when the payoff admits
it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _style import MARKERS, SERIES, apply_style, direct_label, plt  # noqa: E402
from pricing import (  # noqa: E402
    VanillaOption,
    analytic,
    greeks,
    lattice,
    montecarlo,
    pde,
)

OPT = VanillaOption(
    spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2, div_yield=0.02
)
PATHS = [4_000, 16_000, 64_000, 256_000, 1_024_000]
MC_PATHS = 400_000
SEED = 20260727


def reconciliation_rows():
    exact = analytic.greeks(OPT)
    tree = lambda o: lattice.price_averaged(o, 1500)  # noqa: E731
    surface = pde.solve(OPT, space_steps=800, time_steps=400)

    rows = [
        ("Closed form", "price", exact["price"], None),
        ("Binomial tree (1500 steps)", "price", lattice.price_averaged(OPT, 1500), None),
        ("Crank-Nicolson (800x400)", "price", surface.price, None),
    ]
    mc_price = montecarlo.price(
        OPT, MC_PATHS, seed=SEED, antithetic=True, control_variate=True
    )
    rows.append(("Monte Carlo (400k, anti+CV)", "price", mc_price.estimate,
                 mc_price.std_error))

    rows.append(("Closed form", "delta", exact["delta"], None))
    rows.append(("Bump-and-revalue on closed form", "delta",
                 greeks.bump_delta(analytic.price, OPT, h=1e-3), None))
    rows.append(("Bump-and-revalue on tree", "delta",
                 greeks.bump_delta(tree, OPT, h=1.0), None))
    rows.append(("Crank-Nicolson grid", "delta", surface.delta, None))
    pw = montecarlo.delta_pathwise(OPT, MC_PATHS, seed=SEED)
    lr = montecarlo.delta_likelihood_ratio(OPT, MC_PATHS, seed=SEED)
    rows.append(("Monte Carlo pathwise", "delta", pw.estimate, pw.std_error))
    rows.append(("Monte Carlo likelihood ratio", "delta", lr.estimate, lr.std_error))

    rows.append(("Closed form", "gamma", exact["gamma"], None))
    rows.append(("Bump-and-revalue on closed form", "gamma",
                 greeks.bump_gamma(analytic.price, OPT, h=1e-2), None))
    rows.append(("Crank-Nicolson grid", "gamma", surface.gamma, None))
    g_lr = montecarlo.gamma_likelihood_ratio(OPT, MC_PATHS, seed=SEED)
    rows.append(("Monte Carlo likelihood ratio", "gamma", g_lr.estimate, g_lr.std_error))

    rows.append(("Closed form", "vega", exact["vega"], None))
    rows.append(("Bump-and-revalue on closed form", "vega",
                 greeks.bump_vega(analytic.price, OPT), None))
    v_pw = montecarlo.vega_pathwise(OPT, MC_PATHS, seed=SEED)
    v_lr = montecarlo.vega_likelihood_ratio(OPT, MC_PATHS, seed=SEED)
    rows.append(("Monte Carlo pathwise", "vega", v_pw.estimate, v_pw.std_error))
    rows.append(("Monte Carlo likelihood ratio", "vega", v_lr.estimate, v_lr.std_error))

    return exact, rows


def print_table(exact, rows) -> None:
    print("| quantity | method | value | std error | error vs closed form |")
    print("|---|---|---:|---:|---:|")
    for method, quantity, value, stderr in rows:
        se = "" if stderr is None else f"{stderr:.2e}"
        diff = value - exact[quantity]
        err = "reference" if method == "Closed form" else f"{diff:+.3e}"
        print(f"| {quantity} | {method} | {value:.6f} | {se} | {err} |")


def variance_figure(outdir: Path) -> Path:
    """Standard error of the two delta estimators against the path count."""
    pathwise, likelihood = [], []
    for n in PATHS:
        pathwise.append(montecarlo.delta_pathwise(OPT, n, seed=SEED).std_error)
        likelihood.append(montecarlo.delta_likelihood_ratio(OPT, n, seed=SEED).std_error)

    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, (label, series) in enumerate(
        [("Pathwise", pathwise), ("Likelihood ratio", likelihood)]
    ):
        ax.loglog(PATHS, series, marker=MARKERS[i], color=SERIES[i], label=label,
                  zorder=3)
        direct_label(ax, PATHS[-1], series[-1], label, SERIES[i],
                     dy=6.0 if i == 0 else -6.0)

    ratio = np.mean(np.array(likelihood) / np.array(pathwise))
    ax.set_xlabel("paths")
    ax.set_ylabel("standard error of the delta estimate")
    ax.set_title("Pathwise delta needs ~%.0fx fewer paths for equal accuracy" % ratio**2)
    ax.legend(loc="lower left", fontsize=9)
    ax.set_xlim(PATHS[0] * 0.7, PATHS[-1] * 3.2)
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "greeks_variance.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nLikelihood ratio is {ratio:.1f}x noisier than pathwise "
          f"at equal path count ({ratio**2:.0f}x in variance).")
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    exact, rows = reconciliation_rows()
    print(f"Contract: S={OPT.spot:g} K={OPT.strike:g} T={OPT.maturity:g} "
          f"r={OPT.rate:g} q={OPT.div_yield:g} sigma={OPT.vol:g} "
          f"({OPT.option_type})\n")
    print_table(exact, rows)
    path = variance_figure(args.outdir)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
