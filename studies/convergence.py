"""Measure the convergence order of every scheme and plot the evidence.

Run::

    python studies/convergence.py --outdir docs/figures

Writes ``convergence.png`` and prints the markdown tables that appear in the
README, so the numbers quoted there are always reproducible.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from _style import (  # noqa: E402
    MARKERS,
    SERIES,
    apply_style,
    direct_label,
    plt,
    reference_slope,
)
from pricing import VanillaOption, analytic, lattice, montecarlo, pde  # noqa: E402
from pricing.convergence import observed_order, run_study  # noqa: E402

OPT = VanillaOption(spot=100.0, strike=100.0, maturity=1.0, rate=0.05, vol=0.2)
REFERENCE = analytic.price(OPT)

DETERMINISTIC_STEPS = [50, 100, 200, 400, 800]
MC_PATHS = [1_000, 4_000, 16_000, 64_000, 256_000]
MC_SEEDS = 40

# Theoretical orders, and how far the measured value may drift before CI fails.
EXPECTED = {
    "Crank-Nicolson": (2.0, 0.15),
    "Binomial (CRR)": (1.0, 0.15),
    "Implicit": (1.0, 0.7),  # pre-asymptotic; drifts down to 1 as the grid refines
    "Monte Carlo": (0.5, 0.12),
}


def deterministic_studies():
    return [
        run_study(
            lambda m: pde.price(
                OPT, space_steps=m, time_steps=m, theta=pde.CRANK_NICOLSON
            ),
            REFERENCE,
            DETERMINISTIC_STEPS,
            "Crank-Nicolson",
        ),
        run_study(
            lambda m: pde.price(OPT, space_steps=m, time_steps=m, theta=pde.IMPLICIT),
            REFERENCE,
            DETERMINISTIC_STEPS,
            "Implicit",
        ),
        run_study(
            lambda n: lattice.price_averaged(OPT, n),
            REFERENCE,
            DETERMINISTIC_STEPS,
            "Binomial (CRR)",
        ),
    ]


def monte_carlo_curves():
    """RMS error over independent seeds, for each variance-reduction setting."""
    settings = [
        ("Plain", {}),
        ("Antithetic", {"antithetic": True}),
        ("Antithetic + control", {"antithetic": True, "control_variate": True}),
    ]
    curves = {}
    for label, kwargs in settings:
        rms = []
        for n in MC_PATHS:
            errors = [
                montecarlo.price(OPT, n, seed=s, **kwargs).estimate - REFERENCE
                for s in range(MC_SEEDS)
            ]
            rms.append(float(np.sqrt(np.mean(np.square(errors)))))
        curves[label] = np.array(rms)
    return curves


def plot(studies, mc_curves, outdir: Path) -> Path:
    apply_style()
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # Crank-Nicolson and the binomial tree land within 30% of each other at the
    # finest grid, so their end labels are nudged apart on the log axis.
    label_offsets = {"Crank-Nicolson": 9.0, "Implicit": 0.0, "Binomial (CRR)": -9.0}
    for i, study in enumerate(studies):
        ax_left.loglog(
            study.steps,
            study.errors,
            marker=MARKERS[i],
            color=SERIES[i],
            label=f"{study.label} (order {study.order:.2f})",
            zorder=3,
        )
        direct_label(
            ax_left,
            study.steps[-1],
            study.errors[-1],
            f"{study.order:.2f}",
            SERIES[i],
            dy=label_offsets[study.label],
        )

    # Guides sit in the empty upper-right quadrant rather than over the data.
    reference_slope(ax_left, 260, 9e-2, 1.0, 850, "slope -1")
    reference_slope(ax_left, 260, 9e-2, 2.0, 850, "slope -2")
    ax_left.set_xlabel("grid steps  (space = time)")
    ax_left.set_ylabel("absolute pricing error")
    ax_left.set_title("Deterministic schemes attain their theoretical order")
    ax_left.legend(loc="lower left", fontsize=9)

    for i, (label, rms) in enumerate(mc_curves.items()):
        ax_right.loglog(
            MC_PATHS,
            rms,
            marker=MARKERS[i],
            color=SERIES[i],
            label=label,
            zorder=3,
        )
    reference_slope(ax_right, 1300, 1.1e-1, 0.5, 3e5, "slope -1/2")
    ax_right.set_xlabel("paths")
    ax_right.set_ylabel(f"RMS error over {MC_SEEDS} seeds")
    ax_right.set_title("Monte Carlo: no bias floor, variance reduction shifts the level")
    ax_right.legend(loc="lower left", fontsize=9)

    fig.suptitle(
        f"Vanilla European call, S=K=100, r=5%, sigma=20%, T=1  "
        f"(reference {REFERENCE:.6f})",
        fontsize=10,
        color="#52514e",
        y=1.0,
    )
    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / "convergence.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("docs/figures"))
    parser.add_argument(
        "--check-orders",
        action="store_true",
        help="exit non-zero if any measured order drifts from theory",
    )
    args = parser.parse_args()

    studies = deterministic_studies()
    mc_curves = monte_carlo_curves()
    mc_order = observed_order(MC_PATHS, mc_curves["Plain"])

    print(f"Reference (closed form): {REFERENCE:.10f}\n")
    for study in studies:
        print(f"### {study.label} -- observed order {study.order:.3f}")
        print(study.table())
        print()

    print("### Monte Carlo\n")
    print("| paths | " + " | ".join(mc_curves) + " |")
    print("|---:" * (len(mc_curves) + 1) + "|")
    for j, n in enumerate(MC_PATHS):
        cells = " | ".join(f"{rms[j]:.2e}" for rms in mc_curves.values())
        print(f"| {n:,} | {cells} |")
    print(f"\nObserved order (plain): {mc_order:.3f}")
    final = {k: v[-1] for k, v in mc_curves.items()}
    print(
        f"Variance reduction at {MC_PATHS[-1]:,} paths: "
        f"{final['Plain'] / final['Antithetic + control']:.2f}x lower RMS error "
        f"({(final['Plain'] / final['Antithetic + control']) ** 2:.2f}x in variance)"
    )

    path = plot(studies, mc_curves, args.outdir)
    print(f"\nWrote {path}")

    if args.check_orders:
        measured = {s.label: s.order for s in studies}
        measured["Monte Carlo"] = mc_order
        failures = [
            f"{name}: expected {want:.2f} +/- {tol:.2f}, measured {measured[name]:.3f}"
            for name, (want, tol) in EXPECTED.items()
            if abs(measured[name] - want) > tol
        ]
        if failures:
            print("\nORDER CHECK FAILED:", *failures, sep="\n  ")
            return 1
        print("\nOrder check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
