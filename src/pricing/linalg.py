"""Tridiagonal solvers written by hand.

The theta-scheme below only ever produces constant-coefficient tridiagonal
systems, so the Thomas algorithm (an LU factorisation specialised to a
tridiagonal matrix, :math:`O(M)` rather than :math:`O(M^3)`) is all that is
needed. PSOR handles the American case, where the linear system becomes a
linear complementarity problem.
"""

from __future__ import annotations

import numpy as np


def thomas(lower: float, diag: float, upper: float, rhs: np.ndarray) -> np.ndarray:
    """Solve a constant-coefficient tridiagonal system ``A x = rhs``.

    ``A`` has ``lower`` on the subdiagonal, ``diag`` on the diagonal and
    ``upper`` on the superdiagonal.

    Notes
    -----
    No pivoting is performed. That is safe here because the theta-scheme
    matrix is diagonally dominant for every admissible parameter set, which
    is exactly the condition under which the Thomas algorithm is stable.
    """
    n = rhs.shape[0]
    c_star = np.empty(n)
    d_star = np.empty(n)

    beta = diag
    if abs(beta) < 1e-300:
        raise ZeroDivisionError("zero pivot in Thomas algorithm")
    c_star[0] = upper / beta
    d_star[0] = rhs[0] / beta

    for i in range(1, n):
        beta = diag - lower * c_star[i - 1]
        if abs(beta) < 1e-300:
            raise ZeroDivisionError(f"zero pivot at row {i}")
        c_star[i] = upper / beta
        d_star[i] = (rhs[i] - lower * d_star[i - 1]) / beta

    x = np.empty(n)
    x[-1] = d_star[-1]
    for i in range(n - 2, -1, -1):
        x[i] = d_star[i] - c_star[i] * x[i + 1]
    return x


def psor(
    lower: float,
    diag: float,
    upper: float,
    rhs: np.ndarray,
    obstacle: np.ndarray,
    *,
    guess: np.ndarray | None = None,
    omega: float = 1.5,
    tol: float = 1e-10,
    max_iter: int = 10_000,
) -> np.ndarray:
    """Projected SOR for the linear complementarity problem.

    Solves ``x >= obstacle`` with ``A x >= rhs`` and complementary slackness,
    which is the variational form of an American option's free boundary.

    Returns
    -------
    The solution vector. Raises if the iteration fails to converge, rather
    than silently returning a half-relaxed answer.
    """
    x = obstacle.copy() if guess is None else np.maximum(guess, obstacle)
    n = x.shape[0]

    for _ in range(max_iter):
        err = 0.0
        for i in range(n):
            residual = rhs[i]
            if i > 0:
                residual -= lower * x[i - 1]
            if i < n - 1:
                residual -= upper * x[i + 1]
            candidate = x[i] + omega * (residual / diag - x[i])
            candidate = max(candidate, obstacle[i])
            err = max(err, abs(candidate - x[i]))
            x[i] = candidate
        if err < tol:
            return x

    raise RuntimeError(f"PSOR failed to converge in {max_iter} sweeps")
