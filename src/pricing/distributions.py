"""Normal distribution helpers.

Implemented on top of :func:`math.erf` so the library depends on numpy alone.
"""

from __future__ import annotations

import math

import numpy as np

_SQRT_2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

_erf = np.vectorize(math.erf, otypes=[float])


def norm_cdf(x):
    """Standard normal CDF, accurate to double precision."""
    return 0.5 * (1.0 + _erf(np.asarray(x, dtype=float) / _SQRT_2))


def norm_pdf(x):
    """Standard normal PDF."""
    x = np.asarray(x, dtype=float)
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)
