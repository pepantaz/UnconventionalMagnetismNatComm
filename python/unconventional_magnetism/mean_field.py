"""Mean-field phase-transition helpers (ports of ``get_S``, ``get_a0S``, ``get_a0F``)."""

from __future__ import annotations

import numpy as np


def get_S(a, h, a0, x0):
    """Two non-trivial solutions of  S = tanh(4 a h S^3)/h  (grid search, as in the C++ code)."""
    sol = np.zeros(2)
    if a >= a0:
        def sec(x):
            return np.abs(x - np.tanh(4.0 * a * h * x ** 3) / h)

        m1 = np.linspace(1e-3, x0, 2000)
        m2 = np.linspace(x0, 2.0001, 2000)
        sol[0] = m1[np.argmin(sec(m1))]
        sol[1] = m2[np.argmin(sec(m2))]
    return sol


def get_a0S(h):
    """Critical a = beta*Lambda_x at which a (triple) solution first appears.

    Returns ``(a0, m0)``; ``(0.0, 0.0)`` if none is found on the grid.
    """
    Na, Nm = 1000, 1000
    a = np.linspace(0.0, 6.0, Na)
    m = np.linspace(0.0, 2.0, Nm)
    dm = np.diff(m)
    im = np.arange(2, Nm)

    for ia in range(Na):
        sc = np.abs(m - np.tanh(4.0 * a[ia] * h * m ** 3) / h)
        ds = np.diff(sc) / dm
        cond = (ds[im - 2] * ds[im - 1] < 0.0) & \
               (np.minimum(np.minimum(sc[im], sc[im - 1]), sc[im - 2]) < 1e-2)
        idx = np.flatnonzero(cond)
        if idx.size >= 3:
            return float(a[ia]), float(m[im[idx[2]]])
    return 0.0, 0.0


def _log_cosh(x):
    return np.logaddexp(x, -x) - np.log(2.0)


def get_a0F(h):
    """Critical a at which the free energy acquires a minimum below zero (0.0 if none)."""
    Na, Nm = 1000, 500
    a = np.linspace(0.0, 6.0, Na)
    m = np.linspace(0.0, 2.0, Nm)
    dm = np.diff(m)
    im = np.arange(2, Nm)

    for ia in range(Na):
        fe = 3.0 * a[ia] * h * h * m ** 4 - _log_cosh(4.0 * a[ia] * h * m ** 3)
        ds = np.diff(fe) / dm
        cond = (ds[im - 2] * ds[im - 1] < 0.0) & (np.minimum(fe[im], fe[im - 1]) < 0.0)
        if cond.any():
            return float(a[ia])
    return 0.0
