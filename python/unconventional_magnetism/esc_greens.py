"""Electrostatic (quasi-static) multilayer coupling tensor.

Port of ``ElectroS_Coupling`` and helpers from ``multilayer_greens_function.cpp``.

The C++ code evaluates, for every lattice site, a Sommerfeld-type integral along the
positive and negative imaginary k_rho axes with a chunked Simpson rule.  Here the same
quadrature (chunk = 2, 200 sub-intervals, stop when a chunk contributes < 1e-10, start at
1e-16) is used, but it is vectorised over many sites at once.  Because the integrals only
depend on the scaled geometry (rho/L = 1, z/L, d/L) and not on the in-plane angle phi,
sites at equal distance L share one integral.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np
from scipy.special import kv

PI = np.pi

_CHUNK = 2.0
_N_PER_CHUNK = 200
_MAX_CHUNKS = 200
_ABS_TOL = 1e-10
_T_START = 1e-16


# --------------------------------------------------------------------------- helpers
def _layer_index_desc(ds: np.ndarray, z: float) -> int:
    idx = 0
    while idx < len(ds) and ds[idx] > z:
        idx += 1
    return idx


def _esc_fp(eps_i: complex, eps_j: complex) -> complex:
    """Electrostatic p reflection coefficient (numerically safe branch, as in Julia)."""
    if abs(eps_i) > abs(eps_j):
        return (eps_j / eps_i - 1.0) / (1.0 + eps_j / eps_i)
    return (1.0 - eps_i / eps_j) / (eps_i / eps_j + 1.0)


def _ampl_rat_p(F, BoA, dp, kpz, kcz):
    return ((F * np.exp(1j * dp * (kpz + kcz)) + BoA * np.exp(-1j * dp * (kpz - kcz)))
            / (np.exp(1j * dp * (kpz - kcz)) + F * BoA * np.exp(-1j * dp * (kpz + kcz))))


def _ampl_rat_m(F, AoB, dc, knz, kcz):
    return ((F * np.exp(-1j * dc * (knz + kcz)) + AoB * np.exp(1j * dc * (knz - kcz)))
            / (np.exp(-1j * dc * (knz - kcz)) + F * AoB * np.exp(1j * dc * (knz + kcz))))


def _gamma_p(eps1, mu1, kz1, eps2, mu2, kz2):
    """(gamma_pab, gamma_paz) of the C++ ``gamma_sp`` (s-channel is not needed here)."""
    g_ab = mu1 * kz2 * (eps2 * kz1 + eps1 * kz2) / (2.0 * mu2 * kz1 * eps2 * kz2)
    g_az = mu1 * (eps2 * kz1 + eps1 * kz2) / (2.0 * mu2 * eps2 * kz2)
    return g_ab, g_az


@lru_cache(maxsize=None)
def _bessel_k_chunk(c: int):
    """t-nodes of chunk ``c`` and K_0, K_2 on them (independent of the geometry)."""
    a = _T_START + c * _CHUNK
    h = _CHUNK / _N_PER_CHUNK
    t = a + h * np.arange(_N_PER_CHUNK + 1)
    return t, kv(0, t), kv(2, t)


def _hankel(n: int, K: np.ndarray, use_h1: bool) -> np.ndarray:
    """H1_n(i x) or H2_n(-i x) expressed through K_n(x)."""
    if use_h1:
        return (2.0 / (PI * 1j)) * np.exp(-1j * n * PI / 2.0) * K
    return -(2.0 / (PI * 1j)) * np.exp(1j * n * PI / 2.0) * K


# ------------------------------------------------------------------- the integrands
def _integrands(t, K0, K2, sign, ds, eps, mu, l, lp, z, zp):
    """Ip1, Ip2, Ip5, Ip9, Ip11 on the contour k_rho = sign * i t.

    ``ds`` has shape (n, nd); ``z``/``zp`` shape (n, 1); returns 5 arrays (n, nt).
    """
    krho = 1j * sign * t                       # (nt,)
    kz = 1j * krho                             # purely real; identical in every layer
    nlay = len(eps)
    plus_case = bool(z.flat[0] >= zp.flat[0])

    # --- reflection amplitude ratios (p polarisation; s has F = 0 and is unused) ---
    BoA = np.zeros((ds.shape[0], t.size), dtype=complex)
    if lp >= 1:
        fp = _esc_fp(eps[1], eps[0])
        BoA = fp * np.exp(1j * 2.0 * ds[:, 0:1] * kz)
    for i in range(2, lp + 1):
        fp = _esc_fp(eps[i], eps[i - 1])
        BoA = _ampl_rat_p(fp, BoA, ds[:, i - 1:i], kz, kz)

    AoB = np.zeros_like(BoA)
    for ii in range(nlay - 1, lp, -1):
        i = ii - 1
        fp = _esc_fp(eps[i], eps[i + 1])
        AoB = _ampl_rat_m(fp, AoB, ds[:, i:i + 1], kz, kz)

    # --- amplitudes in the source layer ---
    eip = np.exp(1j * kz * zp)
    eim = np.exp(-1j * kz * zp)
    den = 1.0 - BoA * AoB
    if plus_case:
        Ap_ab = AoB * (BoA * eim - eip) / den
        Bp_ab = -BoA * (AoB * eip - eim) / den
    else:
        Ap_ab = -AoB * (BoA * eim - eip) / den
        Bp_ab = BoA * (AoB * eip - eim) / den
    Ap_az = AoB * (BoA * eim + eip) / den
    Bp_az = BoA * (AoB * eip + eim) / den

    # a00 == a01 and a10 == a11 for the whole propagation, so two tracks suffice.
    ab = (Ap_ab, Bp_ab)
    az = (Ap_az, Bp_az)

    def step(AB_ab, AB_az, d, fp, g_ab, g_az, kz_far, kz_near):
        epsum = np.exp(1j * d * (kz_far + kz_near))
        emsum = np.exp(-1j * d * (kz_far + kz_near))
        epdif = np.exp(1j * d * (kz_far - kz_near))
        emdif = np.exp(-1j * d * (kz_far - kz_near))

        def apply(AB, g):
            A, B = AB
            return g * (epdif * A + fp * epsum * B), g * (fp * emsum * A + emdif * B)

        return apply(AB_ab, g_ab), apply(AB_az, g_az)

    if plus_case:                                   # AmplLPl
        for ii in range(lp, l, -1):
            i = ii - 1
            fp = _esc_fp(eps[i], eps[i + 1])
            g_ab, g_az = _gamma_p(eps[i], mu[i], kz, eps[i + 1], mu[i + 1], kz)
            ab, az = step(ab, az, ds[:, i:i + 1], fp, g_ab, g_az, kz, kz)
    else:                                           # AmplLMn
        for i in range(lp + 1, l + 1):
            fp = _esc_fp(eps[i], eps[i - 1])
            g_ab, g_az = _gamma_p(eps[i], mu[i], kz, eps[i - 1], mu[i - 1], kz)
            ab, az = step(ab, az, ds[:, i - 1:i], fp, g_ab, g_az, kz, kz)

    # --- field integrands in layer l ---
    use_h1 = sign > 0
    b0 = _hankel(0, K0, use_h1)
    b2 = _hankel(2, K2, use_h1)
    b1_over_rho = krho * 0.5 * (b0 + b2)
    b1 = b1_over_rho                               # rho = 1 (scaled units)
    b0krho = krho * b0

    epsmu = eps[l] * mu[l]
    ez_p = np.exp(1j * kz * z)
    ez_m = np.exp(-1j * kz * z)

    mix_ab = ab[0] * ez_p - ab[1] * ez_m           # mix(..., plus_sign=False)
    mix_az = az[0] * ez_p + az[1] * ez_m           # mix(..., plus_sign=True)

    fxx = mix_ab if plus_case else -mix_ab
    fxz = mix_ab
    fzx = mix_az if plus_case else -mix_az
    fzz = mix_az

    kz_over = kz / epsmu
    k2_over = krho * krho / epsmu
    Ip1 = kz_over * b0krho * fxx
    Ip2 = kz_over * b1_over_rho * fxx
    Ip5 = -1j * k2_over * b1 * fxz
    Ip9 = -1j * k2_over * b1 * fzx
    Ip11 = (k2_over / kz) * b0krho * fzz

    jac = 1j * sign                                # dk_rho/dt
    return [jac * v for v in (Ip1, Ip2, Ip5, Ip9, Ip11)]


def _esc_integrals(z, zp, ds, eps, mu):
    """Averaged (+i / -i contour) integrals, shape (n, 5) complex.

    ``z``, ``zp``: (n,) scaled heights; ``ds``: (n, nd) scaled layer thicknesses.
    """
    n = z.size
    l = _layer_index_desc(ds[0], z[0])
    lp = _layer_index_desc(ds[0], zp[0])
    zc = z[:, None]
    zpc = zp[:, None]

    out = np.zeros((n, 5), dtype=complex)
    for sign in (+1, -1):
        total = np.zeros((n, 5), dtype=complex)
        active = np.arange(n)
        for c in range(_MAX_CHUNKS):
            if active.size == 0:
                break
            t, K0, K2 = _bessel_k_chunk(c)
            ints = _integrands(t, K0, K2, sign, ds[active], eps, mu, l, lp,
                               zc[active], zpc[active])
            h = _CHUNK / _N_PER_CHUNK
            w = np.full(t.size, 2.0)
            w[1::2] = 4.0
            w[0] = w[-1] = 1.0
            part = np.stack([(v * w).sum(axis=1) * h / 3.0 for v in ints], axis=1)
            total[active] += part
            active = active[np.abs(part).sum(axis=1) >= _ABS_TOL]
        out += 0.5 * total
    return out


def _integs_to_G(Ip, phi, L):
    """``integs2G_ESC``: (n,5) integrals + angle -> (n,3,3) real tensor."""
    Ip1, Ip2, Ip5, Ip9, Ip11 = (Ip[:, k] for k in range(5))
    s, c, c2 = np.sin(phi), np.cos(phi), np.cos(2.0 * phi)
    F = np.empty((Ip.shape[0], 3, 3), dtype=complex)
    F[:, 0, 0] = Ip1 * c * c - Ip2 * c2
    F[:, 0, 1] = F[:, 1, 0] = (Ip1 - 2.0 * Ip2) * s * c
    F[:, 0, 2] = Ip5 * c
    F[:, 1, 1] = Ip1 * s * s + Ip2 * c2
    F[:, 1, 2] = Ip5 * s
    F[:, 2, 0] = Ip9 * c
    F[:, 2, 1] = Ip9 * s
    F[:, 2, 2] = Ip11
    return (-1.0 / (4.0 * PI * np.asarray(L) ** 3))[:, None, None] * F.imag


def _check_layers(ds, epss, mus):
    if len(epss) != len(mus):
        raise ValueError("epss and mus must have same size")
    if len(epss) != len(ds) + 1:
        raise ValueError("Need number of layers = len(ds) + 1")


# --------------------------------------------------------------------------- public
def electro_s_coupling(L, phi, z, zp, ds, epss, mus):
    """Single-site coupling tensor (3x3), scaled-units interface of ``ElectroS_Coupling``.

    ``z``, ``zp`` and ``ds`` are already divided by ``L`` and rho/L = 1, exactly as the
    C++ callers pass them.
    """
    ds = np.atleast_1d(np.asarray(ds, dtype=float))
    epss = [complex(e) for e in epss]
    mus = [complex(m) for m in mus]
    _check_layers(ds, epss, mus)
    Ip = _esc_integrals(np.array([z], float), np.array([zp], float), ds[None, :], epss, mus)
    return _integs_to_G(Ip, np.array([phi]), np.array([L]))[0]


def esc_coupling_sites(dx, dy, z, ds, epss, mus):
    """Coupling tensors (n,3,3) for sites at in-plane displacement (dx, dy) = r - r'.

    Source and field point both sit at height ``z``; ``ds`` are absolute thicknesses.
    Equivalent to calling ``electro_s_coupling`` per site with L = rho, but sites with the
    same distance share one integral.
    """
    dx = np.asarray(dx, float).ravel()
    dy = np.asarray(dy, float).ravel()
    ds = np.atleast_1d(np.asarray(ds, float))
    epss = [complex(e) for e in epss]
    mus = [complex(m) for m in mus]
    _check_layers(ds, epss, mus)

    L = np.hypot(dx, dy)
    phi = np.arctan2(dy, dx)
    key = np.round(L, 8)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    Lu = L[first]
    Ip = _esc_integrals(z / Lu, z / Lu, ds[None, :] / Lu[:, None], epss, mus)
    return _integs_to_G(Ip[inv.ravel()], phi, L)
