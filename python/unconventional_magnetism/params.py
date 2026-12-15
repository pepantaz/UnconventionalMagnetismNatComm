"""Physical constants and the spin-phonon-photon parameters (port of ``SpinPhononPhotonParams``)."""

from __future__ import annotations

import math
from typing import NamedTuple

PI = math.pi
C0 = 2.99792458e8
HBAR = 1.0545718170e-34
EPS0 = 1e7 / (4 * PI * C0 * C0)
DEBYE = 1e-21 / C0
EV_TO_J = 1.60217662e-19
KB_EV_PER_K = 1.380649 * 6.241509e-5  # eV/K, same constant as the C++ code


def ev_to_kelvin(e_ev):
    """Energy in eV -> temperature in K (``eV2kBT`` in the C++ code)."""
    return e_ev / KB_EV_PER_K


class SpinPhononPhotonResult(NamedTuple):
    d: float
    b0_ev: float
    b0_over_hbar_omega: float
    meff: float
    w0_evnm3: float


def spin_phonon_photon_params(fr, fp, fgamma, eps_d, radius, density, lattice,
                              magnetoelastic, nb) -> SpinPhononPhotonResult:
    r = radius * 1e-9
    omega = 2.0 * PI * fr * C0 * 100.0
    hbar_omega = HBAR * omega

    V = 4.0 * PI * r ** 3 / 3.0
    oeps_d = 1.0 / (eps_d + 2.0)
    f0 = math.sqrt(1.0 + oeps_d - fgamma / 4.0)

    d = math.sqrt(9.0 * EPS0 * V * hbar_omega * fp / (2.0 * f0)) * oeps_d / DEBYE

    a = lattice * 1e-9
    # NOTE: kept verbatim from the C++ code (``density * sqrt(1e3)``).  Check the
    # units against the paper / original Julia code: g/cm^3 -> kg/m^3 would be
    # ``density * 1e3``.
    rho = density * math.sqrt(1e3)
    b0 = magnetoelastic * math.sqrt(2.0 * V * HBAR / rho / omega) / a
    b0_ev = b0 / EV_TO_J

    mu0 = 4.0 * PI * 1e-7
    meff = (3.0 * magnetoelastic * math.sqrt(fp) * oeps_d
            / (math.sqrt(2.0 * mu0) * omega * a * math.sqrt(rho) * nb * math.sqrt(f0)))

    num = 9.0 * V * V * magnetoelastic * magnetoelastic * fp
    den = 2.0 * omega * omega * a * a * rho * f0 * (eps_d + 2.0) ** 2
    w0 = num / den
    w0_evnm3 = w0 * 1e27 / EV_TO_J

    return SpinPhononPhotonResult(d, b0_ev, b0 / hbar_omega, meff, w0_evnm3)
