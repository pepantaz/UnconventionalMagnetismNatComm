"""Figure drivers: Fig. 1b, Fig. 2 and Fig. 3b (ports of the C++ figure functions)."""

from __future__ import annotations

import os
from typing import Optional

import matplotlib

import numpy as np

from .lattices import (free_space_coupling, mf_coupling_fs, mf_hexagonal,
                       mf_hexagonal_fs, rotate_esc, rotate_esc_3quarter)
from .mean_field import get_S, get_a0F, get_a0S
from .params import ev_to_kelvin, spin_phonon_photon_params

PI = np.pi
ORANGE = "#E69F00"
BLUE = "#56B4E9"


def _plt():
    import matplotlib.pyplot as plt
    return plt


# =================================================================== Fig. 1b
def square_grid_couplings(Np, spacing, z, epsb, mub):
    """Free-space tensor on the full (2Np+1)^2 grid, filled from one octant by symmetry.

    Returns ``(xs, ECT)`` with ``ECT[ix, iy]`` a 3x3 tensor (same indexing as the C++ code).
    """
    a = spacing
    N = 2 * Np + 1
    xs = -Np * a + np.arange(N) * a
    ECT = np.zeros((N, N, 3, 3))

    def fs(x, y):
        return free_space_coupling(np.array([-x, -y, 0.0]), epsb, mub)

    for ix in range(Np + 1, N):
        E = fs(xs[ix], xs[Np])
        ECT[ix, Np] = E
        r1, r2, r3 = rotate_esc_3quarter(E)
        ECT[Np, ix], ECT[N - 1 - ix, Np], ECT[Np, N - 1 - ix] = r1, r2, r3

        for iy in range(Np + 1, ix):
            E = fs(xs[ix], xs[iy])
            ECT[ix, iy] = E
            r1, r2, r3 = rotate_esc_3quarter(E)
            ECT[N - 1 - iy, ix], ECT[N - 1 - ix, N - 1 - iy], ECT[iy, N - 1 - ix] = r1, r2, r3

            theta = np.arccos(-2.0 * xs[iy] / (xs[ix] + xs[iy] ** 2 / xs[ix]))
            Er = rotate_esc(theta, E)
            ECT[iy, ix] = Er
            r1, r2, r3 = rotate_esc_3quarter(Er)
            ECT[N - 1 - ix, iy], ECT[N - 1 - iy, N - 1 - ix], ECT[ix, N - 1 - iy] = r1, r2, r3

        E = fs(xs[ix], xs[ix])
        ECT[ix, ix] = E
        r1, r2, r3 = rotate_esc_3quarter(E)
        ECT[N - 1 - ix, ix], ECT[N - 1 - ix, N - 1 - ix], ECT[ix, N - 1 - ix] = r1, r2, r3
    return xs, ECT


def make_fig1b(outdir: str = ".", Np=50, spacing=100.0, z=100.0, eps_b=1.0, mu_b=1.0,
               fr=100.0, fp=1.0, fgamma=0.01, eps_d=1.0, rd=100.0, density=6.4,
               lattice=1.0, magnetoelastic=1e6, nb=1.0) -> str:
    plt = _plt()
    from matplotlib.colors import SymLogNorm

    params = spin_phonon_photon_params(fr, fp, fgamma, eps_d, rd, density, lattice,
                                       magnetoelastic, nb)
    w0_mevnm3 = params.w0_evnm3 * 1000.0

    xs, ECT = square_grid_couplings(Np, spacing, z, eps_b, mu_b)
    M = ECT * w0_mevnm3
    comps = [("xx", (0, 0)), ("yy", (1, 1)), ("xy", (0, 1)), ("zz", (2, 2))]

    norm = SymLogNorm(linthresh=1e-3, linscale=1.0, vmin=-1.0, vmax=1.0, base=10)
    ext = [xs[0] / 1000, xs[-1] / 1000, xs[0] / 1000, xs[-1] / 1000]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2), constrained_layout=True)
    im = None
    for ax, (name, (i, j)) in zip(axes, comps):
        # ECT[ix, iy] -> image[row=iy, col=ix], y increasing upwards
        im = ax.imshow(M[:, :, i, j].T, origin="lower", extent=ext, cmap="jet",
                       norm=norm, interpolation="nearest")
        ax.set_title(name)
        ax.set_xlabel("x (um)")
        ax.set_ylabel("y (um)")
    fig.colorbar(im, ax=axes, shrink=0.9)
    path = os.path.join(outdir, "Fig1b.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return path


# ===================================================================== Fig. 2
def make_fig2(outdir: str = ".", Np: int = 100) -> str:
    plt = _plt()
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(21, 3.6), constrained_layout=True)

    # ---- panel 1
    m = np.linspace(-1.05, 1.05, 5000)
    a1, a3, a4 = 1.0, 0.504249509916091, 0.2
    ax1.plot(m, m, "--")
    for aa in (a1, a3, a4):
        ax1.plot(m, np.tanh(4.0 * aa * m ** 3))
    ax1.set_xlabel("<Sx>")
    ax1.set_ylabel("tanh(4 beta Lambda_x <Sx>^3)")
    ax1.set_title("Panel 1")

    # ---- panel 2
    for h, color in ((1.0, "black"), (np.sqrt(2.0), ORANGE)):
        a0, m0 = get_a0S(h)
        a0F = get_a0F(h)
        for lo, hi, n in ((a0, a0F, 30), (a0F, 1.5, 20), (1.5, 500.0, 400)):
            a = np.linspace(lo, hi, n)
            S = np.array([get_S(av, h, a0, m0) for av in a])
            x = a0 / a
            ax2.plot(x, S[:, 0], color=color, linestyle=":")
            ax2.plot(x, S[:, 1], color=color)
    ax2.set_xlabel("T/Tc")
    ax2.set_ylabel("|<Sx>|")
    ax2.set_title("Panel 2")

    # ---- panel 3
    a = np.linspace(300.0, 1000.0, 20)
    MF_hex = np.array([mf_hexagonal_fs(Np, ai, 100.0, 1.0, 1.0) for ai in a])
    MF_sqr = np.array([mf_coupling_fs(Np, ai, 100.0, 1.0, 1.0) for ai in a])

    params = spin_phonon_photon_params(100.0, 1.0, 0.01, 1.0, 100.0, 6.4, 1.0, 1e6, 1.0)
    w0 = params.w0_evnm3
    print("MF_sqr[0] = (%.3e, %.3e, %.3e)" % tuple(MF_sqr[0]))
    print("MF_hex[0] = (%.3e, %.3e, %.3e)" % tuple(MF_hex[0]))

    aS1D, _ = get_a0S(1.0)           # h1D = sqrt(Lx/Lx) = 1

    def tc_curves(MF):
        Lx, Ly = MF[:, 0] * w0, MF[:, 1] * w0
        Tc3 = np.empty_like(a)
        for i in range(len(a)):
            aS3D, _ = get_a0S(np.sqrt(1.0 + Lx[i] / Ly[i]))
            Tc3[i] = ev_to_kelvin(Lx[i] / aS3D)
        return Tc3, ev_to_kelvin(Lx / aS1D)

    for MF, color in ((MF_sqr, "black"), (MF_hex, ORANGE)):
        Tc3, Tc1 = tc_curves(MF)
        ax3.plot(a, Tc3, color=color)
        ax3.plot(a, Tc1, color=color, linestyle="--")
    ax3.set_xlabel("a (nm)")
    ax3.set_ylabel("Tc (K)")
    ax3.set_title("Panel 3")

    path = os.path.join(outdir, "Fig2.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return path


# ===================================================================== Fig. 3
def make_fig3(outdir: str = ".", Np: int = 50, n_z: int = 15) -> str:
    plt = _plt()

    rd = 100.0
    params = spin_phonon_photon_params(100.0, 1.0, 0.01, 1.0, rd, 6.4, 1.0, 1e6, 1.0)
    w0 = params.w0_evnm3
    a = 4.0 * rd
    mus = [1.0, 1.0]
    ds = [0.0]
    aS1D, _ = get_a0S(1.0)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)

    def add_branch(zvals, epss, color):
        print(f"Adding branch with epss = ({epss[0].real:.3e}, {epss[1].real:.3e})")
        Tc = np.empty(len(zvals))
        for i, zv in enumerate(zvals):
            MF_SC = mf_hexagonal(Np, a, zv, ds, epss, mus)
            MF_FS = mf_hexagonal_fs(Np, a, zv, 1.0, 1.0)
            Lx = (MF_FS[0] + MF_SC[0]) * w0
            Tc[i] = ev_to_kelvin(Lx / aS1D)
        ax.plot(zvals, Tc, color=color)

    branches = [([1.0, 2.5], ORANGE), ([1.0, 10.0], BLUE), ([1.0, -1e12], "black")]
    for lo, hi in ((0.0, 120.0), (120.0, 500.0)):
        zv = np.linspace(lo, hi, n_z)
        for epss, color in branches:
            add_branch(zv, [complex(e) for e in epss], color)

    ax.set_xlabel("d (nm)")
    ax.set_ylabel("Tc (K)")
    path = os.path.join(outdir, "Fig3b.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved {path}")
    return path
