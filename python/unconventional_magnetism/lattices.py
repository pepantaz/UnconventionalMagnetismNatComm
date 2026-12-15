"""Lattice sums of the dipolar coupling tensors (square and hexagonal lattices)."""

from __future__ import annotations

import numpy as np

from .esc_greens import esc_coupling_sites

PI = np.pi


# ---------------------------------------------------------------- rotations
def rotate_esc(theta, esc):
    """Ri @ esc @ R for a rotation by ``theta`` about z; ``esc`` may be (3,3) or (n,3,3)."""
    theta = np.asarray(theta, float)
    c, s = np.cos(theta), np.sin(theta)
    R = np.zeros(theta.shape + (3, 3))
    R[..., 0, 0] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    R[..., 1, 1] = c
    R[..., 2, 2] = 1.0
    Ri = np.swapaxes(R, -1, -2)
    return Ri @ esc @ R


def rotate_esc_3quarter(esc):
    """Images of ``esc`` rotated by pi/2, pi and 3pi/2 (same order as the C++ code)."""
    Rpi2 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    Rpi = np.array([[-1., 0., 0.], [0., -1., 0.], [0., 0., 1.]])
    R3pi2 = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
    return [R.T @ esc @ R for R in (Rpi2, Rpi, R3pi2)]


# ------------------------------------------------------------ free space
def free_space_coupling(dr, epsb, mub):
    """Static dipole-dipole tensor for displacement vectors ``dr`` (..., 3)."""
    dr = np.asarray(dr, float)
    n = np.linalg.norm(dr, axis=-1)
    e = dr / n[..., None]
    lam = 3.0 * e[..., :, None] * e[..., None, :] - np.eye(3)
    return lam / (4.0 * PI * n ** 3 * epsb * mub)[..., None, None]


def _fold(E):
    """Sum over the four C4 images of an octant tensor: diag of the ``block`` in the C++ code."""
    xx = 2.0 * (E[..., 0, 0] + E[..., 1, 1])
    zz = 4.0 * E[..., 2, 2]
    return np.stack([xx, xx, zz], axis=-1)


# ------------------------------------------------------------ square lattice
def _square_octant_sites(Np, a):
    """Displacements r - r' for the octant sites: axis, strictly-inside, diagonal."""
    p = np.arange(1, Np + 1)
    axis = np.stack([-p * a, np.zeros_like(p, dtype=float)], axis=1)
    diag = np.stack([-p * a, -p * a], axis=1)
    P, Q = np.meshgrid(p, p, indexing="ij")
    m = Q < P
    gen = np.stack([-P[m] * a, -Q[m] * a], axis=1)
    return axis, gen, diag, P[m], Q[m]


def mf_coupling_fs(Np, spacing, z, epsb, mub):
    """Free-space mean-field couplings (Lx, Ly, Lz) of a square lattice (``MF_Coupling_FS``)."""
    axis, gen, diag, P, Q = _square_octant_sites(Np, spacing)

    def ect(xy):
        dr = np.concatenate([xy, np.zeros((len(xy), 1))], axis=1)
        return free_space_coupling(dr, epsb, mub)

    E_axis, E_gen, E_diag = ect(axis), ect(gen), ect(diag)
    theta = np.arccos(-2.0 * P * Q / (P ** 2 + Q ** 2))
    E_rot = rotate_esc(theta, E_gen)
    return (_fold(E_axis).sum(0) + _fold(E_gen).sum(0)
            + _fold(E_rot).sum(0) + _fold(E_diag).sum(0))


def mf_coupling(Np, spacing, z, ds, epss, mus):
    """Multilayer (scattered) mean-field couplings of a square lattice (``MF_Coupling``)."""
    axis, gen, diag, P, Q = _square_octant_sites(Np, spacing)
    allxy = np.concatenate([axis, gen, diag])
    E = esc_coupling_sites(allxy[:, 0], allxy[:, 1], z, ds, epss, mus)
    na, ng = len(axis), len(gen)
    E_axis, E_gen, E_diag = E[:na], E[na:na + ng], E[na + ng:]
    theta = np.arccos(-2.0 * P * Q / (P ** 2 + Q ** 2))
    E_rot = rotate_esc(theta, E_gen)
    return (_fold(E_axis).sum(0) + _fold(E_gen).sum(0)
            + _fold(E_rot).sum(0) + _fold(E_diag).sum(0))


# ---------------------------------------------------------- hexagonal lattice
def _hex_displacements(Np, a):
    """Displacements r - r' (x, y) for all sites except the origin."""
    th1 = 30.0 * PI / 180.0
    th2 = th1 + 120.0 * PI / 180.0
    ix, iy = np.meshgrid(np.arange(-Np, Np + 1), np.arange(-Np, Np + 1), indexing="ij")
    keep = ~((ix == 0) & (iy == 0))
    ix, iy = ix[keep], iy[keep]
    xp = ix * a * np.cos(th1) + iy * a * np.cos(th2)
    yp = ix * a * np.sin(th1) + iy * a * np.sin(th2)
    return -xp, -yp


def mf_hexagonal_fs(Np, spacing, z, epsb, mub):
    """Free-space mean-field couplings (Lx, Ly, Lz) of a hexagonal lattice."""
    dx, dy = _hex_displacements(Np, spacing)
    dr = np.stack([dx, dy, np.zeros_like(dx)], axis=1)
    E = free_space_coupling(dr, epsb, mub).sum(0)
    return np.diag(E).copy()


def mf_hexagonal(Np, spacing, z, ds, epss, mus):
    """Multilayer (scattered) mean-field couplings of a hexagonal lattice."""
    dx, dy = _hex_displacements(Np, spacing)
    E = esc_coupling_sites(dx, dy, z, ds, epss, mus).sum(0)
    return np.diag(E).copy()
