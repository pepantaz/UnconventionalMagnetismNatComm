"""Python port of the C++ code reproducing the figures of
"Unconventional magnetism mediated by spin-phonon-photon coupling"."""

from .esc_greens import electro_s_coupling, esc_coupling_sites
from .lattices import (mf_coupling, mf_coupling_fs, mf_hexagonal, mf_hexagonal_fs,
                       rotate_esc, rotate_esc_3quarter)
from .mean_field import get_S, get_a0F, get_a0S
from .params import SpinPhononPhotonResult, ev_to_kelvin, spin_phonon_photon_params

__all__ = [
    "electro_s_coupling", "esc_coupling_sites", "mf_coupling", "mf_coupling_fs",
    "mf_hexagonal", "mf_hexagonal_fs", "rotate_esc", "rotate_esc_3quarter",
    "get_S", "get_a0F", "get_a0S", "SpinPhononPhotonResult", "ev_to_kelvin",
    "spin_phonon_photon_params",
]
