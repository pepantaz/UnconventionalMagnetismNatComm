"""Regression values taken from the C++ implementation (multilayer_greens_function.cpp)."""
import numpy as np
from unconventional_magnetism import mf_coupling, mf_coupling_fs, mf_hexagonal, get_a0S


def test_free_space_square():
    np.testing.assert_allclose(mf_coupling_fs(20, 500, 100, 1, 1),
                               [2.787677103534e-09, 2.787677103534e-09, -5.575354207067e-09], rtol=1e-9)


def test_multilayer_hexagonal_and_square():
    e, mus = [1.0, 10.0], [1.0, 1.0]
    np.testing.assert_allclose(mf_hexagonal(6, 400, 100, [0.0], e, mus),
                               [-2.636681712544e-09, -2.337103142984e-09, -4.973784855529e-09], rtol=1e-7)
    np.testing.assert_allclose(mf_coupling(6, 400, 100, [0.0], e, mus),
                               [-2.186773011666e-09, -2.186773011666e-09, -4.373546023332e-09], rtol=1e-7)


def test_critical_a():
    a0, _ = get_a0S(1.0)
    assert abs(a0 - 0.5042495) < 2e-3
