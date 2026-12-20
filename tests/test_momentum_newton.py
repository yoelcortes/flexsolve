# -*- coding: utf-8 -*-
"""
Test the momentumed Newton and combined momentumed Newton-SSI solvers using
the six-component, two-phase PT flash (Peng-Robinson) from Xiao and Sun,
ICCS 2026, LNCS 16783, 3-16.

"""
import numpy as np
import flexsolve as flx
from numba import njit
from numpy.testing import assert_allclose
import pytest

R = 8.314 # J/mol/K
T = -67.78 + 273.15 # K
P = 5.76e6 # Pa
# N2, C1, C2, C3, nC4, nC5
z = np.array([0.0200, 0.8866, 0.0492, 0.0246, 0.0098, 0.0098])
Pc = np.array([3.40, 4.60, 4.87, 4.24, 3.79, 3.37]) * 1e6
Tc = np.array([-146.77, -82.41, 32.36, 96.88, 152.19, 196.74]) + 273.15
omega = np.array([0.040, 0.008, 0.098, 0.152, 0.193, 0.251])
kij = np.array([
    [0.0000, 0.0180, 0.0390, 0.0460, 0.0470, 0.0480],
    [0.0180, 0.0000, 0.0050, 0.0100, 0.0145, 0.0182],
    [0.0390, 0.0050, 0.0000, 0.0017, 0.0032, 0.0048],
    [0.0460, 0.0100, 0.0017, 0.0000, 0.0012, 0.0024],
    [0.0470, 0.0145, 0.0032, 0.0012, 0.0000, 0.0008],
    [0.0480, 0.0182, 0.0048, 0.0024, 0.0008, 0.0000],
])
kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
a = 0.45724 * R * R * Tc * Tc / Pc * (1. + kappa * (1. - np.sqrt(T / Tc)))**2
b = 0.07780 * R * Tc / Pc
aij = np.sqrt(np.outer(a, a)) * (1. - kij)
K_Wilson = Pc / P * np.exp(5.37 * (1. + omega) * (1. - Tc / T))

def lnphi(x, liquid):
    """Return Peng-Robinson log fugacity coefficients."""
    ax = aij @ x
    A = (x @ ax) * P / (R * T)**2
    Bi = b * P / (R * T)
    B = x @ Bi
    Z = np.roots([1., B - 1., A - 3. * B * B - 2. * B, B * (B * B + B - A)])
    Z = Z[np.abs(Z.imag) < 1e-10].real
    Z = Z[Z > B]
    Z = Z.min() if liquid else Z.max()
    return (
        Bi / B * (Z - 1.) - np.log(Z - B) 
        - A / (2.**1.5 * B) * (2. * ax * P / (R * T)**2 / A - Bi / B)
        * np.log((Z + (1. + 2.**0.5) * B) / (Z + (1. - 2.**0.5) * B))
    )

def Rachford_Rice(V, K, counter=None):
    """Return the Rachford-Rice residual and its derivative."""
    Km1 = K - 1.
    x_over_z = 1. / (1. + V * Km1)
    y = (z * Km1 * x_over_z).sum()
    dydV = -(z * Km1 * Km1 * x_over_z * x_over_z).sum()
    return y, dydV

def substitution(K, V, counter):
    """Return partition coefficients given phase compositions."""
    counter[0] += 1
    x = z / (1. + V * (K - 1.))
    y = K * x
    return np.exp(lnphi(x / x.sum(), True) - lnphi(y / y.sum(), False))

def test_momentum_newton():
    f = lambda x: (x**3 - 40. + 2. * x, 3. * x * x + 2.)
    solution = 3.225240462791775
    assert_allclose(flx.momentum_newton(f, 5., ytol=1e-10), solution, rtol=1e-9)
    assert_allclose(flx.momentum_newton(f, 5., ytol=1e-10, momentum=0.), solution, rtol=1e-9)
    assert_allclose(flx.momentum_newton(f, 5., xtol=1e-9, ytol=1e-9, checkroot=True), solution, rtol=1e-9)
    assert_allclose(njit(flx.momentum_newton)(njit(f), 5., ytol=1e-10), solution, rtol=1e-9)
    with pytest.raises(RuntimeError):
        flx.momentum_newton(f, 5., ytol=1e-10, maxiter=3)
    
    # Momentum slows down an isolated scalar root
    n = [0]
    def f_counted(x):
        n[0] += 1
        return f(x)
    flx.momentum_newton(f_counted, 5., ytol=1e-10, momentum=0.)
    n_newton, n[0] = n[0], 0
    flx.momentum_newton(f_counted, 5., ytol=1e-10, momentum=0.3)
    assert n_newton < n[0]
    
    # Rachford-Rice equation at fixed partition coefficients
    V = flx.momentum_newton(Rachford_Rice, 0.5, ytol=1e-12, args=(K_Wilson,))
    assert_allclose(Rachford_Rice(V, K_Wilson)[0], 0., atol=1e-12)

def test_momentum_newton_SSI():
    K_original = K_Wilson.copy()
    kwargs = dict(xtol=0., rtol=1e-10, ytol=1e-10, maxiter=200)
    
    counter = [0]
    K, V = flx.momentum_newton_SSI(
        substitution, Rachford_Rice, K_Wilson, 0.5, args=(counter,), 
        momentum=0., **kwargs
    )
    N_classical = counter[0]
    assert_allclose(K_Wilson, K_original)
    assert_allclose(Rachford_Rice(V, K)[0], 0., atol=1e-10)
    assert_allclose(substitution(K, V, counter), K, rtol=1e-9)
    
    counter = [0]
    K_momentum, V_momentum = flx.momentum_newton_SSI(
        substitution, Rachford_Rice, K_Wilson, 0.5, args=(counter,), 
        **kwargs
    )
    N_momentum = counter[0]
    assert_allclose(K_Wilson, K_original)
    assert_allclose(K_momentum, K, rtol=1e-8)
    assert_allclose(V_momentum, V, rtol=1e-8)
    assert (N_classical, N_momentum) == (91, 56)
    
    # Solving the Rachford-Rice equation to completion at every substitution
    # gives the same solution without acceleration
    counter = [0]
    K_inner, V_inner = flx.momentum_newton_SSI(
        substitution, Rachford_Rice, K_Wilson, 0.5, args=(counter,), 
        newtoniter=100, **kwargs
    )
    assert_allclose(K_inner, K, rtol=1e-8)
    assert N_momentum < counter[0] <= N_classical
    
    with pytest.raises(RuntimeError):
        flx.momentum_newton_SSI(
            substitution, Rachford_Rice, K_Wilson, 0.5, args=(counter,), 
            **(kwargs | dict(maxiter=10))
        )
    K_early, V_early = flx.momentum_newton_SSI(
        substitution, Rachford_Rice, K_Wilson, 0.5, args=(counter,), 
        checkiter=False, **(kwargs | dict(maxiter=30))
    )
    assert_allclose(K_early, K, rtol=1e-3)
    
def test_momentum_newton_SSI_scalar():
    # Solve x = (x + (40 - s) / x^2) / 2 and s = 2x; same root as x^3 + 2x - 40 = 0
    f = lambda x, s: 0.5 * (x + (40. - s) / (x * x)) # Damped substitution
    fs = lambda s, x: (s - 2. * x, 1.)
    x, s = flx.momentum_newton_SSI(f, fs, 3., 6., xtol=1e-10, ytol=1e-10, maxiter=500)
    assert_allclose(x, 3.225240462791775, rtol=1e-8)
    assert_allclose(s, 2. * x, rtol=1e-8)
    x, s = njit(flx.momentum_newton_SSI)(njit(f), njit(fs), 3., 6., xtol=1e-10, ytol=1e-10, maxiter=500)
    assert_allclose(x, 3.225240462791775, rtol=1e-8)
    assert_allclose(s, 2. * x, rtol=1e-8)
