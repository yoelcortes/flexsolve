# -*- coding: utf-8 -*-
"""
Test Schubert's quasi-Newton solver for systems of nonlinear equations with
a sparse Jacobian (Schubert, L. K. Math. Comput. 1970, 24 (109), 27-30).

"""
import numpy as np
import flexsolve as flx
from numba import njit
from numpy.testing import assert_allclose
import pytest

@njit(cache=True)
def tridiagonal(x):
    # Broyden's tridiagonal function; each residual depends only on a 
    # variable and its two neighbors
    y = (3 - 2 * x) * x + 1
    y[1:] -= x[:-1]
    y[:-1] -= 2 * x[1:]
    return y

@njit(cache=True)
def tridiagonal_jacobian(x):
    n = x.size
    J = np.diag(3 - 4 * x)
    index = np.arange(n - 1)
    J[index + 1, index] = -1
    J[index, index + 1] = -2
    return J

@njit(cache=True)
def powell(x, a):
    # Powell's badly scaled function; the Jacobian has no zeros
    return np.array([
        a * x[0] * x[1] - 1,
        np.exp(-x[0]) + np.exp(-x[1]) - 1.0001,
    ])

@njit
def solve_tridiagonal(x):
    return flx.schubert(tridiagonal, x, tridiagonal_jacobian, ytol=1e-10)

def tridiagonal_sparsity(n):
    index = np.arange(n)
    return abs(index[:, None] - index) <= 1

def test_schubert_with_sparse_jacobian():
    n = 30
    x0 = -np.ones(n)
    sparsity = tridiagonal_sparsity(n)
    # Jacobian by forward differences and given sparsity
    x = flx.schubert(tridiagonal, x0, sparsity=sparsity, ytol=1e-10)
    assert abs(tridiagonal(x)).max() < 1e-10
    # Analytical Jacobian; zeros are taken as the known constants
    x_jac = flx.schubert(tridiagonal, x0, tridiagonal_jacobian, ytol=1e-10)
    assert_allclose(x_jac, x, rtol=1e-8)
    # Zeros of the Jacobian are never updated
    evaluations = []
    def counted(x):
        evaluations.append(1)
        return tridiagonal(x)
    x_sparse = flx.schubert(counted, x0, tridiagonal_jacobian, ytol=1e-10)
    sparse_evaluations = len(evaluations)
    evaluations.clear()
    x_dense = flx.schubert(counted, x0, tridiagonal_jacobian, np.ones((n, n), bool), ytol=1e-10)
    assert_allclose(x_dense, x, rtol=1e-8)
    assert sparse_evaluations <= len(evaluations) # Sparsity does not slow convergence

def test_schubert_with_dense_jacobian():
    # Broyden's method when all elements of the Jacobian may change
    x = flx.schubert(powell, np.array([0., 1.]), args=(1e4,), ytol=1e-9, maxiter=200)
    assert abs(powell(x, 1e4)).max() < 1e-9
    assert_allclose(x, [1.098159e-5, 9.106146], rtol=1e-5)

def test_schubert_step_length():
    # The first Newton step from x = 3 increases the residual of arctan, 
    # so the step is halved
    f = lambda x: np.arctan(x)
    x = flx.schubert(f, np.array([3.]), ytol=1e-12)
    assert abs(x[0]) < 1e-10

def test_schubert_step_bound():
    # Each variable changes by at most maxstep in one iteration
    steps = []
    def f(x):
        steps.append(x.copy())
        return np.arctan(x)
    jac = lambda x: np.array([[1 / (1 + x[0] * x[0])]])
    x = flx.schubert(f, np.array([3.]), jac, ytol=1e-12, maxstep=0.5)
    assert abs(x[0]) < 1e-10
    assert abs(np.diff(np.array(steps), axis=0)).max() <= 0.5 + 1e-12

def test_schubert_checks():
    # Without halving the step, the first Newton step from x = 3 does not 
    # reduce the residual of arctan
    f = lambda x: np.arctan(x)
    x0 = np.array([3.])
    with pytest.raises(RuntimeError):
        flx.schubert(f, x0, ytol=1e-12, backtracks=0)
    x = flx.schubert(f, x0, ytol=1e-12, backtracks=0, checkconvergence=False)
    assert x[0] == 3. # Returns the last point
    with pytest.raises(RuntimeError):
        flx.schubert(tridiagonal, -np.ones(10), ytol=1e-14, maxiter=2)
    x = flx.schubert(tridiagonal, -np.ones(10), ytol=1e-14, maxiter=2, checkiter=False)
    assert abs(tridiagonal(x)).max() < abs(tridiagonal(-np.ones(10))).max()

def test_schubert_in_compiled_function():
    n = 30
    x = solve_tridiagonal(-np.ones(n))
    assert abs(tridiagonal(x)).max() < 1e-10
    assert_allclose(x, flx.schubert(tridiagonal, -np.ones(n), tridiagonal_jacobian, ytol=1e-10), rtol=1e-12)

if __name__ == '__main__':
    test_schubert_with_sparse_jacobian()
    test_schubert_with_dense_jacobian()
    test_schubert_step_length()
    test_schubert_step_bound()
    test_schubert_checks()
    test_schubert_in_compiled_function()
