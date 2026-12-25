# -*- coding: utf-8 -*-
"""
Test the condition numbers of functions with analytical solutions.

"""
import numpy as np
import flexsolve as flx
from numpy.testing import assert_allclose

def test_function_condition_number():
    # Antoine equation for the vapor pressure of water, log10(P) = A - B / (C + T):
    # κ = T * dln(P)/dT = T * ln(10) * B / (C + T)^2
    A, B, C = 8.07131, 1730.63, 233.426 # mmHg, °C
    T = 100.
    expected = T * np.log(10.) * B / (C + T)**2
    f = lambda T: 10.**(A - B / (C + T))
    assert_allclose(flx.function_condition_number(f, [T]), expected, rtol=1e-4)
    assert_allclose(flx.function_condition_number(f, [T], step=-1e-6), expected, rtol=1e-4)
    # The sign of the function has no effect
    assert_allclose(flx.function_condition_number(lambda T: -f(T)[0], [T]), expected, rtol=1e-4)

def test_function_condition_number_of_linear_system():
    # f(x) = A^-1 * x, where A is not symmetric. Functions are only given 1D arrays.
    A = np.array([[2., -1., 0.], [-0.5, 2., -1.], [0., -0.5, 2.]])
    b = np.array([100., 1e-3, 5.])
    def f(b):
        assert b.shape == (3,)
        assert (b > 0.).all() # Small values must not become negative
        return np.linalg.solve(A, b)
    for ord in (2, np.inf):
        norm = lambda x: np.linalg.norm(x, ord)
        expected = norm(np.linalg.inv(A)) * norm(b) / norm(f(b))
        assert_allclose(flx.function_condition_number(f, b, ord=ord), expected, rtol=1e-5)

def test_independent_functions_condition_number():
    f0 = lambda x: np.array([x[0]**2 * x[1], x[0] + 3. * x[1]])
    f1 = lambda x: np.array([x[0] * x[1]**2, 5. * x[0] * x[1], x[0]])
    f = lambda x: np.concatenate([f0(x[:2]), f1(x[2:])])
    x = np.array([2., 3., 0.5, 1.5])
    J = np.zeros([5, 4])
    J[:2, :2] = [[2. * x[0] * x[1], x[0]**2], [1., 3.]]
    J[2:, 2:] = [[x[3]**2, 2. * x[2] * x[3]], [5. * x[3], 5. * x[2]], [1., 0.]]
    expected = np.linalg.norm(J, 2) * np.linalg.norm(x) / np.linalg.norm(f(x))
    assert_allclose(flx.function_condition_number(f, x), expected, rtol=1e-5)
    assert_allclose(flx.independent_functions_condition_number((f0, x[:2]), (f1, x[2:])), expected, rtol=1e-5)

if __name__ == '__main__':
    test_function_condition_number()
    test_function_condition_number_of_linear_system()
    test_independent_functions_condition_number()
