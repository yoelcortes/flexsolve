# -*- coding: utf-8 -*-
"""
Created on Sun Jul 13 16:48:47 2025

@author: yoelr
"""
import numpy as np
from scipy.optimize import approx_fprime
from numpy.linalg import cond as matrix_condition_number
from scipy.linalg import block_diag

__all__ = (
    'function_condition_number',
    'independent_functions_condition_number',
    'matrix_condition_number',
)

def norm(x, ord):
    return np.linalg.norm(x, ord=ord) if np.ndim(x) else abs(x)

def independent_functions_condition_number(*fxs, step=1e-6, ord=2):
    """
    Estimate the condition number of a set of independent nonlinear functions 
    at a given point using finite differences.

    Parameters
    ----------
    fxs : tuple[callable, array_like]
        Pairs of functions and points at which to evaluate the condition number.
        Each function is from ℝⁿ to ℝᵐ and must accept a 1D array of shape (n,).
    step : float, optional
        Finite-difference step relative to each value of the point. If 
        negative, values are decreased. Defaults to 1e-6.
    ord : int|float, optional
        Order of the norm as in `numpy.linalg.norm` (e.g., 2 or `np.inf`). 
        Defaults to 2.

    Returns
    -------
    kappa : float
        The estimated condition number. If the norm of all function values is 
        zero, returns `np.inf`.

    Notes
    -----
    The condition number is computed as:

        κ(x) = ||J(x)|| * ||x|| / ||f(x)||

    where x and f(x) are the points and values of all functions, J(x) is the 
    block diagonal matrix with the Jacobian of each function, and all norms 
    are of the given order.
    
    Examples
    --------
    Condition number of two independent functions:
    
    >>> import flexsolve as flx
    >>> f0 = lambda x: x[0]**2 * x[1]
    >>> f1 = lambda x: x[0] / x[1]
    >>> round(flx.independent_functions_condition_number(
    ...     (f0, [2., 3.]), (f1, [0.5, 1.5]),
    ... ), 4)
    4.1484
    
    The result is the same as that of a single function with all variables:
    
    >>> f = lambda x: np.array([f0(x[:2]), f1(x[2:])])
    >>> round(flx.function_condition_number(f, [2., 3., 0.5, 1.5]), 4)
    4.1484

    """
    xs = [np.asarray(x, dtype=float) for f, x in fxs]
    fs = [f(x) for (f, _), x in zip(fxs, xs)]
    J = block_diag(*[
        approx_fprime(x, f, step * np.abs(x)) for (f, _), x in zip(fxs, xs)
    ])
    norm_fx = norm(np.hstack(fs), ord)
    if norm_fx == 0: return np.inf
    return float(norm(J, ord) * norm(np.hstack(xs), ord) / norm_fx)

def function_condition_number(f, x, step=1e-6, ord=2):
    """
    Estimate the condition number of a nonlinear function at a given point
    using finite differences.

    Parameters
    ----------
    f : callable
        A function from ℝⁿ to ℝᵐ. Must accept a 1D array of shape (n,)
        and return a scalar or a 1D array of shape (m,).
    x : array_like, shape (n,)
        Point at which to evaluate the condition number.
    step : float, optional
        Finite-difference step relative to each value of the point. If 
        negative, values are decreased. Defaults to 1e-6.
    ord : int|float, optional
        Order of the norm as in `numpy.linalg.norm` (e.g., 2 or `np.inf`). 
        Defaults to 2.

    Returns
    -------
    kappa : float
        The estimated condition number at point `x`. If `f(x)` has zero norm,
        returns `np.inf`.

    Notes
    -----
    The condition number is computed as:

        κ(x) = ||J(x)|| * ||x|| / ||f(x)||

    where J(x) is the Jacobian of `f` at `x`, and all norms are of the given order.
    
    Examples
    --------
    Condition number of the vapor pressure of water with respect to 
    temperature by the Antoine equation, log10(P) = A - B / (C + T):
    
    >>> import flexsolve as flx
    >>> A, B, C = 8.07131, 1730.63, 233.426 # mmHg, °C
    >>> Psat = lambda T: 10.**(A - B / (C + T))
    >>> round(flx.function_condition_number(Psat, [100.]), 3)
    3.584
    
    """
    return independent_functions_condition_number((f, x), step=step, ord=ord)
