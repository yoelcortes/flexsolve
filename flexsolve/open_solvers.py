# -*- coding: utf-8 -*-
"""
Created on Tue Nov 19 22:50:26 2019

@author: yoelr
"""
from numba.extending import register_jitable
from flexsolve.bounded_solvers import IQ_interpolation
from flexsolve import utils

__all__ = ('secant', 'aitken_secant', 'momentum_newton')

@register_jitable(cache=True, forceinline=True)
def secant(f, x0, x1=None, xtol=0., ytol=5e-8, args=(), maxiter=50,
           checkroot=False, checkiter=True):
    """Secant solver."""
    if checkroot: utils.check_tols(xtol, ytol)
    if x1 is None:
        x1 = x0 + 1e-5
    dx = x1 - x0
    if 0. <= dx <= xtol:
        x1 = x0 + 2 * xtol
        dx = 2 * xtol
    elif -xtol <= dx < 0.:
        x1 = x0 - 2 * xtol
        dx = -2 * xtol
    y0 = f(x0, *args)
    abs_ = abs
    if abs_(y0) < ytol: return x0
    xi0 = x0
    y1 = f(x1, *args)
    for iter in range(maxiter): 
        xtol_satisfied = abs_(dx) < xtol
        ytol_satisfied = abs_(y1) < ytol
        if ytol_satisfied or xtol_satisfied: 
            if checkroot and ytol_satisfied and xtol_satisfied: return x1
            else: return x1
        if y1*y0 < 0.: 
            return IQ_interpolation(f, xi0, x1, y0, y1, None,
                                    xtol, ytol, args, maxiter-iter,
                                    checkroot, checkiter, False)
        if y1 == y0: # pragma: no cover
            if checkroot: utils.raise_tol_error()
            else: return x1
        xi0 = x1
        x1 = x0 - y1*dx/(y1-y0)
        dx = x1-x0 
        x0 = x1
        y0 = y1
        y1 = f(x1, *args)
    if checkiter: utils.raise_iter_error()
    return x1

@register_jitable(cache=True, forceinline=True)
def aitken_secant(f, x0, x1=None, xtol=0., ytol=5e-8, args=(), maxiter=50,
                  checkroot=False, checkiter=True):
    """Secant solver with Aitken acceleration."""
    if checkroot: utils.check_tols(xtol, ytol)
    if x1 is None:
        x1 = x0 + 1e-5
    dx = x1 - x0
    if 0. <= dx <= xtol:
        x1 = x0 + 2 * xtol
        dx = 2 * xtol
    elif -xtol <= dx < 0.:
        x1 = x0 - 2 * xtol
        dx = -2 * xtol
    abs_ = abs
    y0 = f(x0, *args)
    if abs_(y0) < ytol: return x0
    aitken_iter = utils.scalar_aitken_iter
    oscillating = False
    for iter in range(maxiter):
        y1 = f(x1, *args)
        xtol_satisfied = abs_(dx) < xtol
        ytol_satisfied = abs_(y1) < ytol
        if ytol_satisfied or xtol_satisfied: 
            if checkroot and ytol_satisfied and xtol_satisfied: return x1
            else: return x1
        inbounds = y1*y0 < 0.
        if y1 == y0: # pragma: no cover
            if inbounds:
                return IQ_interpolation(f, x0, x1, y0, y1, None,
                                        xtol, ytol, args, maxiter-iter,
                                        checkroot, False)
            if checkroot: utils.raise_tol_error()
            else: return x1
        if inbounds:
            if oscillating:
                return IQ_interpolation(f, x0, x1, y0, y1, None,
                                        xtol, ytol, args, maxiter-iter,
                                        checkroot, False)
            else:
                oscillating = True
        x0 = x1 - y1*dx/(y1-y0) # x0 = g
        dx = x0-x1
        y0 = y1
        y1 = f(x0, *args)
        xtol_satisfied = abs_(dx) < xtol
        ytol_satisfied = abs_(y1) < ytol
        if ytol_satisfied or xtol_satisfied: 
            if checkroot and ytol_satisfied and xtol_satisfied: return x0
            else: return x0
        inbounds = y1*y0 < 0.
        if y1 == y0: # pragma: no cover
            if inbounds:
                return IQ_interpolation(f, x1, x0, y0, y1, None,
                                        xtol, ytol, args, maxiter-iter,
                                        checkroot, False)
            if checkroot: utils.raise_tol_error()
            else: return x0
        if inbounds:
            if oscillating:
                return IQ_interpolation(f, x1, x0, y0, y1, None,
                                        xtol, ytol, args, maxiter-iter,
                                        checkroot, False)
            else:
                oscillating = True
        x2 = x0 - y1*dx/(y1-y0) # x2 = gg
        dx = x1 - x0 # x - g
        x1 = aitken_iter(x1, x2, dx, x2 - x0)
        dx = x1 - x0
        y0 = y1
    if checkiter: utils.raise_iter_error()
    return x0

@register_jitable(cache=True, forceinline=True)
def momentum_newton(f, x, xtol=0., ytol=5e-8, args=(), maxiter=50,
                    checkroot=False, checkiter=True, momentum=0.3):
    """
    Newton solver with heavy-ball momentum.
    
    Parameters
    ----------
    f : Callable
        Objective function in the form of `f(x, *args)` that returns both the 
        value and the derivative, `(y, dy/dx)`.
    momentum : float, optional
        Fraction of the last step added to the Newton step. Must be between 
        0 and 1 (exclusive of 1). A value of 0 gives the classical Newton 
        method. Defaults to 0.3.
    
    Notes
    -----
    Each iteration is x_{k+1} = x_k - y_k / y'_k + momentum * (x_k - x_{k-1}),
    with no momentum on the first iteration. For an isolated scalar root, the 
    classical Newton method (momentum = 0) converges faster; momentum pays off 
    when the equation changes between steps, as in `momentum_newton_SSI`.
    
    References
    ----------
    [1] Xiao, A.; Sun, S. A Fast Combined Momentumed Newton-SSI Solver for 
    Multicomponent Phase Equilibrium PT Flash Calculation. ICCS 2026, 
    LNCS 16783, 3-16.
    
    """
    if checkroot: utils.check_tols(xtol, ytol)
    abs_ = abs
    y, dydx = f(x, *args)
    if abs_(y) < ytol: return x
    dx = 0. # No momentum on first iteration
    for iter in range(maxiter):
        if dydx == 0.: utils.raise_slope_error()
        dx = momentum * dx - y / dydx # Newton step plus a fraction of the last step
        x = x + dx
        y, dydx = f(x, *args)
        xtol_satisfied = abs_(dx) < xtol
        ytol_satisfied = abs_(y) < ytol
        if checkroot:
            if ytol_satisfied and xtol_satisfied: return x
        elif ytol_satisfied or xtol_satisfied: 
            return x
    if checkiter: utils.raise_iter_error()
    return x
