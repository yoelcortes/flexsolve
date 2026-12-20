# -*- coding: utf-8 -*-
"""
Created on Tue Apr 28 16:56:59 2020

@author: yoelr
"""
import numpy as np
from numba.extending import register_jitable
from . import utils


__all__ = ('fixed_point',
           'conditional_fixed_point',
           'wegstein',
           'conditional_wegstein',
           'aitken',
           'conditional_aitken',
           'anderson',
           'conditional_anderson',
           'momentum_newton_SSI',
) 

iteration_history = []

class CachedFunction:
    __slots__ = ('f', 'inputs', 'outputs')
    
    def __init__(self, f, inputs=None, outputs=None):
        self.f = f
        self.inputs = [] if inputs is None else inputs
        self.outputs = [] if inputs is None else outputs
        
    def __call__(self, x, *args, **kwargs):
        self.inputs.append(x)
        y = self.f(x, *args, **kwargs)
        self.outputs.append(y)
        return y

def GPiteration():
    pass

def GPacceleration(
        f, x, xtol=5e-8, args=(), maxiter=50, memory=10, checkiter=True,
        checkconvergence=True, bounds=None, convergenceiter=0, subset=0, *, rtol=0
    ):
    """Iterative fixed-point solver with GP acceleration."""
    x0 = x1 = x
    errors = np.zeros(convergenceiter)
    f = CachedFunction(f)
    fixedpoint_converged = utils.fixedpoint_converged
    for iter in range(maxiter):
        x1 = GPiteration(f, x0, args, memory, bounds)
        e = np.abs(x1 - x0)
        if fixedpoint_converged(x0, e, xtol, rtol, subset): return x1
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return x1
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
        x0 = x1
    if checkiter: utils.raise_iter_error()
    return x1

@register_jitable(cache=True)
def evaluate(f, x, args):
    # Numba cannot unpack arguments within try/except blocks
    return f(x, *args)

@register_jitable(cache=True, forceinline=True)
def fixed_point(f, x, xtol=5e-8, args=(), maxiter=50, checkiter=True,
                checkconvergence=True, convergenceiter=0, subset=0, rtol=0):
    """Iterative fixed-point solver."""
    x0 = x1 = x
    errors = np.zeros(convergenceiter)
    fixedpoint_converged = utils.fixedpoint_converged
    for iter in range(maxiter):
        x1 = f(x0, *args)
        e = np.abs(x1 - x0)
        if fixedpoint_converged(x0, e, xtol, rtol, subset): return x1
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return x1
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
        x0 = x1
    if checkiter: utils.raise_iter_error()
    return x1

@register_jitable(cache=True, forceinline=True)
def conditional_fixed_point(f, x):
    """Conditional iterative fixed-point solver."""
    x0 = x1 = x
    condition = True
    while condition:
        x1, condition = f(x0)
        x0 = x1
    return x1

@register_jitable(cache=True, forceinline=True)
def wegstein(f, x, xtol=5e-8, args=(), maxiter=50, checkiter=True,
             checkconvergence=True, convergenceiter=0, subset=0, 
             lb=-float('inf'), ub=float('inf'), rtol=0, exp=1.0):
    """Iterative Wegstein solver."""
    errors = np.zeros(convergenceiter)
    x0 = x
    x1 = g0 = f(x0, *args)
    wegstein_iter = utils.wegstein_iter
    fixedpoint_converged = utils.fixedpoint_converged
    for iter in range(maxiter):
        dx = x1 - x0
        try: g1 = evaluate(f, x1, args)
        except: # pragma: no cover
            x1 = g0
            g1 = evaluate(f, x1, args)
        e = np.abs(g1 - x1)
        if fixedpoint_converged(x1, e, xtol, rtol, subset): return g1
        x0 = x1
        x1 = wegstein_iter(x1, dx, g1, g0, lb, ub, exp)
        g0 = g1
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return x1
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
    if checkiter: utils.raise_iter_error()
    return x1

@register_jitable(cache=True, forceinline=True)
def conditional_wegstein(f, x, lb=-float('inf'), ub=float('inf'), exp=0.5):
    """Conditional iterative Wegstein solver."""
    x0 = x
    g0, condition = f(x0)
    g1 = x1 = g0
    wegstein_iter = utils.wegstein_iter
    while condition:
        try: g1, condition = f(x1)
        except: # pragma: no cover
            x1 = g1
            g1, condition = f(x1)
        g1 = g1
        dx = x1-x0
        x0 = x1
        x1 = wegstein_iter(x1, dx, g1, g0, lb, ub, exp)
        g0 = g1
    return x1

@register_jitable(cache=True, forceinline=True)
def aitken(f, x, xtol=5e-8, args=(), maxiter=50, checkiter=True,
           checkconvergence=True, convergenceiter=0, subset=0, rtol=0):
    """Iterative Aitken solver."""
    gg = x
    errors = np.zeros(convergenceiter)
    aitken_iter = utils.aitken_iter
    fixedpoint_converged = utils.fixedpoint_converged
    for iter in range(maxiter):
        try: g = evaluate(f, x, args)
        except: # pragma: no cover
            x = gg
            g = evaluate(f, x, args)
        dxg = x - g
        e = np.abs(dxg)
        if fixedpoint_converged(x, e, xtol, rtol, subset): return g
        gg = f(g, *args)
        dgg_g = gg - g
        if fixedpoint_converged(g, np.abs(dgg_g), xtol, rtol, subset): return gg
        x = aitken_iter(x, gg, dxg, dgg_g)
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return x
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
    if checkiter: utils.raise_iter_error()
    return x

@register_jitable(cache=True, forceinline=True)
def conditional_aitken(f, x):
    """Conditional iterative Aitken solver."""
    condition = True
    gg = x
    aitken_iter = utils.aitken_iter
    while condition:
        try:
            g, condition = f(x)
        except: # pragma: no cover
            x = gg
            g, condition = f(x)
        if not condition: return g
        gg, condition = f(g)
        x = aitken_iter(x, gg, x - g, gg - g)
    return x

@register_jitable(cache=True, forceinline=True)
def anderson(f, x, xtol=5e-8, args=(), maxiter=50, checkiter=True,
             checkconvergence=True, convergenceiter=0, subset=0, 
             lb=-float('inf'), ub=float('inf'), rtol=0, memory=5, 
             damping=1.0, rcond=1e-12, filtering=0., restart=float('inf')):
    """
    Iterative solver with Type II Anderson acceleration.
    
    Parameters
    ----------
    memory : int, optional
        Maximum number of previous iterations used for extrapolation. 
        Defaults to 5.
    damping : float, optional
        Mixing (relaxation) parameter between 0 and 1. A value of 1 means 
        no damping. Defaults to 1.
    rcond : float, optional
        Cut-off ratio for small singular values in the least-squares 
        problem. Defaults to 1e-12.
    filtering : float, optional
        Sine of the smallest angle allowed between a residual difference 
        and the span of the newer ones. Residual differences below this 
        angle are left out of the extrapolation. A value of 0 means no 
        filtering. Defaults to 0.
    restart : float, optional
        An extrapolation is rejected when the norm of the residual grows by 
        more than this factor; the history is cleared and a plain fixed-point 
        step is taken instead. Defaults to infinity (no restart).
    
    Notes
    -----
    Anderson acceleration solves the least-squares problem 
    min ||r_k - dR_k gamma|| at each iteration, where dR_k holds the 
    differences of the last `memory` residuals (r = f(x) - x). The next guess 
    is x_{k+1} = g_k - dG_k gamma - (1 - damping) (r_k - dR_k gamma), where 
    dG_k holds the differences of the last `memory` function evaluations.
    If a function evaluation fails or the residual grows by more than the 
    `restart` factor, the history is cleared and a plain fixed-point step 
    is taken instead.
    
    References
    ----------
    [1] Walker, H. F.; Ni, P. Anderson Acceleration for Fixed-Point 
    Iterations. SIAM J. Numer. Anal. 2011, 49 (4), 1715-1735.
    
    [2] Pollock, S.; Rebholz, L. G. Filtering for Anderson Acceleration. 
    SIAM J. Sci. Comput. 2023, 45 (4), A1571-A1590.
    
    """
    shape = x.shape
    errors = np.zeros(convergenceiter)
    xk = x.astype(np.float64).ravel()
    gk = f(xk.reshape(shape), *args).astype(np.float64).ravel()
    rk = gk - xk
    n = xk.size
    dG = np.zeros((memory, n)) # Newest first
    dR = np.zeros((memory, n))
    count = 0
    fixedpoint_converged = utils.fixedpoint_converged
    for iter in range(maxiter):
        e = np.abs(rk)
        if fixedpoint_converged(xk, e, xtol, rtol, subset): return gk.reshape(shape)
        x1 = utils.anderson_iter(xk, gk, rk, dG, dR, min(count, memory), damping, rcond, lb, ub, filtering)
        try: 
            g1 = evaluate(f, x1.reshape(shape), args).astype(np.float64).ravel()
        except: # pragma: no cover
            count = 0 # Reset history
            x1 = gk.copy()
            g1 = evaluate(f, x1.reshape(shape), args).astype(np.float64).ravel()
        r1 = g1 - x1
        if count and np.sqrt(r1 @ r1) > restart * np.sqrt(rk @ rk):
            count = 0 # Reject the extrapolation and reset history
            x1 = gk.copy()
            g1 = f(x1.reshape(shape), *args).astype(np.float64).ravel()
            r1 = g1 - x1
        dG[1:] = dG[:-1].copy()
        dR[1:] = dR[:-1].copy()
        dG[0] = g1 - gk
        dR[0] = r1 - rk
        count += 1
        xk = x1
        gk = g1
        rk = r1
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return gk.reshape(shape) # Last function evaluation (consistent with fixed_point)
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
    if checkiter: utils.raise_iter_error()
    return gk.reshape(shape) # Last function evaluation (consistent with fixed_point)

@register_jitable(cache=True, forceinline=True)
def conditional_anderson(f, x, lb=-float('inf'), ub=float('inf'), 
                         memory=5, damping=1.0, rcond=1e-12, 
                         filtering=0., restart=float('inf')):
    """Conditional iterative solver with Type II Anderson acceleration."""
    shape = x.shape
    xk = x.astype(np.float64).ravel()
    gk, condition = f(xk.reshape(shape))
    gk = gk.astype(np.float64).ravel()
    rk = gk - xk
    n = xk.size
    dG = np.zeros((memory, n)) # Newest first
    dR = np.zeros((memory, n))
    count = 0
    while condition:
        x1 = utils.anderson_iter(xk, gk, rk, dG, dR, min(count, memory), damping, rcond, lb, ub, filtering)
        try: 
            g1, condition = f(x1.reshape(shape))
        except: # pragma: no cover
            count = 0 # Reset history
            x1 = gk.copy()
            g1, condition = f(x1.reshape(shape))
        g1 = g1.astype(np.float64).ravel()
        r1 = g1 - x1
        if condition and count and np.sqrt(r1 @ r1) > restart * np.sqrt(rk @ rk):
            count = 0 # Reject the extrapolation and reset history
            x1 = gk.copy()
            g1, condition = f(x1.reshape(shape))
            g1 = g1.astype(np.float64).ravel()
            r1 = g1 - x1
        dG[1:] = dG[:-1].copy()
        dR[1:] = dR[:-1].copy()
        dG[0] = g1 - gk
        dR[0] = r1 - rk
        count += 1
        xk = x1
        gk = g1
        rk = r1
    return gk.reshape(shape)

@register_jitable(cache=True, forceinline=True)
def momentum_newton_SSI(f, fs, x, s, xtol=5e-8, ytol=5e-8, args=(), maxiter=50, 
                        checkiter=True, checkconvergence=True, convergenceiter=0, 
                        subset=0, rtol=0, momentum=0.3, newtoniter=1):
    """
    Combined momentumed Newton and successive substitution iteration (SSI)
    solver. Solve x and s where f(x, s) = x and fs(s, x) = 0.
    
    Parameters
    ----------
    f : Callable
        Successive substitution function in the form of `f(x, s, *args)` that 
        returns the next guess of `x`.
    fs : Callable
        Coupled scalar equation in the form of `fs(s, x, *args)` that returns
        both the value and the derivative with respect to `s`, `(y, dy/ds)`.
    x : float or array
        Initial guess of the fixed-point variable.
    s : float
        Initial guess of the coupled scalar variable.
    xtol : float, optional
        Solver stops when the change in `x` is within `xtol` (or within `rtol`
        relative to `x`) and `fs` is within `ytol`. Defaults to 5e-8.
    ytol : float, optional
        Tolerance on the coupled scalar equation. Defaults to 5e-8.
    momentum : float, optional
        Fraction of the last step in `s` added to the Newton step. Must be 
        between 0 and 1 (exclusive of 1). A value of 0 gives the classical 
        combined Newton-SSI method. Defaults to 0.3.
    newtoniter : int, optional
        Maximum number of momentumed Newton steps per substitution. Defaults 
        to 1.
    
    Returns
    -------
    x : float or array
    s : float
    
    Notes
    -----
    Each iteration takes `newtoniter` momentumed Newton steps on `s`,
    s_{k+1} = s_k - y_k / y'_k + momentum * (s_k - s_{k-1}), followed by one 
    substitution, x_{k+1} = f(x_k, s_{k+1}). The momentum is carried across 
    substitutions, which is what accelerates convergence; solving `fs` to 
    completion at every substitution (large `newtoniter`) only adds function 
    evaluations.
    
    In a PT flash, `x` are the partition coefficients, `s` is the vapor 
    fraction, `fs` is the Rachford-Rice equation, and `f` updates the 
    partition coefficients from the fugacity coefficients of each phase.
    
    References
    ----------
    [1] Xiao, A.; Sun, S. A Fast Combined Momentumed Newton-SSI Solver for 
    Multicomponent Phase Equilibrium PT Flash Calculation. ICCS 2026, 
    LNCS 16783, 3-16.
    
    """
    errors = np.zeros(convergenceiter)
    fixedpoint_converged = utils.fixedpoint_converged
    abs_ = abs
    ds = 0. # No momentum on first iteration
    for iter in range(maxiter):
        for newton in range(newtoniter):
            y, dyds = fs(s, x, *args)
            ytol_satisfied = abs_(y) < ytol
            if newton and ytol_satisfied: break # Always step once to carry momentum
            if dyds == 0.: utils.raise_slope_error()
            ds = momentum * ds - y / dyds # Newton step plus a fraction of the last step
            s = s + ds
        x1 = f(x, s, *args)
        e = np.abs(x1 - x)
        if ytol_satisfied and fixedpoint_converged(x, e, xtol, rtol, subset): return x1, s
        if convergenceiter:
            mean = utils.mean(e)
            if iter > convergenceiter and mean > errors.mean():
                if checkconvergence: utils.raise_convergence_error()
                else: return x1, s
            errors[iter % convergenceiter] = mean # Ring buffer of recent errors
        x = x1
    if checkiter: utils.raise_iter_error()
    return x, s
