# -*- coding: utf-8 -*-
"""
Created on Mon Apr 20 16:41:04 2020
@author: yoelr
"""
from numba import njit, types, float64 as f64
from numba.extending import overload
from collections.abc import Iterable
import numpy as np

__all__ = ('pick_best_solution', 'wegstein_iter',
           'aitken_iter', 'array_wegstein_iter', 'scalar_wegstein_iter',
           'array_aitken_iter', 'scalar_aitken_iter', 'not_within_bounds',
           'iteration_is_getting_stuck', 'bisect', 'false_position_iter',
           'IQ_iter', 'fixedpoint_converged', 'anderson_iter')

np.seterr(divide='raise', invalid='raise')

@njit(cache=True)
def pick_best_solution(xys):
    """
    Return the value of x where abs(y) is at its minimum and xys is a list of
    x-y pairs.
    
    Examples
    --------
    >>> pick_best_solution([(0.1, 0.3), (0.2, -1.), (-0.5, 0.001)])
    -0.5
    
    """
    y_best = 1e16
    x_best = 0.
    abs_ = abs
    for x, y in xys:
        y = abs_(y)
        if y < y_best:
            y_best = y
            x_best = x
    return x_best

# %% Fixed point iteration

def mean(x):
    return np.mean(x) if isinstance(x, Iterable) and x.ndim else x

@overload(mean)
def jit_mean(x): # pragma: no cover
    if isinstance(x, types.Array) and x.ndim:
        return lambda x: np.mean(x)
    else:
        return lambda x: x

# Fixed point

def fixedpoint_converged(x, dx, xtol, rtol, subset=0):
    if isinstance(dx, Iterable) and dx.ndim:
        return array_fixedpoint_converged(x, dx, xtol, rtol, subset)
    else:
        return scalar_fixedpoint_converged(x, dx, xtol, rtol)

@overload(fixedpoint_converged, jit_options=dict(cache=True))
def jit_fixedpoint_converged(x, dx, xtol, rtol, subset=0): # pragma: no cover
    if isinstance(dx, types.Array) and dx.ndim:
        return lambda x, dx, xtol, rtol, subset=0: array_fixedpoint_converged(x, dx, xtol, rtol, subset)
    else:
        return lambda x, dx, xtol, rtol, subset=0: scalar_fixedpoint_converged(x, dx, xtol, rtol)

@njit(cache=True)
def scalar_fixedpoint_converged(x, dx, xtol, rtol):
    x = np.abs(x)
    return dx < xtol or (dx / xtol if x < xtol else dx / x) < rtol

@njit(cache=True)
def array_fixedpoint_converged(x, dx, xtol, rtol, subset):
    if subset: 
        x = x[:subset]
        dx = dx[:subset]
    # Relative errors are with respect to magnitudes of at least xtol
    return (dx <= np.maximum(xtol, rtol * np.maximum(np.abs(x), xtol))).all()

# Wegstein

def wegstein_iter(x, dx, g1, g0, lb, ub, exp):
    if isinstance(x, Iterable):
        return array_wegstein_iter(x, dx, g1, g0, lb, ub, exp)
    else:
        return scalar_wegstein_iter(x, dx, g1, g0, lb, ub, exp)

@overload(wegstein_iter, jit_options=dict(cache=True))
def jit_wegstein_iter(x, dx, g1, g0, lb, ub, exp):  # pragma: no cover
    if isinstance(x, types.Array) and x.ndim:
        return lambda x, dx, g1, g0, lb, ub, exp: array_wegstein_iter(x, dx, g1, g0, lb, ub, exp)
    else:
        return lambda x, dx, g1, g0, lb, ub, exp: scalar_wegstein_iter(x, dx, g1, g0, lb, ub, exp)

@njit(f64(f64, f64, f64, f64, f64, f64, f64), cache=True)
def scalar_wegstein_iter(x, dx, g1, g0, lb, ub, exp):
    denominator = dx-g1+g0
    if abs(denominator) > 1e-16 and abs(dx) < 1e16:
        w = (dx / denominator)
        if w > ub: w = ub
        elif w < lb: w = lb
        if not (w < 0 and exp < 1): w = w ** exp
        return w*g1 + (1.-w)*x
    else:
        return g1

@njit(cache=True)
def array_wegstein_iter(x, dx, g1, g0, lb, ub, exp):
    denominator = dx-g1+g0
    x_new = x.copy()
    w = x.copy()
    for i in np.ndindex(x.shape):
        dxi = dx[i]
        di = denominator[i]
        if np.abs(di) > 1e-16 and np.abs(dxi) < 1e16: 
            w[i] = dxi / di
        else:
            w[i] = 1
    w_min = w.min()
    if w_min < lb: w += lb - w_min
    w_max = w.max()
    if w_max > ub: w *= ub / w_max
    if lb < 0 and exp < 1 and w_min < 0: 
        for i in np.ndindex(w.shape):
            if w[i] < 0: continue
            w[i] = w[i] ** exp
    else:
        w = w ** exp
    x_new = w * g1 + (1. - w) * x
    return x_new

# Aitken

def aitken_iter(x, gg, dxg, dgg_g):
    if isinstance(x, Iterable):
        return array_aitken_iter(x, gg, dxg, dgg_g)
    else:
        return scalar_aitken_iter(x, gg, dxg, dgg_g)

@overload(aitken_iter, jit_options=dict(cache=True))
def jit_aitken_iter(x, gg, dxg, dgg_g):  # pragma: no cover
    if isinstance(x, types.Array) and x.ndim:
        return lambda x, gg, dxg, dgg_g: array_aitken_iter(x, gg, dxg, dgg_g)
    else:
        return lambda x, gg, dxg, dgg_g: scalar_aitken_iter(x, gg, dxg, dgg_g)


@njit(f64(f64, f64, f64, f64), cache=True)
def scalar_aitken_iter(x, gg, dxg, dgg_g):
    denominator = dgg_g + dxg
    if abs(denominator) > 1e-16 and abs(dxg) < 1e16:
        x -= dxg * dxg / denominator 
    else:
        x = gg
    return x

@njit(cache=True)
def array_aitken_iter(x, gg, dxg, dgg_g):
    denominator = dgg_g + dxg
    x_new = gg.copy()
    for i in np.ndindex(x.shape):
        dxgi = dxg[i]
        di = denominator[i]
        if np.abs(di) > 1e-16 and np.abs(dxgi) < 1e16: 
            x_new[i] = x[i] - dxgi * dxgi / di
    return x_new

# Anderson

@njit(cache=True)
def anderson_iter(xk, gk, rk, dG, dR, mk, damping, rcond, lb, ub, filtering=0.):
    """
    Return next guess according to Type II Anderson acceleration 
    (Walker & Ni, 2011). Rows of `dG` and `dR` are differences between 
    consecutive function evaluations and residuals, respectively, ordered
    from newest to oldest; only the first `mk` rows are used. Rows of `dR` 
    that are nearly a linear combination of newer rows are left out 
    (angle filtering; Pollock & Rebholz, 2023).
    
    """
    if mk:
        mk = min(mk, xk.size) # More differences than unknowns are always linearly dependent
        dRk = dR[:mk]
        dGk = dG[:mk]
        if filtering and mk > 1:
            # The diagonal of R is the length of each row of dR that is 
            # orthogonal to the newer rows; its ratio to the full length
            # is the sine of the angle to the span of the newer rows.
            R = np.linalg.qr(dRk.T)[1]
            keep = np.abs(np.diag(R)) >= filtering * np.sqrt((dRk * dRk).sum(axis=1))
            keep[0] = True # Always use the newest
            dRk = dRk[keep]
            dGk = dGk[keep]
        gamma = np.linalg.lstsq(dRk.T, rk, rcond)[0]
        x = gk - gamma @ dGk
        if damping != 1.0: x -= (1. - damping) * (rk - gamma @ dRk)
    else:
        x = xk + damping * rk
    return np.minimum(np.maximum(x, lb), ub)

# %% Bounded solvers

@njit(f64(f64, f64, f64), cache=True)
def not_within_bounds(x, x0, x1):
    return not (x0 < x < x1 or x1 < x < x0)

@njit(f64(f64, f64, f64, f64), cache=True)
def iteration_is_getting_stuck(x, xlast, dx, r):
    return abs((x - xlast) / dx) < r

@njit(f64(f64, f64), cache=True)
def bisect(x0, x1):
    return (x0 + x1) / 2.0

@njit(f64(f64, f64, f64, f64, f64, f64, f64), cache=True)
def false_position_iter(x0, x1, dx, y0, y1, df, xlast):
    dy = y1 - y0
    if dy:
        x = x0 + df*dx/dy
        if not_within_bounds(x, x0, x1):
            x = bisect(x0, x1)
        elif iteration_is_getting_stuck(x, xlast, dx, 0.1):
            x = (x + x0 + x1) / 3.
    else:
        x = bisect(x0, x1)
    return x

@njit(f64(f64, f64, f64, f64, f64, f64, f64, f64, f64), cache=True)
def IQ_iter(y0, y1, y2, x0, x1, x2, dx, df0, xlast):
    df1 = -y1
    df2 = -y2
    d01 = df0-df1
    d02 = df0-df2
    d12 = df1-df2
    if abs(d01) > 1e-16 and abs(d02) > 1e-16 and abs(d12) > 1e-16:
        df0_d12 = df0 / d12
        df1_d02 = df1 / d02
        df2_d01 = df2 / d01
        x = x0*df1_d02*df2_d01 - x1*df0_d12*df2_d01 + x2*df0_d12*df1_d02    
        if not_within_bounds(x, x0, x1): x = bisect(x0, x1)
    else:
        x = false_position_iter(x0, x1, dx, y0, y1, df0, xlast)
    return x

@njit(cache=True)
def raise_iter_error(): # pragma: no cover 
    raise RuntimeError('maximum number of iterations exceeded; root could not be solved')
        
@njit(cache=True)
def raise_tol_error(): # pragma: no cover
    raise RuntimeError('minimum tolerance reached; root could not be solved')

@njit(cache=True)
def raise_convergence_error(): # pragma: no cover 
    raise RuntimeError('objective function either oscillates or diverges from solution; root could not be solved')

@njit(cache=True)
def check_tols(xtol, ytol): # pragma: no cover
    if xtol <= 0. or ytol <= 0.:
        raise ValueError("xtol and ytol must be postive to check root")

@njit(cache=True)
def check_bounds(y0, y1): # pragma: no cover
    if y0 * y1 > 0.:
        raise ValueError('f(x0) and f(x1) must have opposite signs')
@njit(cache=True)
def raise_slope_error(): # pragma: no cover
    raise RuntimeError('derivative is zero; root could not be solved')
