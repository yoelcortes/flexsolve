# -*- coding: utf-8 -*-
"""
Quasi-Newton solvers for systems of nonlinear equations.

"""
import numpy as np
from numba.extending import register_jitable
from . import utils

__all__ = ('schubert',)

@register_jitable(cache=True)
def forward_difference_jacobian(f, x, y, args):
    n = x.size
    J = np.zeros((y.size, n))
    for j in range(n):
        dx = 1.5e-8 * max(abs(x[j]), 1.) # Square root of machine precision, relative to x
        x1 = x.copy()
        x1[j] += dx
        J[:, j] = (f(x1, *args) - y) / dx
    return J

@register_jitable(cache=True)
def schubert(f, x, jac=None, sparsity=None, xtol=0., ytol=5e-8, args=(),
             maxiter=50, checkiter=True, checkconvergence=True,
             backtracks=10, maxstep=np.inf):
    """
    Schubert's quasi-Newton solver for systems of nonlinear equations with
    a sparse Jacobian.

    Parameters
    ----------
    f : Callable
        Objective function in the form of `f(x, *args)` that returns the
        residuals as a 1d array (the same size as x).
    x : 1d array
        Root guess.
    jac : Callable, optional
        Jacobian in the form of `jac(x, *args)`, where `jac[i, j]` is the
        derivative of residual i with respect to `x[j]`. It is only
        evaluated at the root guess and wherever the approximate Jacobian
        fails to give a step that reduces the residuals. Defaults to forward
        differences.
    sparsity : 2d array of bool, optional
        Whether each element of the Jacobian may change (True) or is a known
        constant (False). Defaults to the nonzero elements of the first
        Jacobian (zeros are known constants).
    xtol : float, optional
        Solver stops when the largest absolute step is under xtol.
        Defaults to 0.
    ytol : float, optional
        Solver stops when the largest absolute residual is under ytol.
        Defaults to 5e-8.
    args : tuple, optional
        Arguments to pass to f and jac.
    maxiter : int, optional
        Maximum number of iterations. Defaults to 50.
    checkiter : bool, optional
        Whether to raise a RuntimeError when the maximum number of iterations
        is exceeded. Defaults to True.
    checkconvergence : bool, optional
        Whether to raise a RuntimeError when no step along the Newton
        direction of a just evaluated Jacobian reduces the residuals.
        Otherwise, the last point is returned. Defaults to True.
    backtracks : int, optional
        Maximum number of times a step is halved to reduce the residuals.
        Defaults to 10.
    maxstep : float, optional
        Largest absolute change of a variable in one step. Defaults to no
        limit.

    Notes
    -----
    Each iteration solves J_k @ p_k = -f(x_k) for the step direction and takes
    the step x_{k+1} = x_k + t_k * p_k, where the step length, t_k, is halved
    from 1 (or from the largest step allowed) until the Euclidean norm of the
    residuals is reduced [1]_. The
    approximate Jacobian is then updated row by row with the step,
    s = t_k * p_k, and the change in residuals, y = f(x_{k+1}) - f(x_k):

        J_{k+1}[i] = J_k[i] + (y[i] - J_k[i] @ s) * s_i / (s_i @ s_i)

    where s_i is the step without the variables at the known constants of
    row i. Every row changes the least (in the Frobenius norm) to satisfy the
    secant equation, J_{k+1} @ s = y, while the known constants stay the same.
    A row is not updated when s_i is zero. When all elements of the Jacobian
    may change, this is Broyden's method [2]_.

    References
    ----------
    .. [1] Schubert, L. K. Modification of a Quasi-Newton Method for Nonlinear
        Equations with a Sparse Jacobian. Math. Comput. 1970, 24 (109), 27-30.
    .. [2] Broyden, C. G. A Class of Methods for Solving Nonlinear Simultaneous
        Equations. Math. Comput. 1965, 19 (92), 577-593.

    Examples
    --------
    Solve Broyden's tridiagonal function, where each residual depends only on
    a variable and its two neighbors:

    >>> import flexsolve as flx
    >>> import numpy as np
    >>> def f(x):
    ...     y = (3 - 2 * x) * x + 1
    ...     y[1:] -= x[:-1]
    ...     y[:-1] -= 2 * x[1:]
    ...     return y
    >>> n = 10
    >>> index = np.arange(n)
    >>> sparsity = abs(index[:, None] - index) <= 1
    >>> x = flx.schubert(f, -np.ones(n), sparsity=sparsity, ytol=1e-9)
    >>> bool(abs(f(x)).max() < 1e-9)
    True

    """
    x = x.copy()
    y = f(x, *args)
    if jac is None:
        J = forward_difference_jacobian(f, x, y, args)
    else:
        J = jac(x, *args).copy()
    if sparsity is None:
        mask = (J != 0.) * 1.
    else:
        mask = sparsity * 1.
    norm = (y * y).sum()
    evaluated = True # Whether the Jacobian was just evaluated at x
    for iter in range(maxiter):
        if np.abs(y).max() < ytol: return x
        p = np.linalg.solve(J, -y)
        largest = np.abs(p).max()
        t = maxstep / largest if largest > maxstep else 1.
        x1 = x + t * p
        y1 = f(x1, *args)
        norm1 = (y1 * y1).sum()
        for backtrack in range(backtracks):
            if norm1 < norm: break # Also False for residuals that are not finite
            t *= 0.5
            x1 = x + t * p
            y1 = f(x1, *args)
            norm1 = (y1 * y1).sum()
        if not norm1 < norm:
            if evaluated:
                if checkconvergence: utils.raise_convergence_error()
                return x
            # Start over from the Jacobian at this point
            if jac is None:
                J = forward_difference_jacobian(f, x, y, args)
            else:
                J = jac(x, *args).copy()
            evaluated = True
            continue
        s = t * p
        S = mask * s # Row i is the step without the variables at its known constants
        SS = (S * S).sum(axis=1)
        updated = SS > 0.
        secant_error = y1 - y - J @ s
        J += np.expand_dims(updated * secant_error / (SS + ~updated), -1) * S
        x = x1
        y = y1
        norm = norm1
        evaluated = False
        if np.abs(s).max() < xtol: return x
    if np.abs(y).max() < ytol: return x
    if checkiter: utils.raise_iter_error()
    return x
