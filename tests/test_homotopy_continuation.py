# -*- coding: utf-8 -*-
"""
Test homotopy continuation using a chemical process engineering problem
regarding a chemical recycle loop with fast, coupled reactions.

"""
from numba import njit
import numpy as np
import flexsolve as flx
from numpy.testing import assert_allclose
import pytest

feed = np.array([20, 10, 0, 0, 0, 0, 30, 15], dtype=float)
# A + B <-> C + D; A + C <-> E; 2 D <-> B + F
stoichiometry = np.array([
    [-1, -1,  1,  1, 0, 0, 0, 0],
    [-1,  0, -1,  0, 1, 0, 0, 0],
    [ 0,  1,  0, -2, 0, 1, 0, 0],
], dtype=float)
rate_constants = np.array([1e5, 5e4, 2e5])
equilibrium_constants = np.array([4., 20., 0.5])

@njit(cache=True)
def f(x, efficiency):
    if (x < 0.).any(): raise Exception('negative values are infeasible')
    reactor_feed = x + feed
    z = reactor_feed / reactor_feed.sum()
    # The reactions share reactants and products, and their rates are 
    # orders of magnitude greater than the flow rates. 
    rates = rate_constants * np.array([
        z[0] * z[1] - z[2] * z[3] / equilibrium_constants[0],
        z[0] * z[2] - z[4] / equilibrium_constants[1],
        z[3] * z[3] - z[1] * z[5] / equilibrium_constants[2],
    ])
    effluent = reactor_feed + efficiency * (rates @ stoichiometry)
    product = effluent * 0.1
    return effluent - product

solvers = (flx.fixed_point, flx.wegstein, flx.aitken, flx.anderson)
solution = np.array([
    11.215147, 12.061876, 61.621245, 40.673199, 
    53.581804, 37.264925, 270., 135.
])

def test_reactions_require_homotopy_continuation():
    for solver in solvers:
        # Without reactions, the recycle is easy to solve
        x = solver(f, feed, xtol=1e-8, maxiter=500, args=(0.,))
        assert_allclose(x, 9. * feed, rtol=1e-6)
        # Reactions consume more than is available at the first guess
        with pytest.raises(Exception):
            solver(f, feed, xtol=1e-8, maxiter=500, args=(1.,))

def test_homotopy_continuation_schedules():
    for schedule, start in [('quadratic', 0.), ('cubic', 0.), ('geometric', 1e-4)]:
        for secant in (False, True):
            p = flx.Profiler(f)
            x = flx.homotopy_continuation(
                p, feed, flx.anderson, start=start, schedule=schedule, 
                secant=secant, xtol=1e-8, maxiter=100,
            )
            assert_allclose(x, solution, rtol=1e-6)
            assert_allclose(f(x, 1.), x, rtol=1e-6)
            assert len(p.xs) < 200

def test_homotopy_continuation_adaptations():
    for adaptation in flx.homotopy_adaptations:
        for secant in (False, True):
            p = flx.Profiler(f)
            x = flx.homotopy_continuation(
                p, feed, flx.anderson, adaptation=adaptation, 
                secant=secant, xtol=1e-8, maxiter=100,
            )
            assert_allclose(x, solution, rtol=1e-6)
            assert len(p.xs) < 200

    # The contraction rate only vanishes with the step for solvers 
    # like Newton's method; here for x^2 = 1 + 8t
    newton = lambda x, t: 0.5 * (x + (1. + 8. * t) / x)
    x = flx.homotopy_continuation(
        newton, np.array([1.]), flx.fixed_point, adaptation='asymptotic',
        distance=0.2, contraction=0.1, xtol=1e-10,
    )
    assert_allclose(x, 3.)

    # Without a solver, there is nothing to adapt to but rejected steps
    with pytest.raises(ValueError):
        flx.homotopy_continuation(f, feed, adaptation='asymptotic')

def test_homotopy_continuation_step_rejection():
    efficiencies = []
    def solver(f, x, args, **options):
        efficiencies.append(args[0])
        return flx.anderson(f, x, args=args, **options)

    # The first step is too long and is cut down until it is solved
    x = flx.homotopy_continuation(
        f, feed, solver, steps=3, schedule='quadratic', xtol=1e-8, maxiter=100,
    )
    assert_allclose(x, solution, rtol=1e-6)
    assert_allclose(efficiencies[:4], [0., 0.5**2, 0.25**2, 0.125**2])
    assert efficiencies[-1] == 1.

    # Steps cannot be cut below the minimum
    with pytest.raises(RuntimeError):
        flx.homotopy_continuation(
            f, feed, flx.anderson, steps=3, schedule='quadratic', 
            minstep=0.2, xtol=1e-8, maxiter=100,
        )

    # There is no solution to go back to when the first problem fails
    with pytest.raises(RuntimeError):
        flx.homotopy_continuation(
            f, feed, flx.anderson, start=0.1, schedule='geometric', 
            xtol=1e-8, maxiter=100,
        )

def test_homotopy_continuation_without_solver():
    # The function may solve each problem by itself and the schedule 
    # may be any function of the fraction of the path
    solve = lambda x, efficiency: flx.anderson(
        f, x, xtol=1e-8, maxiter=100, args=(efficiency,)
    )
    quartic = lambda s, start: start + (1. - start) * s ** 4
    x = flx.homotopy_continuation(solve, feed, schedule=quartic)
    assert_allclose(x, solution, rtol=1e-6)

def test_conditional_homotopy_continuation():
    # The function decides when to stop iterating and when to give up, 
    # as recycle loops do
    iteration = 0
    def conditional_f(x, efficiency):
        nonlocal iteration
        iteration += 1
        if iteration > 100: raise RuntimeError('could not converge')
        y = f(x, efficiency)
        not_converged = np.abs(y - x).max() > 1e-8
        if not not_converged: iteration = 0
        return y, not_converged
    
    with pytest.raises(Exception):
        flx.conditional_anderson(lambda x: conditional_f(x, 1.), feed)
    for adaptation in flx.homotopy_adaptations:
        iteration = 0
        x = flx.conditional_homotopy_continuation(
            conditional_f, feed, flx.conditional_anderson, 
            adaptation=adaptation,
        )
        assert_allclose(x, solution, rtol=1e-6)

if __name__ == '__main__':
    test_reactions_require_homotopy_continuation()
    test_homotopy_continuation_schedules()
    test_homotopy_continuation_adaptations()
    test_homotopy_continuation_step_rejection()
    test_homotopy_continuation_without_solver()
    test_conditional_homotopy_continuation()
