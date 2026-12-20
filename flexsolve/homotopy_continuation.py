# -*- coding: utf-8 -*-
"""
Homotopy continuation solver.

"""
from numpy.linalg import norm

__all__ = ('homotopy_continuation', 'conditional_homotopy_continuation',
           'homotopy_schedules', 'homotopy_adaptations')

# Homotopy parameter, t, as a function of the fraction of the path, s.
# Both go from the start to 1 as s goes from 0 to 1.

def quadratic(s, start):
    """Step grows linearly."""
    return start + (1. - start) * s * s

def cubic(s, start):
    """Step grows quadratically."""
    return start + (1. - start) * s * s * s

def geometric(s, start):
    """Constant ratio between steps. The start must be over 0."""
    return start ** (1. - s)

#: dict[str, function] Available schedules for the homotopy parameter.
homotopy_schedules = {
    'quadratic': quadratic,
    'cubic': cubic,
    'geometric': geometric,
}

#: tuple[str] Available adaptations of the step length.
homotopy_adaptations = ('rejection', 'iterations', 'asymptotic')

def deceleration(value, nominal, order):
    # Factor that divides the step for a value proportional to step ** order
    # to meet its nominal value, limited to 1/2 and 2 (Allgower and Georg, 1990).
    if value > nominal * 2. ** order: return 2.
    if value <= nominal * 0.5 ** order: return 0.5
    return (value / nominal) ** (1. / order)

def homotopy_continuation(
        f, x, solver=None, args=(), start=0., steps=10, schedule='cubic',
        adaptation='rejection', minstep=1e-3, maxstep=1., secant=False,
        iterations=12, distance=0.05, contraction=None, **options
    ):
    """
    Solve a problem at a homotopy parameter of 1 by following the solution
    from an easier problem at a homotopy parameter of `start`.

    The path is followed with a predictor-corrector method with adaptive
    step length. The corrector is the solver. When the solver fails,
    the step is rejected and half the step is tried from the last solution.
    The step does not grow right after it is rejected. A RuntimeError is
    raised when the first problem fails or the smallest step is rejected.

    Parameters
    ----------
    f : function
        If a solver is given, f(x, t, *args) is the function solved by
        solver(f, x, args=(t, *args), **options). Otherwise, f(x, t, *args)
        must return the solution at t given the guess x. In either case, an
        exception means that the problem could not be solved at t.
    x :
        Guess of the solution at the start.
    solver : function, optional
        Solver for each step (e.g., fixed_point, wegstein, aitken, anderson).
    args : tuple, optional
        Arguments to pass to f after the homotopy parameter.
    start : float, optional
        Homotopy parameter of the first problem. Defaults to 0.
    steps : int, optional
        Number of problems solved from the start to 1 at the first step
        length. Defaults to 10.
    schedule : str or function, optional
        Name of a schedule in `homotopy_schedules` or a function, t(s, start),
        which returns the homotopy parameter given the fraction of the path
        (t(0, start) = start and t(1, start) = 1). Defaults to 'cubic'.
    adaptation : str, optional
        How the step length adapts after a solution (a solver is required
        for all but 'rejection'):

        * 'rejection': The step is doubled [2]_.
        * 'iterations': The step is multiplied by the ratio of the nominal
          to the actual number of iterations (evaluations of f) [3]_.
        * 'asymptotic': The step is divided by the largest of the factors
          that would bring the distance and the contraction rate of the
          solver to their nominal values (assuming they are proportional
          to the step and to the step squared, respectively) [1]_. The
          distance is the norm of the first correction, f(x, t) - x,
          relative to the norm of x. The contraction rate is the ratio of
          the norms of the second and first corrections. A step that is
          over twice too long is rejected before the solver continues.

        The step is at most halved or doubled. Defaults to 'rejection'.
    minstep : float, optional
        Smallest step as a fraction of the path. Defaults to 1e-3.
    maxstep : float, optional
        Largest step as a fraction of the path. Defaults to 1 (no limit).
    secant : bool, optional
        Whether to extrapolate the last two solutions as the guess of
        each step. Defaults to False (the guess is the last solution).
    iterations : int, optional
        Nominal number of iterations. Defaults to 12.
    distance : float, optional
        Nominal distance. Defaults to 0.05.
    contraction : float, optional
        Nominal contraction rate. Defaults to None (not considered) because
        the contraction rate of a fixed-point solver does not vanish with
        the step as it does for Newton's method.
    **options :
        Options to pass to the solver.

    References
    ----------
    .. [1] Allgower, E. L.; Georg, K. Numerical Continuation Methods: An
        Introduction; Springer, 1990; Chapter 6.
    .. [2] Bates, D. J.; Hauenstein, J. D.; Sommese, A. J.; Wampler, C. W.
        Adaptive Multiprecision Path Tracking. SIAM J. Numer. Anal. 2008,
        46 (2), 722-746.
    .. [3] Crisfield, M. A. A Fast Incremental/Iterative Solution Procedure
        That Handles "Snap-Through". Comput. Struct. 1981, 13, 55-62.

    """
    return follow_path(
        f, x, solver, args, False, start, steps, schedule, adaptation, minstep,
        maxstep, secant, iterations, distance, contraction, options
    )

def conditional_homotopy_continuation(
        f, x, solver, args=(), start=0., steps=10, schedule='cubic',
        adaptation='rejection', minstep=1e-3, maxstep=1., secant=False,
        iterations=12, distance=0.05, contraction=None, **options
    ):
    """
    Solve a problem at a homotopy parameter of 1 by following the solution
    from an easier problem at a homotopy parameter of `start`, as in
    `homotopy_continuation`, but with a conditional solver.

    Parameters
    ----------
    f : function
        f(x, t, *args) must return the next iteration of x at t and whether
        to continue iterating. An exception means that the problem could
        not be solved at t.
    x :
        Guess of the solution at the start.
    solver : function
        Conditional solver for each step (e.g., conditional_fixed_point,
        conditional_wegstein, conditional_aitken, conditional_anderson),
        called as solver(f, x, **options) for f at a constant t.

    Other Parameters
    ----------------
    args, start, steps, schedule, adaptation, minstep, maxstep, secant, iterations, distance, contraction :
        Same as in `homotopy_continuation`.
    **options :
        Options to pass to the solver.

    """
    return follow_path(
        f, x, solver, args, True, start, steps, schedule, adaptation, minstep,
        maxstep, secant, iterations, distance, contraction, options
    )

def follow_path(
        f, x, solver, args, conditional, start, steps, schedule, adaptation,
        minstep, maxstep, secant, iterations, distance, contraction, options
    ):
    if isinstance(schedule, str): schedule = homotopy_schedules[schedule]
    if steps < 2: raise ValueError('at least 2 steps are required')
    if adaptation not in homotopy_adaptations:
        raise ValueError(f'adaptation must be one of {homotopy_adaptations}')
    monitor = adaptation != 'rejection'
    if monitor and solver is None:
        raise ValueError(f'a solver is required for {adaptation!r} adaptation')
    asymptotic = adaptation == 'asymptotic'
    order = 2 if secant else 1 # Order of the distance with respect to the step
    step = min(1. / (steps - 1), maxstep)
    s = 0. # Fraction of the path
    last = None # Last solution and step, if any
    rejected = True # No growth after the first solution or a rejected step
    iteration = 0 # Number of iterations of the solver
    first = second = 0. # Norms of the first two corrections of the solver
    magnitude = 0. # Norm of the guess

    def monitored(x, t, *args):
        nonlocal iteration, first, second, magnitude
        result = f(x, t, *args)
        y = result[0] if conditional else result
        iteration += 1
        # Steps are not rejected at the first problem (s = 0); its guess did not come from a step
        if iteration == 1:
            first = norm(y - x)
            magnitude = norm(x)
            if asymptotic and s and first > 2. ** order * distance * magnitude:
                raise RuntimeError('step is over twice too long')
        elif iteration == 2:
            second = norm(y - x)
            if asymptotic and s and contraction and second > 4. * contraction * first:
                raise RuntimeError('step is over twice too long')
        return result

    iterate = monitored if monitor else f
    while True:
        t = schedule(s, start)
        guess = x + (x - last[0]) * (step / last[1]) if secant and last else x
        try:
            iteration = 0
            if solver is None:
                solution = f(guess, t, *args)
            elif conditional:
                solution = solver(lambda x: iterate(x, t, *args), guess, **options)
            else:
                solution = solver(iterate, guess, args=(t, *args), **options)
        except Exception as error:
            step *= 0.5
            if s == 0. or step < minstep: # No solution to go back to or step too small
                raise RuntimeError(
                    f'homotopy continuation failed at a homotopy parameter of {t:.3g}'
                ) from error
            s -= step # Half the step from the last solution
            rejected = True
            continue
        if s == 1.: return solution
        if s == 0. or not monitor:
            factor = 0.5
        elif asymptotic:
            factor = deceleration(first, distance * magnitude, order)
            if contraction and iteration > 1:
                factor = max(factor, deceleration(second, contraction * first, 2))
        else:
            factor = deceleration(iteration, iterations, 1)
        if rejected: factor = max(factor, 1.)
        if s: last = (x, step)
        x = solution
        step = min(max(step / factor, minstep), maxstep, 1. - s)
        rejected = False
        s += step
        if 1. - s < 1e-12: s = 1. # No round-off error at the end
