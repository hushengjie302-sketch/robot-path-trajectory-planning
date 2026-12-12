"""Independent numerical diagnostics. Not used in planning or timing."""
from math import factorial
import numpy as np
from numpy.polynomial import polynomial as poly
from path_planner import distances
from trajectory_generator import bernstein


def length(p):
    return float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())


def path_clearance(path, env):
    if not len(env.cylinders):
        return np.inf
    d = distances(path[:-1, :2], path[1:, :2], env.cylinders[:, :2])
    return float(np.min(d-env.cylinders[:, 3]))


def _power(ctrl):
    # Ascending monomial coefficients from the forward-difference formula.
    n = len(ctrl)-1
    return np.array([np.diff(ctrl, n=k, axis=0)[0] *
                     (factorial(n)//(factorial(k)*factorial(n-k))) for k in range(n+1)])


def _extrema(power):
    """Candidates for extrema of a vector polynomial's squared Euclidean norm."""
    sq = sum(np.convolve(col, col) for col in power.T)
    roots = poly.polyroots(poly.polyder(sq))
    re = roots.real[np.abs(roots.imag) < 1e-6]
    u = np.r_[0., re[(0 < re) & (re < 1)], 1.]
    return u, np.linalg.norm(poly.polyval(u, power), axis=0)


def closest(curve, env):
    """Numerical minimum wall distance, time, zero-based cylinder index.

    The safety proof uses control points. This separate accuracy check uses
    all real stationary points in [0,1], in addition to the two endpoints.
    """
    best = (np.inf, 0., -1)
    centers, radii = env.cylinders[:, :2], env.cylinders[:, 3]
    for k, hull in enumerate(curve.controls[:, :, :2]):
        lower = np.linalg.norm(centers-np.clip(centers, hull.min(0), hull.max(0)), axis=1)-radii
        p = _power(hull)
        for j in np.argsort(lower):
            if lower[j] > best[0]+1e-10:
                break
            off = p.copy()
            off[0] -= centers[j]
            u, d = _extrema(off)
            idx = np.argmin(d)
            if d[idx]-radii[j] < best[0]:
                best = (float(d[idx]-radii[j]), float(curve.knots[k]+u[idx]*curve.dt[k]), int(j))
    return best


def curve_length(curve):
    u, w = np.polynomial.legendre.leggauss(64)
    velocity = np.einsum("ij,sjk->sik", bernstein(4, (u+1)/2), curve.derivative_controls(1))
    return float(curve.dt @ np.linalg.norm(velocity, axis=2) @ w/2.)


def curve_stats(curve, env):
    dist, t, obs = closest(curve, env)
    error = np.linalg.norm(curve.evaluate(curve.knots)-curve.path, axis=1).max()
    stats = dict(clearance=dist, t_min=t, obstacle=obs, error=error,
                 duration=curve.knots[-1], curve_length=curve_length(curve),
                 bound=curve.clearance_bound(env))
    for k, label in [(1, "v"), (2, "a")]:
        controls = curve.derivative_controls(k)
        jump = np.linalg.norm(controls[1:, 0]-controls[:-1, -1], axis=1)
        stats[label+"_jump"] = float(jump.max()) if len(jump) else 0.
        stats[label+"_max"] = max(float(_extrema(_power(c))[1].max()) for c in controls)
    return stats
