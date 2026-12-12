"""Quintic Bezier interpolation with a continuous-time separation certificate.

All node velocities are shared between adjacent pieces. Projecting Bezier
control points into supporting half-spaces preserves a C2 join and prevents a
smooth segment from cutting through an obstacle between two safe samples.
"""
from math import factorial
import numpy as np
from path_planner import segment_offsets

BINOMIAL = [np.array([factorial(n)//(factorial(j)*factorial(n-j))
                      for j in range(n+1)]) for n in range(6)]


def bernstein(n, u):
    j = np.arange(n+1)
    s = np.asarray(u)[..., None]
    return BINOMIAL[n]*s**j*(1.-s)**(n-j)


def _support(path, env):
    off = segment_offsets(path[:-1, :2], path[1:, :2], env.cylinders[:, :2])
    dist = np.linalg.norm(off, axis=2)
    if np.any(dist == 0.):
        raise ValueError("Input path crosses a cylinder axis.")
    return off/dist[:, :, None], dist-env.cylinders[:, 3]


def _safe_scales(path, env, eps, dt, v):
    """Clip only the magnitude at a knot. Both adjacent pieces constrain it."""
    normals, free = _support(path, env)
    gap = free-eps
    if np.any(gap <= 0) or np.any((path < 0) | (path > env.space_size)):
        raise ValueError("Unsafe input polyline.")
    scales = np.ones(len(path))
    centers = env.cylinders[:, :2]
    for sl, sign in ((slice(None, -1), 1.), (slice(1, None), -1.)):
        p = path[sl]
        # P2 (or P3 at the right end) is the farthest of the two controls.
        step = sign*(2./5.)*dt[:, None]*v[sl]
        room = np.where(step > 0, np.asarray(env.space_size)-p, p)
        cap_box = np.full_like(step, np.inf)
        np.divide(room, np.abs(step), out=cap_box, where=step != 0.)
        limit = np.min(cap_box, axis=1)
        if len(centers):
            projection = np.einsum("ijk,ijk->ij", normals, p[:, None, :2]-centers)
            # Reserve 10% of the segment's extra gap even after smoothing.
            budget = projection - env.cylinders[:, 3] - eps - 0.10*gap
            decrease = -np.einsum("ijk,ik->ij", normals, step[:, :2])
            cap = np.where(decrease > 0., budget/np.maximum(decrease, 1e-30), np.inf)
            limit = np.minimum(limit, np.min(cap, axis=1))
        scales[sl] = np.minimum(scales[sl], np.maximum(0., limit))
    return scales


class Trajectory:
    def __init__(self, path, knots, velocity, scales):
        self.path, self.knots, self.scales = path, knots, scales
        self.dt = np.diff(knots)
        da = self.dt[:, None]*velocity[:-1]/5.
        db = self.dt[:, None]*velocity[1:]/5.
        a, b = path[:-1], path[1:]
        self.controls = np.stack((a, a+da, a+2*da, b-2*db, b-db, b), axis=1)

    def derivative_controls(self, order):
        if order not in range(6):
            raise ValueError("Derivative order must be in 0..5.")
        c = self.controls
        for n in range(5, 5-order, -1):
            c = n*np.diff(c, axis=1)/self.dt[:, None, None]
        return c

    def evaluate(self, t, order=0):
        """Evaluate position, velocity or higher derivatives in physical time."""
        t = np.asarray(t, dtype=float)
        if np.any((t < 0) | (t > self.knots[-1])):
            raise ValueError("Time outside trajectory domain.")
        i = np.clip(np.searchsorted(self.knots, t, side="right")-1, 0, len(self.dt)-1)
        u = (t-self.knots[i])/self.dt[i]
        weights = bernstein(5-order, u)
        return np.einsum("...j,...jk->...k", weights, self.derivative_controls(order)[i])

    def sample(self, samples_per_piece=100):
        grids = [np.linspace(a, b, samples_per_piece, endpoint=False)
                 for a, b in zip(self.knots, self.knots[1:])]
        t = np.r_[np.concatenate(grids), self.knots[-1]]
        return t, self.evaluate(t)

    def clearance_bound(self, env):
        """A guaranteed lower bound on the curve's distance to physical walls
        of the cylinders, by convexity of each segment's control hull.
        """
        if not len(env.cylinders):
            return np.inf
        n, _ = _support(self.path, env)
        offsets = self.controls[:, :, None, :2]-env.cylinders[:, :2]
        return float(np.min(np.einsum("sjik,sik->sji", offsets, n)-env.cylinders[:, 3]))


def generate_trajectory(path, env, epsilon=0.2, speed=1.25, accel=1.5, protect=True):
    """Interpolate all input points. speed and accel are timing scales, not limits.

    Set protect=False only for the unsafe interpolation control experiment.
    """
    p = np.asarray(path, dtype=float)
    if p.ndim != 2 or len(p) < 2 or p.shape[1] != 3 or min(speed, accel) <= 0:
        raise ValueError("Require an N x 3 path and positive timing scales.")
    if any(env.is_outside(q) for q in p):
        raise ValueError("A waypoint is outside the flight volume.")
    diff = np.diff(p, axis=0)
    ds = np.linalg.norm(diff, axis=1)
    if np.any(ds == 0):
        if len(ds) == 1:
            if env.is_collide(p[0], epsilon):
                raise ValueError("Stationary point in a cylinder.")
            return Trajectory(p, np.array([0., 1.]), np.zeros_like(p), np.ones(2))
        raise ValueError("Remove consecutive duplicate knots before interpolation.")
    dt = np.maximum(ds/speed, np.sqrt(2*ds/accel))
    unit = diff/ds[:, None]
    v = np.zeros_like(p)
    direction = unit[:-1]+unit[1:]
    avg = ds/dt
    v[1:-1] = direction*np.minimum(avg[:-1], avg[1:])[:, None]/2
    scale = _safe_scales(p, env, epsilon, dt, v) if protect else np.ones(len(p))
    curve = Trajectory(p, np.r_[0., np.cumsum(dt)], v*scale[:, None], scale)
    if protect:
        if np.any((curve.controls < -1.e-12) | (curve.controls > np.asarray(env.space_size)+1.e-12)):
            raise ArithmeticError("Control points outside flight volume.")
        if curve.clearance_bound(env) <= epsilon:
            raise ArithmeticError("Failed continuous-time clearance check.")
    return curve
