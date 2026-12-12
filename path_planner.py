"""Plan with common tangents, exposed circular arcs and an in-house A* search.

The XY reduction assumes that every cylinder spans the box height. No external
graph, path-planning or trajectory-generation library is used.
"""
from collections import namedtuple
from heapq import heappop, heappush
from math import ceil, cos, hypot, pi, sin
import numpy as np

TAU = 2.0*pi
TOL = 1e-10
Arc = namedtuple("Arc", "index angle sweep")


class NoPathError(RuntimeError):
    pass


def segment_offsets(a, b, centers):
    """For each segment and each disk, return closest point minus disk center."""
    a, b = np.atleast_2d(a, b)
    d = b-a
    w = centers[None, :, :] - a[:, None, :]
    dd = np.einsum("ij,ij->i", d, d)
    t = np.einsum("ijk,ik->ij", w, d) / np.maximum(dd[:, None], 1e-30)
    return np.clip(t, 0., 1.)[:, :, None] * d[:, None, :] - w


def distances(a, b, centers):
    off = segment_offsets(a, b, centers)
    return np.hypot(off[:, :, 0], off[:, :, 1])


def lift(xy, start, goal):
    """For fixed XY path, a constant slope minimizes 3-D arc length."""
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
    if s[-1] == 0:
        return np.array([start, goal], float)
    path = np.column_stack((xy, start[2] + (goal[2]-start[2])*s/s[-1]))
    path[0], path[-1] = start, goal
    return path


def _tangents(c, r):
    """Nodes 0 and 1 are the zero-radius endpoints. Return tangent segments.

    The normal n solves n.(cj-ci) = ri - sign*rj and ||n||=1.
    sign=+1 gives external bitangents and -1 gives internal ones.
    """
    i, j = np.triu_indices(len(r), 1)
    internal = (i >= 2)
    sign = np.r_[np.ones(len(i)), -np.ones(internal.sum())]
    i, j = np.r_[i, i[internal]], np.r_[j, j[internal]]
    delta = c[j]-c[i]
    sq = np.einsum("ij,ij->i", delta, delta)
    dr = r[i]-sign*r[j]
    valid = sq-dr**2 > 1e-15
    i, j, sign, delta, sq, dr = (x[valid] for x in (i, j, sign, delta, sq, dr))
    perp = np.column_stack((-delta[:, 1], delta[:, 0]))
    u = delta * (dr/sq)[:, None]
    v = perp * (np.sqrt(sq-dr**2)/sq)[:, None]
    # Skip the duplicate direct connection between the two points.
    mask = j > 1
    normals = np.vstack((u+v, (u-v)[mask]))
    i, j, sign = (np.r_[x, x[mask]] for x in (i, j, sign))
    return i, j, c[i]+r[i, None]*normals, c[j]+(r[j]*sign)[:, None]*normals


def _visible_lines(a, b, centers, radii, box):
    keep = np.all((a >= 0) & (a <= box) & (b >= 0) & (b <= box), axis=1)
    # Chunk to limit peak memory when the graph is large.
    inds = np.flatnonzero(keep)
    for k in range(0, len(inds), 1024):
        idx = inds[k:k+1024]
        keep[idx] = np.all(distances(a[idx], b[idx], centers) >= radii-TOL, axis=1)
    return keep


def _exposed_arcs(ids, points, c, r, box):
    """Sort contacts by polar angle. Endpoints already passed the line test.

    Only the bearing to another disk and the four axis extrema can contribute
    new distance minima on a counterclockwise interval.
    """
    idx = np.flatnonzero(ids >= 2)
    if not len(idx):
        return
    vec = points[idx]-c[ids[idx]]
    theta = np.arctan2(vec[:, 1], vec[:, 0])
    order = np.lexsort((theta, ids[idx]))
    idx, theta = idx[order], theta[order]
    who = ids[idx]
    # Last contact of each circle joins the first with wrap-around.
    nxt = np.arange(1, len(idx)+1)
    first = np.r_[0, 1+np.flatnonzero(np.diff(who))]
    last = np.r_[first[1:]-1, len(idx)-1]
    nxt[last] = first
    sweep = theta[nxt]-theta
    sweep[last] += TAU
    ok = sweep < TAU-TOL
    for lo, hi in zip(first, last):
        i = who[lo]
        x, y = c[i]
        cuts = [ang for ang, gap in zip((0., pi/2, pi, 3*pi/2),
                                        (box[0]-x, box[1]-y, x, y))
                if gap < r[i]-TOL]
        delta = c[2:]-c[i]
        d = np.hypot(delta[:, 0], delta[:, 1])
        overlap = np.abs(d-r[i]) < r[2:]-TOL
        overlap[i-2] = False
        for dx, dy in delta[overlap]:
            cuts.append(np.arctan2(dy, dx))
        sl = slice(lo, hi+1)
        for angle in cuts:
            ok[sl] &= ((angle-theta[sl]) % TAU > sweep[sl])
    for k in np.flatnonzero(ok):
        yield idx[k], idx[nxt[k]], Arc(who[k]-2, theta[k], sweep[k])


def _shortest(start, goal, centers, radii, box):
    """Compute the shortest route on the tangent graph for the active disks."""
    c = np.vstack((start, goal, centers))
    r = np.r_[0., 0., radii]
    i, j, a, b = _tangents(c, r)
    valid = _visible_lines(a, b, centers, radii, box)
    i, j, a, b = (x[valid] for x in (i, j, a, b))
    ids = np.r_[0, 1, i[i >= 2], j]
    points = np.vstack((start, goal, a[i >= 2], b))
    graph = [[] for _ in points]
    left = i.copy()
    left[i >= 2] = np.arange(2, 2+np.count_nonzero(i >= 2))
    right = np.arange(len(points)-len(j), len(points))
    right[j == 1] = 1
    for u, v, length in zip(left, right, np.linalg.norm(a-b, axis=1)):
        graph[u].append((v, length, None))
        graph[v].append((u, length, None))
    for u, v, arc in _exposed_arcs(ids, points, c, r, box):
        length = arc.sweep*radii[arc.index]
        graph[u].append((v, length, arc))
        reverse = Arc(arc.index, arc.angle+arc.sweep, -arc.sweep)
        graph[v].append((u, length, reverse))

    # Consistent heuristic: every straight or curved edge dominates its chord.
    h = np.linalg.norm(points-goal, axis=1)
    best = [float("inf")]*len(graph)
    best[0] = 0.
    parent = {}
    queue = [(h[0], 0., 0)]
    while queue:
        _, cost, u = heappop(queue)
        if cost > best[u]:
            continue
        if u == 1:
            chain = []
            while u:
                prev, arc = parent[u]
                chain.append((points[prev], points[u], arc))
                u = prev
            return cost, chain[::-1]
        for v, weight, arc in graph[u]:
            cand = cost + weight
            if cand < best[v]:
                best[v] = cand
                parent[v] = u, arc
                heappush(queue, (cand+h[v], cand, v))
    raise NoPathError("No connection on the tangent graph.")


def _outside_vertices(chain, centers, radii, turn_limit):
    """Replace each arc by intersections of consecutive supporting tangents.

    Adjacent graph arcs on the same circle are merged before discretization.
    Straight edges need no interior samples, as tangency points are collinear
    with their two neighbours on the circumscribed polyline.
    """
    bends = []
    for _, _, arc in chain:
        if arc is None:
            continue
        if bends and bends[-1].index == arc.index:
            old = bends[-1]
            bends[-1] = Arc(old.index, old.angle, old.sweep+arc.sweep)
        else:
            bends.append(arc)
    points = [chain[0][0]]
    for i, angle, sweep in bends:
        if abs(sweep) < TOL:
            continue
        steps = max(1, int(ceil(abs(sweep)/turn_limit)))
        step = sweep/steps
        scale = radii[i]/cos(step/2)
        for k in range(steps):
            phi = angle + (k+0.5)*step
            points.append(centers[i]+scale*np.array([cos(phi), sin(phi)]))
    points.append(chain[-1][1])
    return np.array(points)


class TangentPlanner:
    """Lazy disk activation. The returned N x 3 polyline is checked in full."""
    def __init__(self, env, start, goal, epsilon=0.2, pad=0.005, max_turn=18.):
        self.env = env
        self.start, self.goal = np.array(start, float), np.array(goal, float)
        self.box = np.asarray(env.space_size[:2])
        self.centers = env.cylinders[:, :2]
        self.radii = env.cylinders[:, 3]+epsilon
        self.epsilon, self.pad = epsilon, pad
        if epsilon < 0 or pad <= 0 or not 0 < max_turn <= 90:
            raise ValueError("Require epsilon >= 0, pad > 0 and 0 < max_turn <= 90.")
        self.max_turn = np.deg2rad(max_turn)
        if np.any(env.cylinders[:, 2] < env.space_size[2]):
            raise ValueError("XY reduction requires full-height cylinders.")
        for label, p in (("Start", self.start), ("Goal", self.goal)):
            if p.shape != (3,) or env.is_outside(p) or env.is_collide(p, epsilon):
                raise ValueError(label+" is outside the box or in the exclusion zone.")
        self.active = np.array([], dtype=int)
        self.rounds = 0

    def plan(self):
        endpoints = np.vstack((self.start[:2], self.goal[:2]))
        d = distances(*endpoints, self.centers)[0]
        extra = self.pad
        if len(self.radii):
            gaps = np.linalg.norm(endpoints[:, None]-self.centers, axis=2)-self.radii
            extra = min(extra, float(gaps.min())/2)
        # A narrow passage might not admit the additional design margin.
        for trial in range(5):
            self.used_pad = extra*(0.1**trial)
            try:
                return self._solve(endpoints, d, self.radii+self.used_pad)
            except NoPathError:
                if trial == 4:
                    raise

    def _solve(self, line, direct_d, inflated):
        active = direct_d < inflated
        self.initial_count = int(active.sum())
        self.rounds = 0
        if not active.any():
            self.active = np.array([], dtype=int)
            self.graph_length = float(np.linalg.norm(self.goal-self.start))
            return lift(line, self.start, self.goal)
        while True:
            self.rounds += 1
            c, r = self.centers[active], inflated[active]
            length, chain = _shortest(*line, c, r, self.box)
            for level in range(14):
                xy = _outside_vertices(chain, c, r, self.max_turn/(2**level))
                if np.any((xy < 0) | (xy > self.box)):
                    continue
                ds = distances(xy[:-1], xy[1:], self.centers)
                if np.any(ds[:, active] < r-TOL):
                    continue
                hit = np.any(ds < inflated-TOL, axis=0) & ~active
                if hit.any():
                    active |= hit
                    break
                if np.any(ds <= self.radii):
                    raise NoPathError("The strict safety margin could not be certified.")
                self.active = np.flatnonzero(active)
                self.graph_length = hypot(length, self.goal[2]-self.start[2])
                return lift(xy, self.start, self.goal)
            else:
                raise NoPathError("Could not safely discretize the arc path.")

    def lower_bound(self):
        """Relaxation for quality measurement only, never used to plan.

        Retain a pairwise disjoint subset of active disks at the required
        radii. Drop the walls and allow boundary contact. A shortest curve in
        this relaxed plane alternates between common tangents and circular
        arcs. Its length, lifted to 3-D, bounds the original cost from below.
        """
        a, b = self.start[:2], self.goal[:2]
        ids = self.active
        c, r = self.centers[ids], self.radii[ids]
        selected = []
        for i in np.argsort(distances(a, b, c)[0]-r):
            if np.all(np.linalg.norm(c[selected]-c[i], axis=1) > r[selected]+r[i]+TOL):
                selected.append(i)
        if not selected:
            return float(np.linalg.norm(self.goal-self.start))
        # Shift coordinates so a positive lower box limit never constrains a disk.
        shift = np.maximum(0., np.max(r[selected, None]-c[selected], axis=0))+1.
        length, _ = _shortest(a+shift, b+shift, c[selected]+shift, r[selected],
                              np.array([np.inf, np.inf]))
        return hypot(length, self.goal[2]-self.start[2])
