"""Eight-neighbour A* reference. Exact edge checks, also for diagonal moves."""
from heapq import heappop, heappush
from math import hypot
import numpy as np

from path_planner import NoPathError, lift, distances


def grid_path(env, start, goal, epsilon=0.2, step=0.25):
    """Endpoints must be grid vertices. The baseline optimizes lattice length."""
    dims = np.floor(np.array(env.space_size[:2])/step).astype(int)+1
    endpoints = np.array((start, goal))[:, :2]/step
    if not np.allclose(endpoints, np.rint(endpoints)):
        raise ValueError("Grid and endpoints are not aligned.")
    src, dst = map(tuple, np.rint(endpoints).astype(int).tolist())
    if any(env.is_outside(p) or env.is_collide(p, epsilon) for p in (start, goal)):
        raise ValueError("Invalid endpoint.")
    # Spatial buckets: only a disk within r + sqrt(2)*step of the source
    # of a move can obstruct it. Include the entire bounding square.
    buckets = {}
    c, r = env.cylinders[:, :2], env.cylinders[:, 3]+epsilon
    for index, (xy, rad) in enumerate(zip(c, r)):
        low = np.maximum(np.ceil((xy-rad)/step-1.415).astype(int), 0)
        high = np.minimum(np.floor((xy+rad)/step+1.415).astype(int), dims-1)
        for i in range(low[0], high[0]+1):
            for j in range(low[1], high[1]+1):
                buckets.setdefault((i, j), []).append(index)
    width, height = dims.tolist()
    moves = [(i, j, hypot(i, j)) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
    records = {src: 0.}
    parent = {}
    queue = [(0., 0., src)]
    while queue:
        _, cost, u = heappop(queue)
        if cost > records[u]:
            continue
        if u == dst:
            path = [u]
            while u != src:
                u = parent[u]
                path.append(u)
            return lift(np.asarray(path[::-1])*step, start, goal)
        possible = []
        for dx, dy, length in moves:
            i, j = u[0]+dx, u[1]+dy
            cand = cost+length
            if 0 <= i < width and 0 <= j < height and cand+1e-12 < records.get((i, j), np.inf):
                possible.append(((i, j), cand))
        if not possible:
            continue
        ids = buckets.get(u)
        if ids:
            b = np.array([v for v, _ in possible])*step
            d = distances(np.broadcast_to(np.array(u)*step, b.shape), b, c[ids])
            valid = np.all(d > r[ids], axis=1)
            possible = [m for m, keep in zip(possible, valid) if keep]
        for v, cand in possible:
            records[v] = cand
            parent[v] = u
            dx, dy = abs(dst[0]-v[0]), abs(dst[1]-v[1])
            h = max(dx, dy)+(2.**.5-1)*min(dx, dy)
            heappush(queue, (cand+h, cand, v))
    raise NoPathError("No route at this grid spacing.")


def shortcut(env, path, epsilon=0.2):
    """Shortest visible subsequence of the grid path, by a DAG recurrence."""
    xy = path[:, :2]
    last = len(path)-1
    costs, parent = np.full(len(path), np.inf), np.zeros(len(path), int)
    costs[0] = 0.
    c, r = env.cylinders[:, :2], env.cylinders[:, 3]+epsilon
    # For each endpoint, try predecessor candidates in increasing cost order.
    # Stop after finding the first valid edge (all remaining costs are higher).
    for k in range(1, last+1):
        cand = costs[:k]+np.linalg.norm(xy[:k]-xy[k], axis=1)
        for j in np.argsort(cand):
            if np.all(distances(xy[j], xy[k], c) > r):
                costs[k], parent[k] = cand[j], j
                break
        if not np.isfinite(costs[k]):
            raise NoPathError("Could not verify the original grid edges.")
    order = [last]
    while order[-1]:
        order.append(parent[order[-1]])
    return lift(xy[order[::-1]], path[0], path[-1])
