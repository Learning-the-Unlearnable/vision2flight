"""Ordered virtual gates and Euclidean A* on a half-metre lattice."""
from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import product
from math import dist

import numpy as np
import mujoco as mj


@dataclass(frozen=True)
class Ring:
    center: tuple
    normal: tuple
    radius: float = .65

    def crossed(self, start, end):
        a = start - np.asarray(self.center)
        b = end - np.asarray(self.center)
        u, v = a @ self.normal, b @ self.normal
        return u < 0 <= v and np.linalg.norm(a + (b-a)*(-u/(v-u))) <= self.radius


RINGS = (
    Ring((2, 0, 1.5), (1, 0, 0)),
    Ring((6, 3.5, 3), (1, 0, 0)),
    Ring((9, -3, 1), (0, -1, 0)),
    Ring((13.5, 0, 2), (1, 0, 0)),
    Ring((13.5, 3.5, 4), (0, 1, 0)),
    Ring((8.5, 3.5, 1.5), (-1, 0, 0)),
)
STEP = .5
MOVES = np.array([v for v in product((-1, 0, 1), repeat=3) if any(v)]) * STEP


class Planner:
    def __init__(self, model, margin=.32):
        # Conservative axis-aligned bounds, including the cylindrical pillars.
        bounds = []
        for i in range(model.ngeom):
            g = model.geom(i)
            if g.bodyid[0] or not g.contype[0]:
                continue
            size = g.size.copy()
            if g.type[0] == mj.mjtGeom.mjGEOM_CYLINDER:
                size = size[[0, 0, 1]]
            bounds.append((g.pos-size-margin, g.pos+size+margin))
        self.low, self.high = np.array(bounds).transpose(1, 0, 2)

    def clear(self, start, moves):
        """Segment vs expanded boxes by intersecting the three axis intervals."""
        delta = moves[:, None, :]
        parallel = delta == 0
        divisor = np.where(parallel, 1., delta)
        a = (self.low-start) / divisor
        b = (self.high-start) / divisor
        enter = np.where(parallel, -np.inf, np.minimum(a, b)).max(axis=2)
        leave = np.where(parallel, np.inf, np.maximum(a, b)).min(axis=2)
        outside = (parallel & ((start < self.low) | (start > self.high))).any(axis=2)
        hits = ~outside & (np.maximum(enter, 0) <= np.minimum(leave, 1))
        return ~hits.any(axis=1)

    def leg(self, start, goal):
        queue = [(0., 0., start)]
        cost = {start: 0.}
        parent = {}
        while queue:
            _, length, here = heappop(queue)
            if here == goal:
                path = [here]
                while path[-1] != start:
                    path.append(parent[path[-1]])
                return path[::-1]
            if length > cost[here]:
                continue
            for move in MOVES[self.clear(np.asarray(here), MOVES)]:
                nxt = tuple(here + move)
                new = length + dist(here, nxt)
                if new < cost.get(nxt, np.inf):
                    cost[nxt] = new
                    parent[nxt] = here
                    heappush(queue, (new + dist(nxt, goal), new, nxt))
        raise ValueError(f"No route from {start} to {goal}")

    def route(self, start, rings=RINGS):
        path = [tuple(start)]
        for ring in rings:
            offset = STEP * np.asarray(ring.normal)
            for target in (ring.center-offset, np.asarray(ring.center), ring.center+offset):
                if np.any((target-path[-1]) % STEP):
                    raise ValueError("Checkpoints must share the planning grid")
                path.extend(self.leg(path[-1], tuple(target))[1:])
        return np.array(path)
