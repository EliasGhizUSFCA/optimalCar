"""Graph search for a first guess at the fastest route.

A* runs over the terrain grid with each step costing ``distance / max_speed``
of the surface, so it already prefers fast road but will cut across grass
when that is shorter in time. It knows nothing about acceleration or
cornering; the trajectory optimizer refines it afterwards.
"""

from __future__ import annotations

import heapq

import numpy as np

from . import terrain as T
from .physics import World

_NEIGHBOURS = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def clearance_penalty(world: World, clearance: float = 3.5, weight: float = 1.5) -> np.ndarray:
    """Cost multiplier >= 1 that grows near walls, so planned lines keep room to drive."""
    m = world.map
    pen = np.ones(m.grid.shape)
    radii = np.arange(world.params.radius + 0.5, clearance + 1e-9, 0.5)
    for r in radii[::-1]:  # smaller radius (closer to a wall) overwrites with a larger penalty
        near = m.solid_mask(inflate=float(r))
        pen[near] = 1.0 + weight * (clearance - r + 0.5) / clearance
    return pen


def astar(world: World, clearance: float = 3.5) -> np.ndarray:
    """Return the time-optimal grid path from start to goal as (N, 2) metres."""
    m = world.map
    H, W = world.H, world.W
    blocked = world.blocked
    inv_speed = clearance_penalty(world, clearance) / np.maximum(T.MAX_SPEED[m.grid], 1e-3)
    vbest = T.MAX_SPEED.max()

    sx, sy = int(m.start[0]), int(m.start[1])
    gx, gy = int(m.goal[0]), int(m.goal[1])
    gr = m.goal_radius

    def h(x: int, y: int) -> float:
        return max(np.hypot(x - gx, y - gy) - gr, 0.0) / vbest

    g = np.full((H, W), np.inf)
    parent = -np.ones((H, W), dtype=np.int64)
    g[sy, sx] = 0.0
    open_heap = [(h(sx, sy), 0.0, sx, sy)]
    end = None
    while open_heap:
        _, gc, x, y = heapq.heappop(open_heap)
        if gc > g[y, x]:
            continue
        if np.hypot(x + 0.5 - m.goal[0], y + 0.5 - m.goal[1]) <= gr:
            end = (x, y)
            break
        for dx, dy in _NEIGHBOURS:
            nx, ny = x + dx, y + dy
            if nx < 0 or ny < 0 or nx >= W or ny >= H or blocked[ny, nx]:
                continue
            if dx and dy and (blocked[y, nx] or blocked[ny, x]):
                continue  # no corner cutting through walls
            step = (1.41421356 if dx and dy else 1.0) * 0.5 * (inv_speed[y, x] + inv_speed[ny, nx])
            ng = gc + step
            if ng < g[ny, nx]:
                g[ny, nx] = ng
                parent[ny, nx] = y * W + x
                heapq.heappush(open_heap, (ng + h(nx, ny), ng, nx, ny))
    if end is None:
        raise RuntimeError("goal is unreachable on this map")

    path = []
    x, y = end
    while True:
        path.append((x + 0.5, y + 0.5))
        p = parent[y, x]
        if p < 0:
            break
        y, x = divmod(int(p), W)
    path.reverse()
    path[0] = m.start
    path.append(m.goal)
    return np.array(path, dtype=float)


def resample(path: np.ndarray, spacing: float) -> np.ndarray:
    """Resample a polyline to roughly uniform spacing (keeps both ends)."""
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    n = max(int(np.ceil(s[-1] / spacing)) + 1, 2)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], axis=1)


def smooth(path: np.ndarray, iterations: int = 30, alpha: float = 0.4) -> np.ndarray:
    """Laplacian smoothing that keeps the endpoints fixed."""
    p = path.copy()
    for _ in range(iterations):
        p[1:-1] = (1 - alpha) * p[1:-1] + alpha * 0.5 * (p[:-2] + p[2:])
    return p


def path_normals(path: np.ndarray) -> np.ndarray:
    d = np.gradient(path, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    return np.stack([-d[:, 1], d[:, 0]], axis=1)
