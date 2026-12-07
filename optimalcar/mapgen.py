"""Procedural map generation.

A map is a 2D grid of terrain cells (1 cell = 1 metre) with a start pose and a
goal circle. A winding road links start and goal; off-road there is grass,
sand, water and clumps of trees. Because the road meanders, cutting across
open ground is sometimes faster, which gives the optimizer something to find.

Maps are fully determined by their seed, so a "daily" map is just
``generate(seed_from_date(date))``.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import terrain as T


@dataclass
class Map:
    grid: np.ndarray            # (H, W) int terrain ids, indexed grid[y, x]
    start: tuple[float, float]  # metres
    start_heading: float        # radians
    goal: tuple[float, float]
    goal_radius: float
    seed: int
    road_centerline: np.ndarray = field(repr=False)  # (N, 2) points

    @property
    def width(self) -> int:
        return self.grid.shape[1]

    @property
    def height(self) -> int:
        return self.grid.shape[0]

    def solid_mask(self, inflate: float = 0.0) -> np.ndarray:
        """Cells the car's centre may not enter (walls grown by ``inflate`` metres)."""
        solid = T.SOLID[self.grid]
        r = int(np.ceil(inflate))
        if r <= 0:
            return solid
        out = solid.copy()
        H, W = solid.shape
        ys, xs = np.nonzero(solid)
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy > inflate * inflate + 0.5:
                    continue
                yy = np.clip(ys + dy, 0, H - 1)
                xx = np.clip(xs + dx, 0, W - 1)
                out[yy, xx] = True
        return out


def seed_from_date(date: _dt.date | str) -> int:
    """Stable seed for a calendar day, so everyone gets the same daily map."""
    if isinstance(date, _dt.date):
        date = date.isoformat()
    return int.from_bytes(hashlib.sha256(f"optimalcar:{date}".encode()).digest()[:4], "little")


def _value_noise(rng: np.random.Generator, H: int, W: int, scale: float, octaves: int = 3) -> np.ndarray:
    """Smooth noise in [0, 1] built from bilinearly upsampled random lattices."""
    out = np.zeros((H, W))
    amp, total = 1.0, 0.0
    for o in range(octaves):
        s = scale / (2 ** o)
        gh, gw = int(np.ceil(H / s)) + 2, int(np.ceil(W / s)) + 2
        lattice = rng.random((gh, gw))
        y = np.arange(H) / s
        x = np.arange(W) / s
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = (y - y0)[:, None], (x - x0)[None, :]
        fy, fx = fy * fy * (3 - 2 * fy), fx * fx * (3 - 2 * fx)  # smoothstep
        a = lattice[np.ix_(y0, x0)]
        b = lattice[np.ix_(y0, x0 + 1)]
        c = lattice[np.ix_(y0 + 1, x0)]
        d = lattice[np.ix_(y0 + 1, x0 + 1)]
        out += amp * ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy)
        total += amp
        amp *= 0.5
    return out / total


def _catmull_rom(points: np.ndarray, samples_per_seg: int = 40) -> np.ndarray:
    p = np.vstack([points[0], points, points[-1]])
    out = []
    t = np.linspace(0, 1, samples_per_seg, endpoint=False)[:, None]
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(points[-1][None, :])
    return np.vstack(out)


def _distance_to_polyline(H: int, W: int, line: np.ndarray, max_dist: float) -> np.ndarray:
    """Distance from each cell centre to the nearest polyline sample (capped at max_dist)."""
    dist = np.full((H, W), max_dist)
    r = int(np.ceil(max_dist))
    for px, py in line[::2]:
        x0, x1 = max(int(px) - r, 0), min(int(px) + r + 1, W)
        y0, y1 = max(int(py) - r, 0), min(int(py) + r + 1, H)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = np.arange(x0, x1) + 0.5
        ys = np.arange(y0, y1) + 0.5
        d = np.hypot(xs[None, :] - px, ys[:, None] - py)
        np.minimum(dist[y0:y1, x0:x1], d, out=dist[y0:y1, x0:x1])
    return dist


def generate(seed: int, width: int = 240, height: int = 160) -> Map:
    rng = np.random.default_rng(seed)
    H, W = height, width
    margin = 12

    # Road: start on the left, goal on the right, with big vertical swings in between.
    n_ctrl = int(rng.integers(5, 8))
    xs = np.linspace(margin, W - margin, n_ctrl)
    xs[1:-1] += rng.uniform(-8, 8, n_ctrl - 2)
    ys = rng.uniform(margin + 6, H - margin - 6, n_ctrl)
    # Alternate up/down so the road meanders and shortcuts exist.
    for i in range(1, n_ctrl - 1):
        if i % 2 == 1:
            ys[i] = rng.uniform(margin + 4, H * 0.38)
        else:
            ys[i] = rng.uniform(H * 0.62, H - margin - 4)
    ctrl = np.stack([xs, ys], axis=1)
    road = _catmull_rom(ctrl)
    road_width = float(rng.uniform(3.0, 4.0))

    road_dist = _distance_to_polyline(H, W, road, max_dist=12.0)

    n_sand = _value_noise(rng, H, W, scale=40)
    n_water = _value_noise(rng, H, W, scale=55)
    n_trees = _value_noise(rng, H, W, scale=30)
    speckle = rng.random((H, W))

    grid = np.full((H, W), T.GRASS, dtype=np.int8)
    grid[n_sand > 0.58] = T.SAND
    grid[n_water > 0.66] = T.WATER
    forest = (n_trees > 0.55) & (speckle < (n_trees - 0.45) * 1.6)
    scattered = speckle < 0.012
    grid[(forest | scattered) & (grid != T.WATER)] = T.WALL
    # Keep a clear verge beside the road so it is always drivable.
    grid[road_dist < road_width + 1.5] = T.GRASS
    grid[road_dist < road_width] = T.ROAD

    # Border walls.
    grid[:2, :] = T.WALL
    grid[-2:, :] = T.WALL
    grid[:, :2] = T.WALL
    grid[:, -2:] = T.WALL

    start = tuple(road[0])
    d0 = road[min(10, len(road) - 1)] - road[0]
    heading = float(np.arctan2(d0[1], d0[0]))
    goal = tuple(road[-1])
    return Map(grid=grid, start=(float(start[0]), float(start[1])), start_heading=heading,
               goal=(float(goal[0]), float(goal[1])), goal_radius=3.0, seed=int(seed),
               road_centerline=road)
