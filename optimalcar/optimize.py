"""Cross-entropy-method search for the fastest racing line.

A candidate is a smooth sideways offset of a reference line (sampled at
``knot_spacing`` metres and smoothed) plus four driving-style parameters.
Every generation a population of candidates is driven through the simulator
in one batch; the fastest few refit the sampling distribution. The search
starts from several reference lines (the A* route and the road) and keeps
the best run found.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .follower import DriveStyle, drive, resample_rows
from .physics import World
from .planner import astar, path_normals, resample, smooth

STYLE_NAMES = ["lookahead", "lookahead_gain", "corner_scale", "brake_scale"]
STYLE_MEAN = np.array([4.0, 0.35, 0.9, 0.8])
STYLE_STD = np.array([1.0, 0.08, 0.15, 0.15])
STYLE_LO = np.array([1.5, 0.05, 0.3, 0.3])
STYLE_HI = np.array([12.0, 1.0, 2.0, 1.5])


@dataclass
class Candidate:
    reference: np.ndarray
    normals: np.ndarray
    knot_s: np.ndarray
    s: np.ndarray
    max_offset: float
    smooth_sigma: float

    @staticmethod
    def build(reference: np.ndarray, knot_spacing: float, max_offset: float) -> "Candidate":
        ref = smooth(resample(reference, 1.0), iterations=20)
        seg = np.hypot(*np.diff(ref, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        n_knots = max(int(np.ceil(s[-1] / knot_spacing)) + 1, 3)
        return Candidate(ref, path_normals(ref), np.linspace(0, s[-1], n_knots), s,
                         max_offset, smooth_sigma=knot_spacing * 0.5)

    @property
    def n_knots(self) -> int:
        return len(self.knot_s)

    def lines(self, offsets: np.ndarray) -> np.ndarray:
        """offsets (B, K) at knots -> (B, M, 2) driving lines."""
        offsets = np.clip(offsets, -self.max_offset, self.max_offset).copy()
        offsets[:, 0] = 0.0   # start where the car starts
        offsets[:, -1] = 0.0  # finish in the goal
        dense = np.stack([np.interp(self.s, self.knot_s, o) for o in offsets])
        r = int(3 * self.smooth_sigma)
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / self.smooth_sigma) ** 2)
        k /= k.sum()
        padded = np.pad(dense, ((0, 0), (r, r)), mode="edge")
        dense = np.stack([np.convolve(row, k, mode="valid") for row in padded])
        pts = self.reference[None] + dense[..., None] * self.normals[None]
        return resample_rows(list(pts), len(self.reference))


def _style(theta_style: np.ndarray) -> DriveStyle:
    t = np.clip(theta_style, STYLE_LO, STYLE_HI)
    return DriveStyle(t[:, 0], t[:, 1], t[:, 2], t[:, 3])


@dataclass
class Result:
    time: float
    finished: bool
    line: np.ndarray
    style: dict
    reference_name: str
    history: list = field(default_factory=list)  # best time per generation
    trace: dict | None = None


def evaluate(world: World, cand: Candidate, theta: np.ndarray, max_time: float, record: bool = False):
    K = cand.n_knots
    lines = cand.lines(theta[:, :K])
    state, cost, trace = drive(world, lines, _style(theta[:, K:]), max_time=max_time, record=record)
    return lines, state, cost, trace


def cem(world: World, reference: np.ndarray, *, generations: int = 40, population: int = 96,
        elite_frac: float = 0.125, knot_spacing: float = 12.0, max_offset: float = 12.0,
        init_offset_std: float = 3.0, max_time: float = 90.0, seed: int = 0,
        log=None, name: str = "") -> Result:
    rng = np.random.default_rng(seed)
    cand = Candidate.build(reference, knot_spacing, max_offset)
    K = cand.n_knots
    mu = np.concatenate([np.zeros(K), STYLE_MEAN])
    sigma = np.concatenate([np.full(K, init_offset_std), STYLE_STD])
    n_elite = max(2, int(population * elite_frac))
    best_theta, best_cost = mu.copy(), np.inf
    history = []
    for gen in range(generations):
        theta = mu + sigma * rng.standard_normal((population, mu.size))
        theta[0] = mu
        theta[1] = best_theta if np.isfinite(best_cost) else mu
        theta[:, K:] = np.clip(theta[:, K:], STYLE_LO, STYLE_HI)
        _, _, cost, _ = evaluate(world, cand, theta, max_time)
        order = np.argsort(cost)
        if cost[order[0]] < best_cost:
            best_cost, best_theta = float(cost[order[0]]), theta[order[0]].copy()
        elite = theta[order[:n_elite]]
        mu = 0.7 * elite.mean(0) + 0.3 * mu
        sigma = 0.7 * elite.std(0) + 0.3 * sigma
        sigma = np.maximum(sigma, np.concatenate([np.full(K, 0.15), STYLE_STD * 0.05]))
        history.append(best_cost)
        if log:
            log(f"  [{name}] gen {gen + 1:3d}/{generations}  best {best_cost:7.3f}s  "
                f"gen-best {cost[order[0]]:7.3f}s  mean-offset-std {sigma[:K].mean():.2f}m")

    lines, state, cost, trace = evaluate(world, cand, best_theta[None], max_time, record=True)
    style = dict(zip(STYLE_NAMES, np.clip(best_theta[K:], STYLE_LO, STYLE_HI).round(4).tolist()))
    trace = {k: v[:, 0] for k, v in trace.items()}
    return Result(time=float(cost[0]), finished=bool(state.done[0]), line=lines[0], style=style,
                  reference_name=name, history=history, trace=trace)


def reference_lines(world: World) -> dict[str, np.ndarray]:
    refs = {"astar": astar(world), "road": world.map.road_centerline}
    try:
        refs["astar-wide"] = astar(world, clearance=6.0)
    except RuntimeError:
        pass
    return refs


def solve(world: World, *, generations: int = 40, population: int = 96, seed: int = 0, log=None,
          max_time: float = 90.0) -> tuple[Result, dict[str, Result]]:
    """Run CEM from each reference line and return (best, all results)."""
    results = {}
    for i, (name, ref) in enumerate(reference_lines(world).items()):
        results[name] = cem(world, ref, generations=generations, population=population,
                            seed=seed + i, log=log, name=name, max_time=max_time)
    best = min(results.values(), key=lambda r: r.time)
    return best, results
