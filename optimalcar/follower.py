"""Batched path following: turn a candidate racing line into throttle and steering.

Each car in the batch follows its own polyline with pure-pursuit steering and
a speed profile built from the line's curvature, the grip of the surface
under it and a braking limit, so a line can be judged by actually driving it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import terrain as T
from .physics import DT, CarState, World, step


@dataclass
class DriveStyle:
    """Per-car driving parameters (each an array of shape (B,))."""
    lookahead: np.ndarray     # base lookahead distance (m)
    lookahead_gain: np.ndarray  # extra lookahead per m/s of speed (s)
    corner_scale: np.ndarray  # multiplier on the cornering grip assumed by the speed profile
    brake_scale: np.ndarray   # multiplier on the braking assumed by the speed profile

    @staticmethod
    def default(batch: int) -> "DriveStyle":
        return DriveStyle(np.full(batch, 4.0), np.full(batch, 0.35),
                          np.full(batch, 0.9), np.full(batch, 0.8))


def resample_rows(paths: list[np.ndarray], m: int) -> np.ndarray:
    """Resample each polyline to exactly ``m`` evenly spaced points -> (B, m, 2)."""
    out = np.empty((len(paths), m, 2))
    for i, p in enumerate(paths):
        seg = np.hypot(*np.diff(p, axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        t = np.linspace(0.0, s[-1], m)
        out[i, :, 0] = np.interp(t, s, p[:, 0])
        out[i, :, 1] = np.interp(t, s, p[:, 1])
    return out


def speed_profile(world: World, lines: np.ndarray, style: DriveStyle) -> np.ndarray:
    """Target speed at every point of every line -> (B, M)."""
    p = world.params
    B, M, _ = lines.shape
    ds = np.linalg.norm(lines[:, 1, :] - lines[:, 0, :], axis=1)  # (B,) uniform spacing
    # Curvature from a wide stencil (about 3 m either side) for robustness.
    k = np.clip((3.0 / np.maximum(ds, 1e-6)).astype(int), 1, max(M // 4, 1))
    idx = np.arange(M)[None, :]
    i0 = np.clip(idx - k[:, None], 0, M - 1)
    i2 = np.clip(idx + k[:, None], 0, M - 1)
    rows = np.arange(B)[:, None]
    a, b, c = lines[rows, i0], lines, lines[rows, i2]
    ab, bc, ac = b - a, c - b, c - a
    cross = np.abs(ab[..., 0] * bc[..., 1] - ab[..., 1] * bc[..., 0])
    denom = np.linalg.norm(ab, axis=-1) * np.linalg.norm(bc, axis=-1) * np.linalg.norm(ac, axis=-1)
    curv = 2.0 * cross / np.maximum(denom, 1e-9)

    ter = world.terrain_at(lines[..., 0], lines[..., 1])
    grip = T.GRIP[ter]
    vmax = np.maximum(T.MAX_SPEED[ter], 3.0)
    v_corner = np.sqrt(style.corner_scale[:, None] * p.lateral_accel * grip / np.maximum(curv, 1e-4))
    v = np.minimum(vmax, v_corner)
    # Backward pass: never plan to arrive faster than we can brake for what follows.
    decel = style.brake_scale[:, None] * p.brake_accel * (0.4 + 0.6 * grip)
    for i in range(M - 2, -1, -1):
        v[:, i] = np.minimum(v[:, i], np.sqrt(v[:, i + 1] ** 2 + 2.0 * decel[:, i] * ds))
    return v


def drive(world: World, lines: np.ndarray, style: DriveStyle, max_time: float = 90.0,
          record: bool = False, on_tick=None, steer_noise=0.0, seed: int = 0):
    """Drive every line; returns (state, cost, trace).

    cost is the finish time, or for cars that never finish ``max_time`` plus a
    penalty for the distance still left, so the optimizer gets a useful signal.
    trace (when ``record``) holds per-tick positions and controls of every car.
    ``on_tick(state, throttle, steer)`` is called before each step with the
    follower's commands (used to collect imitation-learning data);
    ``steer_noise`` (scalar or one level per car) perturbs the executed
    steering so that data also covers recovering from mistakes.
    """
    rng = np.random.default_rng(seed)
    p = world.params
    B, M, _ = lines.shape
    vprof = speed_profile(world, lines, style)
    seg = np.linalg.norm(lines[:, 1, :] - lines[:, 0, :], axis=1)
    total_len = seg * (M - 1)
    s = CarState.initial(world.map, B)
    prog = np.zeros(B, dtype=int)
    rows = np.arange(B)
    window = np.arange(0, 24)
    stuck_time = np.zeros(B)    # how long each car has been crawling while asking for throttle
    reverse_left = np.zeros(B)  # remaining time of a reverse-out manoeuvre
    trace = {"x": [], "y": [], "heading": [], "speed": [], "throttle": [], "steer": []}

    n_steps = int(np.ceil(max_time / DT))
    for _ in range(n_steps):
        if s.done.all():
            break
        # Progress along the line: nearest point in a window ahead of the last one.
        cand = np.clip(prog[:, None] + window[None, :], 0, M - 1)
        pts = lines[rows[:, None], cand]
        d2 = (pts[..., 0] - s.x[:, None]) ** 2 + (pts[..., 1] - s.y[:, None]) ** 2
        prog = np.maximum(prog, cand[rows, np.argmin(d2, axis=1)])

        v_f = s.forward_speed
        ld = style.lookahead + style.lookahead_gain * np.abs(v_f)
        tgt_i = np.minimum(prog + np.ceil(ld / np.maximum(seg, 1e-6)).astype(int), M - 1)
        tx, ty = lines[rows, tgt_i, 0], lines[rows, tgt_i, 1]
        dx, dy = tx - s.x, ty - s.y
        c, sn = np.cos(s.heading), np.sin(s.heading)
        lx = dx * c + dy * sn
        ly = -dx * sn + dy * c
        dist2 = np.maximum(lx * lx + ly * ly, 1e-6)
        curvature = 2.0 * ly / dist2
        steer = np.arctan(curvature * p.wheelbase) / p.max_steer
        steer = np.where(lx < 0, np.sign(ly), steer)  # target behind: full lock towards it

        preview = np.minimum(prog + np.ceil((2.0 + 0.15 * np.abs(v_f)) / np.maximum(seg, 1e-6)).astype(int), M - 1)
        v_target = np.minimum(vprof[rows, prog], vprof[rows, preview])
        throttle = np.clip(1.5 * (v_target - v_f), -1.0, 1.0)

        # Stuck against a wall: back out with opposite lock, then carry on.
        crawling = (np.abs(v_f) < 0.6) & (throttle > 0.5)
        stuck_time = np.where(crawling & (reverse_left <= 0), stuck_time + DT, 0.0)
        reverse_left = np.where(stuck_time > 0.4, 0.7, np.maximum(reverse_left - DT, 0.0))
        backing = reverse_left > 0
        throttle = np.where(backing, -1.0, throttle)
        steer = np.where(backing, -np.sign(steer + 1e-9), steer)

        steer = np.clip(steer, -1.0, 1.0)
        if on_tick is not None:
            on_tick(s, throttle, steer)
        if np.any(steer_noise):
            steer = np.clip(steer + steer_noise * rng.standard_normal(B), -1.0, 1.0)
        if record:
            trace["x"].append(s.x.copy()); trace["y"].append(s.y.copy())
            trace["heading"].append(s.heading.copy()); trace["speed"].append(s.speed)
            trace["throttle"].append(np.where(s.done, 0.0, throttle))
            trace["steer"].append(np.where(s.done, 0.0, steer))
        step(world, s, throttle, steer)

    remaining = np.maximum(total_len - prog * seg, 0.0) + np.hypot(s.x - world.goal[0], s.y - world.goal[1])
    cost = np.where(s.done, s.finish_time, max_time + remaining / 5.0)
    if record:
        trace = {k: np.array(v) for k, v in trace.items()}  # (T, B)
    return s, cost, (trace if record else None)


def replay(world: World, throttle: np.ndarray, steer: np.ndarray) -> CarState:
    """Re-run a recorded control sequence open-loop for a single car."""
    s = CarState.initial(world.map, 1)
    for a, b in zip(throttle, steer):
        if s.done[0]:
            break
        step(world, s, np.array([a]), np.array([b]))
    return s
