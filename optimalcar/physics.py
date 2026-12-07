"""Batched, deterministic car physics.

Every function works on a batch of B cars at once (numpy arrays of shape (B,)),
so an optimizer can roll out a whole population in one pass. The model is a
simple bicycle-style car with tyre grip that depends on the surface under it:

* throttle in [-1, 1]: positive accelerates, negative brakes (then reverses);
* steer in [-1, 1]: front-wheel angle as a fraction of ``max_steer``;
* the car's heading turns at ``v * tan(steer) / wheelbase``, capped by the
  lateral grip available, so taking a corner too fast understeers;
* world velocity is kept across heading changes and its sideways part decays
  with grip, which gives a little drift on loose surfaces;
* each surface has a speed it lets the car hold; above it the car is dragged
  down smoothly (driving into sand at road speed costs time);
* walls stop the car and bounce it back.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import terrain as T
from .mapgen import Map

DT = 1.0 / 30.0  # simulation tick (s)


@dataclass(frozen=True)
class CarParams:
    engine_accel: float = 11.0   # m/s^2 at full throttle on full grip
    brake_accel: float = 22.0
    reverse_accel: float = 5.0
    max_reverse: float = 6.0
    max_steer: float = 0.55      # rad
    wheelbase: float = 2.6
    lateral_accel: float = 16.0  # m/s^2 of cornering grip on road
    air_drag: float = 0.004      # quadratic drag coefficient
    slip_decay: float = 9.0      # 1/s, how fast sideways velocity is scrubbed (x grip)
    overspeed_decay: float = 2.5  # 1/s, pull back towards a surface's max speed
    radius: float = 1.0          # collision radius (m)


@dataclass
class CarState:
    x: np.ndarray
    y: np.ndarray
    heading: np.ndarray
    vx: np.ndarray
    vy: np.ndarray
    t: np.ndarray          # elapsed time (s)
    done: np.ndarray       # reached goal
    finish_time: np.ndarray
    crashes: np.ndarray

    @staticmethod
    def initial(m: Map, batch: int) -> "CarState":
        z = np.zeros(batch)
        return CarState(
            x=np.full(batch, m.start[0]), y=np.full(batch, m.start[1]),
            heading=np.full(batch, m.start_heading), vx=z.copy(), vy=z.copy(),
            t=z.copy(), done=np.zeros(batch, bool), finish_time=np.full(batch, np.inf),
            crashes=np.zeros(batch, int),
        )

    def copy(self) -> "CarState":
        return CarState(**{k: v.copy() for k, v in self.__dict__.items()})

    @property
    def speed(self) -> np.ndarray:
        return np.hypot(self.vx, self.vy)

    @property
    def forward_speed(self) -> np.ndarray:
        return self.vx * np.cos(self.heading) + self.vy * np.sin(self.heading)


class World:
    """A map prepared for fast batched lookups."""

    def __init__(self, m: Map, params: CarParams = CarParams()):
        self.map = m
        self.params = params
        self.grid = m.grid
        self.blocked = m.solid_mask(inflate=params.radius)
        H, W = m.grid.shape
        self.H, self.W = H, W
        self.goal = np.array(m.goal)

    def cell(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cx = np.clip(x.astype(int), 0, self.W - 1)
        cy = np.clip(y.astype(int), 0, self.H - 1)
        return cy, cx

    def terrain_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        cy, cx = self.cell(x, y)
        return self.grid[cy, cx]

    def blocked_at(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        out_of_bounds = (x < 0) | (y < 0) | (x >= self.W) | (y >= self.H)
        cy, cx = self.cell(x, y)
        return self.blocked[cy, cx] | out_of_bounds


def step(world: World, s: CarState, throttle: np.ndarray, steer: np.ndarray) -> CarState:
    """Advance every car one tick in place. Finished cars are frozen."""
    p = world.params
    active = ~s.done
    throttle = np.clip(throttle, -1.0, 1.0)
    steer = np.clip(steer, -1.0, 1.0)

    ter = world.terrain_at(s.x, s.y)
    grip = T.GRIP[ter]
    vmax = T.MAX_SPEED[ter]
    rolling = T.ROLLING[ter]

    c, sn = np.cos(s.heading), np.sin(s.heading)
    v_f = s.vx * c + s.vy * sn
    v_l = -s.vx * sn + s.vy * c

    # Longitudinal: engine / brake / reverse, scaled by traction.
    traction = 0.4 + 0.6 * grip
    accel = np.where(
        throttle >= 0,
        throttle * p.engine_accel * traction,
        np.where(v_f > 0.3, throttle * p.brake_accel * traction, throttle * p.reverse_accel),
    )
    v_f = v_f + accel * DT
    v_f = np.maximum(v_f, -p.max_reverse)
    # Resistances.
    resist = (rolling + p.air_drag * v_f * v_f) * DT
    v_f = np.sign(v_f) * np.maximum(np.abs(v_f) - resist, 0.0)
    # Surface speed limit (smooth).
    over = np.abs(v_f) - vmax
    v_f = np.where(over > 0, np.sign(v_f) * (vmax + over * np.exp(-p.overspeed_decay * DT)), v_f)

    # Steering with grip-limited yaw rate.
    yaw = v_f * np.tan(steer * p.max_steer) / p.wheelbase
    yaw_cap = p.lateral_accel * grip / np.maximum(np.abs(v_f), 1.0)
    yaw = np.clip(yaw, -yaw_cap, yaw_cap)
    heading = s.heading + yaw * DT

    # Velocity in world frame, sideways slip scrubbed by grip.
    v_l = v_l * np.exp(-p.slip_decay * grip * DT)
    vx = v_f * c - v_l * sn
    vy = v_f * sn + v_l * c

    nx = s.x + vx * DT
    ny = s.y + vy * DT
    hit = world.blocked_at(nx, ny)
    # Collision: slide along the wall if one axis is free, losing most of the
    # speed into it; otherwise stop and bounce back.
    free_x = hit & ~world.blocked_at(nx, s.y)
    free_y = hit & ~world.blocked_at(s.x, ny) & ~free_x
    stuck = hit & ~free_x & ~free_y
    ny = np.where(free_x | stuck, s.y, ny)
    nx = np.where(free_y | stuck, s.x, nx)
    vx = np.where(free_x, 0.7 * vx, np.where(free_y | stuck, -0.25 * vx, vx))
    vy = np.where(free_y, 0.7 * vy, np.where(free_x | stuck, -0.25 * vy, vy))

    # Goal check with sub-tick interpolation of the crossing time.
    gx, gy = world.goal
    d_new = np.hypot(nx - gx, ny - gy)
    reached = active & (d_new <= world.map.goal_radius)
    d_old = np.hypot(s.x - gx, s.y - gy)
    frac = np.clip((d_old - world.map.goal_radius) / np.maximum(d_old - d_new, 1e-9), 0.0, 1.0)

    s.x = np.where(active, nx, s.x)
    s.y = np.where(active, ny, s.y)
    s.heading = np.where(active, heading, s.heading)
    s.vx = np.where(active, vx, 0.0)
    s.vy = np.where(active, vy, 0.0)
    s.crashes = s.crashes + (active & hit)
    s.finish_time = np.where(reached, s.t + frac * DT, s.finish_time)
    s.t = np.where(active, s.t + DT, s.t)
    s.done = s.done | reached
    return s
