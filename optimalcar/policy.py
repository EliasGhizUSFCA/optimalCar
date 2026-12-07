"""A neural-network driver trained with evolution strategies (ES).

The network sees what a driver would: its speed and slide, distance to
obstacles along seven rays, how fast the surface under it and ahead of it is,
and where the planned route goes over the next 40 m. It outputs throttle and
steering. Training perturbs the weights, drives every perturbation through
the batched simulator, and moves the weights towards the faster runs
(OpenAI-style ES with antithetic sampling and rank-shaped fitness).

``train`` first clones an optimized path follower (imitation learning) and
then improves the network with ES over many random maps; ``finetune`` keeps
training it on a single map to squeeze out that map's fastest time.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import terrain as T
from .mapgen import generate
from .physics import DT, CarState, World, step
from .planner import astar, resample, smooth

RAY_ANGLES = np.deg2rad([-75, -40, -15, 0, 15, 40, 75])
RAY_RANGE = 30.0
ROUTE_AHEAD = np.array([4.0, 9.0, 16.0, 26.0, 40.0])
N_OBS = 3 + len(RAY_ANGLES) + 1 + 2 * len(ROUTE_AHEAD) + len(ROUTE_AHEAD)
HIDDEN = 32


@dataclass
class MLP:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @staticmethod
    def init(rng: np.random.Generator) -> "MLP":
        return MLP(rng.standard_normal((N_OBS, HIDDEN)) / np.sqrt(N_OBS), np.zeros(HIDDEN),
                   rng.standard_normal((HIDDEN, 2)) * 0.1 / np.sqrt(HIDDEN), np.zeros(2))

    def flat(self) -> np.ndarray:
        return np.concatenate([self.w1.ravel(), self.b1, self.w2.ravel(), self.b2])

    @staticmethod
    def unflat(theta: np.ndarray) -> "MLP":
        i = 0
        out = []
        for shape in [(N_OBS, HIDDEN), (HIDDEN,), (HIDDEN, 2), (2,)]:
            n = int(np.prod(shape))
            out.append(theta[..., i:i + n].reshape(theta.shape[:-1] + shape))
            i += n
        return MLP(*out)

    def save(self, path: str) -> None:
        np.savez(path, theta=self.flat())

    @staticmethod
    def load(path: str) -> "MLP":
        return MLP.unflat(np.load(path)["theta"])


def batched_forward(theta: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """theta (B, P) one network per car, obs (B, N_OBS) -> actions (B, 2) in [-1, 1]."""
    net = MLP.unflat(theta)
    h = np.tanh(np.einsum("bi,bih->bh", obs, net.w1) + net.b1)
    return np.tanh(np.einsum("bh,bho->bo", h, net.w2) + net.b2)


class Route:
    """The planned route, for looking up points ahead of a car."""

    def __init__(self, world: World):
        self.pts = smooth(resample(astar(world), 1.0), iterations=20)
        seg = np.hypot(*np.diff(self.pts, axis=0).T)
        self.s = np.concatenate([[0.0], np.cumsum(seg)])
        self.length = self.s[-1]

    def nearest(self, x: np.ndarray, y: np.ndarray, prev: np.ndarray) -> np.ndarray:
        window = np.clip(prev[:, None] + np.arange(-2, 30)[None, :], 0, len(self.pts) - 1)
        d2 = (self.pts[window, 0] - x[:, None]) ** 2 + (self.pts[window, 1] - y[:, None]) ** 2
        return window[np.arange(len(x)), np.argmin(d2, axis=1)]


def observe(world: World, route: Route, s: CarState, prog: np.ndarray) -> np.ndarray:
    B = len(s.x)
    c, sn = np.cos(s.heading), np.sin(s.heading)
    v_f = s.vx * c + s.vy * sn
    v_l = -s.vx * sn + s.vy * c
    feats = [v_f / 30.0, v_l / 10.0, np.full(B, 1.0)]
    # Ray casts against obstacles.
    steps = np.arange(1.0, RAY_RANGE + 1e-9, 1.0)
    ang = s.heading[:, None] + RAY_ANGLES[None, :]                     # (B, R)
    rx = s.x[:, None, None] + np.cos(ang)[..., None] * steps          # (B, R, S)
    ry = s.y[:, None, None] + np.sin(ang)[..., None] * steps
    hit = world.blocked_at(rx, ry)
    first = np.where(hit.any(-1), hit.argmax(-1), len(steps) - 1)
    feats += list((steps[first] / RAY_RANGE).T)
    # Surface speed under the car.
    feats.append(T.MAX_SPEED[world.terrain_at(s.x, s.y)] / 32.0)
    # Route ahead in the car's frame, and how fast the surface is there.
    idx = np.searchsorted(route.s, route.s[prog][:, None] + ROUTE_AHEAD[None, :])
    idx = np.minimum(idx, len(route.pts) - 1)
    px, py = route.pts[idx, 0] - s.x[:, None], route.pts[idx, 1] - s.y[:, None]
    lx = (px * c[:, None] + py * sn[:, None]) / 40.0
    ly = (-px * sn[:, None] + py * c[:, None]) / 40.0
    feats += list(lx.T) + list(ly.T)
    feats += list((T.MAX_SPEED[world.terrain_at(route.pts[idx, 0], route.pts[idx, 1])] / 32.0).T)
    return np.stack(feats, axis=1)


def rollout(world: World, route: Route, theta: np.ndarray, max_time: float = 60.0, record: bool = False):
    """Drive B networks; returns (cost (B,), state, trace)."""
    B = theta.shape[0]
    s = CarState.initial(world.map, B)
    prog = np.zeros(B, dtype=int)
    trace = {"x": [], "y": [], "speed": [], "throttle": [], "steer": []}
    for _ in range(int(np.ceil(max_time / DT))):
        if s.done.all():
            break
        prog = np.maximum(prog, route.nearest(s.x, s.y, prog))
        act = batched_forward(theta, observe(world, route, s, prog))
        if record:
            trace["x"].append(s.x.copy()); trace["y"].append(s.y.copy()); trace["speed"].append(s.speed)
            trace["throttle"].append(act[:, 0].copy()); trace["steer"].append(act[:, 1].copy())
        step(world, s, act[:, 0], act[:, 1])
    remaining = route.length - route.s[prog]
    cost = np.where(s.done, s.finish_time, max_time + remaining / 5.0)
    if record:
        trace = {k: np.array(v) for k, v in trace.items()}
    return cost, s, (trace if record else None)


def _ranks(x: np.ndarray) -> np.ndarray:
    r = np.empty(len(x))
    r[np.argsort(x)] = np.arange(len(x))
    return r / (len(x) - 1) - 0.5


def _mean_cost(worlds, theta, max_time):
    return float(np.mean([rollout(w, r, theta[None], max_time=max_time)[0][0] for w, r in worlds]))


def es(theta: np.ndarray, worlds: list[tuple[World, Route]], *, generations: int, pairs: int = 32,
       sigma: float = 0.02, lr: float = 0.01, maps_per_gen: int = 3, max_time: float = 60.0,
       validate_every: int = 10, seed: int = 0, log=None):
    """Evolution strategies with Adam, antithetic sampling and rank-shaped fitness.

    Each generation scores the population on ``maps_per_gen`` maps (averaging
    ranks), and every ``validate_every`` generations the current weights are
    checked on all maps; the best checkpoint is returned as
    (theta, mean_cost, history).
    """
    rng = np.random.default_rng(seed)
    m_t, v_t = np.zeros_like(theta), np.zeros_like(theta)
    best_theta, best_cost = theta.copy(), _mean_cost(worlds, theta, max_time)
    history = [best_cost]
    k = min(maps_per_gen, len(worlds))
    for gen in range(generations):
        eps = rng.standard_normal((pairs, theta.size))
        pop = np.concatenate([theta + sigma * eps, theta - sigma * eps])
        fit = np.zeros(2 * pairs)
        for wi in rng.choice(len(worlds), size=k, replace=False):
            world, route = worlds[wi]
            cost, _, _ = rollout(world, route, pop, max_time=max_time)
            fit -= _ranks(cost) / k  # lower time = higher fitness
        grad = (fit[:pairs] - fit[pairs:]) @ eps / (2 * pairs * sigma)
        m_t = 0.9 * m_t + 0.1 * grad
        v_t = 0.999 * v_t + 0.001 * grad * grad
        theta = theta + lr * (m_t / (1 - 0.9 ** (gen + 1))) / (np.sqrt(v_t / (1 - 0.999 ** (gen + 1))) + 1e-8)
        if (gen + 1) % validate_every == 0 or gen + 1 == generations:
            c = _mean_cost(worlds, theta, max_time)
            history.append(c)
            if c < best_cost:
                best_cost, best_theta = c, theta.copy()
            if log:
                log(f"  [es] gen {gen + 1:4d}/{generations}  mean time {c:7.3f}s  best {best_cost:7.3f}s")
    return best_theta, best_cost, history


def collect_demonstrations(world: World, route: Route, *, expert_generations: int = 12,
                           copies: int = 12, seed: int = 0):
    """Drive an optimized path follower (the "expert") and record (observation, action).

    Several copies drive at once with increasing steering noise, so the data
    also shows how the expert recovers when the car is off its line.
    """
    from .follower import drive
    from .optimize import STYLE_NAMES, _style, cem

    best = cem(world, route.pts, generations=expert_generations, population=32, seed=seed)
    lines = np.repeat(best.line[None], copies, axis=0)
    style = _style(np.tile([best.style[k] for k in STYLE_NAMES], (copies, 1)))
    noise = np.linspace(0.0, 0.35, copies)
    X, Y = [], []
    prog = np.zeros(copies, dtype=int)

    def on_tick(s, throttle, steer):
        nonlocal prog
        prog = np.maximum(prog, route.nearest(s.x, s.y, prog))
        keep = ~s.done
        X.append(observe(world, route, s, prog)[keep])
        Y.append(np.stack([throttle, steer], 1)[keep])

    drive(world, lines, style, max_time=60.0, on_tick=on_tick, steer_noise=noise, seed=seed)
    return np.concatenate(X), np.concatenate(Y), best.time


def behaviour_clone(X: np.ndarray, Y: np.ndarray, *, epochs: int = 60, batch: int = 512, lr: float = 3e-3,
                    seed: int = 0, log=None) -> MLP:
    """Supervised regression of the expert's actions (MSE on tanh outputs, Adam)."""
    rng = np.random.default_rng(seed)
    net = MLP.init(rng)
    params = [net.w1, net.b1, net.w2, net.b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    Y = np.clip(Y, -0.999, 0.999)
    for ep in range(epochs):
        order = rng.permutation(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            x, y = X[idx], Y[idx]
            h = np.tanh(x @ net.w1 + net.b1)
            out = np.tanh(h @ net.w2 + net.b2)
            err = out - y
            total += float((err ** 2).sum())
            d_out = 2 * err * (1 - out ** 2) / len(x)
            g_w2 = h.T @ d_out
            g_b2 = d_out.sum(0)
            d_h = (d_out @ net.w2.T) * (1 - h ** 2)
            g_w1 = x.T @ d_h
            g_b1 = d_h.sum(0)
            t += 1
            for p, g, mm, vv in zip(params, [g_w1, g_b1, g_w2, g_b2], m, v):
                mm *= 0.9; mm += 0.1 * g
                vv *= 0.999; vv += 0.001 * g * g
                p -= lr * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        if log and (ep + 1) % 10 == 0:
            log(f"  [clone] epoch {ep + 1:3d}/{epochs}  mse {total / len(X) / 2:.4f}")
    return net


def train(*, maps: int = 12, generations: int = 150, seed: int = 0, log=None) -> tuple[MLP, dict]:
    """Learn a general driver over ``maps`` random maps.

    1. imitation: clone an optimized path follower's actions on every map;
    2. evolution strategies: keep improving the cloned network's lap times
       directly, scored on a few random training maps per generation.
    """
    worlds, X, Y, expert_times = [], [], [], []
    for k in range(maps):
        w = World(generate(10_000 + seed * 1000 + k))
        r = Route(w)
        worlds.append((w, r))
        x, y, t = collect_demonstrations(w, r, seed=seed + k)
        X.append(x); Y.append(y); expert_times.append(t)
        if log:
            log(f"  [demo] map {w.map.seed}: expert {t:.2f}s, {len(x)} samples")
    net = behaviour_clone(np.concatenate(X), np.concatenate(Y), seed=seed, log=log)
    cloned = [float(rollout(w, r, net.flat()[None])[0][0]) for w, r in worlds]
    if log:
        log(f"  [clone] mean time on training maps {np.mean(cloned):.2f}s "
            f"(expert {np.mean(expert_times):.2f}s)")
    theta, _, hist = es(net.flat(), worlds, generations=generations, seed=seed, log=log)
    net = MLP.unflat(theta)
    final = [float(rollout(w, r, theta[None])[0][0]) for w, r in worlds]
    if log:
        log(f"  [es] mean time on training maps {np.mean(final):.2f}s")
    return net, {"expert": expert_times, "cloned": cloned, "es": final, "es_history": hist}


def finetune(net: MLP, world: World, *, generations: int = 100, seed: int = 0, log=None,
             max_time: float = 60.0):
    route = Route(world)
    theta, _, _ = es(net.flat(), [(world, route)], generations=generations, seed=seed,
                     validate_every=5, log=log, max_time=max_time)
    cost, state, trace = rollout(world, route, theta[None], max_time=max_time, record=True)
    return MLP.unflat(theta), float(cost[0]), bool(state.done[0]), {k: v[:, 0] for k, v in trace.items()}
