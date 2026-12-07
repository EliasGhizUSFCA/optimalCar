"""Command line: ``python -m optimalcar {solve,train-policy,show}``."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time

import numpy as np

from .follower import replay
from .mapgen import generate, seed_from_date
from .physics import DT, World
from .planner import astar
from .render import draw


def _map_from_args(args) -> tuple:
    if args.seed is not None:
        seed, label = args.seed, f"seed {args.seed}"
    else:
        day = args.date or dt.date.today().isoformat()
        seed, label = seed_from_date(day), f"daily map {day}"
    return generate(seed), label


def _add_map_args(p: argparse.ArgumentParser) -> None:
    g = p.add_mutually_exclusive_group()
    g.add_argument("--seed", type=int, help="map seed")
    g.add_argument("--date", help="daily map for YYYY-MM-DD (default: today)")


def cmd_show(args) -> None:
    m, label = _map_from_args(args)
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "map.png")
    draw(m, path, {"A* route": astar(World(m))}, title=label)
    print(f"wrote {path}")


def cmd_solve(args) -> None:
    from .optimize import solve

    m, label = _map_from_args(args)
    world = World(m)
    log = print if args.verbose else None
    print(f"{label}: {m.width}x{m.height} m, start {np.round(m.start, 1)}, goal {np.round(m.goal, 1)}")

    t0 = time.time()
    best, results = solve(world, generations=args.generations, population=args.population,
                          seed=args.search_seed, log=log)
    print(f"line search (CEM) took {time.time() - t0:.1f}s")
    for name, r in results.items():
        first = r.history[0] if r.history else float("nan")
        print(f"  from {name:<11} first gen {first:7.3f}s -> {r.time:7.3f}s"
              f"{'' if r.finished else '  (did not finish)'}")

    candidates = [("line search from " + best.reference_name, best.time, best.finished, best.trace)]
    if args.policy:
        from .policy import MLP, finetune
        net = MLP.load(args.policy)
        t0 = time.time()
        net, p_time, p_done, p_trace = finetune(net, world, generations=args.policy_generations, log=log)
        print(f"neural driver fine-tuned in {time.time() - t0:.1f}s: {p_time:.3f}s"
              f"{'' if p_done else '  (did not finish)'}")
        candidates.append(("neural driver (ES)", p_time, p_done, p_trace))

    name, run_time, finished, trace = min(candidates, key=lambda c: c[1])
    # Verify: replay the recorded inputs open-loop; the physics is deterministic.
    check = replay(world, trace["throttle"], trace["steer"])
    replay_time = float(check.finish_time[0])
    print(f"\nfastest: {name}: {run_time:.3f}s ({'finished' if finished else 'DID NOT FINISH'})")
    print(f"open-loop replay of the {len(trace['throttle'])} recorded inputs: "
          f"{replay_time:.3f}s ({'matches' if abs(replay_time - run_time) < 1e-6 else 'MISMATCH'})")

    os.makedirs(args.out, exist_ok=True)
    png = os.path.join(args.out, "run.png")
    draw(m, png, {"A* route": astar(world), "road": m.road_centerline},
         (trace["x"], trace["y"], trace["speed"]), title=f"{label}: {run_time:.2f}s ({name})")
    out = {
        "map": {"seed": m.seed, "label": label, "width": m.width, "height": m.height},
        "method": name,
        "time_s": run_time,
        "finished": finished,
        "tick_s": DT,
        "inputs": {"throttle": np.round(trace["throttle"], 6).tolist(),
                   "steer": np.round(trace["steer"], 6).tolist()},
        "path": np.round(np.stack([trace["x"], trace["y"]], 1), 3).tolist(),
        "searches": {k: {"time_s": r.time, "finished": r.finished, "style": r.style,
                         "history": r.history} for k, r in results.items()},
    }
    js = os.path.join(args.out, "run.json")
    with open(js, "w") as f:
        json.dump(out, f)
    print(f"wrote {png} and {js}")


def cmd_train(args) -> None:
    from .policy import train

    t0 = time.time()
    net, info = train(maps=args.maps, generations=args.generations, seed=args.seed, log=print)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    net.save(args.out)
    print(f"trained in {time.time() - t0:.0f}s; mean time on training maps: expert "
          f"{np.mean(info['expert']):.2f}s, cloned {np.mean(info['cloned']):.2f}s, after ES {np.mean(info['es']):.2f}s")
    print(f"wrote {args.out}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="optimalcar", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("solve", help="find the fastest run on a map")
    _add_map_args(p)
    p.add_argument("--generations", type=int, default=40)
    p.add_argument("--population", type=int, default=96)
    p.add_argument("--search-seed", type=int, default=0)
    p.add_argument("--policy", help="also fine-tune this trained neural driver (.npz) and keep the faster run")
    p.add_argument("--policy-generations", type=int, default=60)
    p.add_argument("--out", default="out")
    p.add_argument("-v", "--verbose", action="store_true")
    p.set_defaults(func=cmd_solve)

    p = sub.add_parser("train-policy", help="train a general neural driver on random maps")
    p.add_argument("--maps", type=int, default=12)
    p.add_argument("--generations", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="models/driver.npz")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("show", help="render a map and its A* route")
    _add_map_args(p)
    p.add_argument("--out", default="out")
    p.set_defaults(func=cmd_show)

    args = ap.parse_args(argv)
    args.func(args)
