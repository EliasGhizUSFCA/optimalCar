# optimalCar

A small top-down driving game (simulator only, no graphics loop) plus machine
learning that searches for the **fastest start-to-goal run** on a map.

The physics, maps and rules are all original to this repo. It is inspired by
"daily map" driving games, but it does not copy, scrape, or connect to any
real game. Automating a live game would usually break its terms. (Hoone's
terms, for example, forbid bots and scripts.)

## How it works

```
map (seeded) ──► A* over terrain ──► reference lines ──► CEM line search ──► fastest run
                                          │                                      ▲
                                          └─► neural driver: imitation ─► ES ────┘ (optional)
```

1. **Map** (`mapgen.py`): a 240×160 m grid with a winding road from start to
   goal, plus grass, sand, water and trees. A seed fully determines the map, so
   `--date 2026-12-07` gives everyone the same "daily" map.
2. **Physics** (`physics.py`): a deterministic, batched bicycle-style car.
   Each surface sets grip and a top speed. Cornering is limited by grip, so a
   car that goes in too fast understeers. Sideways slip decays with grip.
   Walls slide or bounce the car. One tick is 1/30 s. The goal crossing is
   interpolated within the tick.
3. **A\*** (`planner.py`): a time-weighted grid search. Each step costs
   `distance / surface top speed`, plus a penalty for passing close to walls.
   It gives a first guess that ignores acceleration and cornering.
4. **Line search (CEM)** (`optimize.py`, `follower.py`): a candidate is a
   smooth sideways offset of a reference line (one knot every 12 m) plus four
   driving-style parameters: lookahead, lookahead gain, cornering and braking
   aggressiveness. A path follower drives each candidate: pure-pursuit steering
   and a speed profile from curvature, grip and braking distance. Each
   generation, a population of 96 candidates is simulated in one numpy batch.
   The fastest 12.5% refit the sampling distribution (cross-entropy method).
   The search runs from three reference lines (A\*, wide-clearance A\*, the
   road) and keeps the best.
5. **Neural driver** (`policy.py`, optional): a 26→32→2 MLP. Its inputs are
   speed, slip, 7 obstacle rays, surface speeds, and the route over the next
   40 m. Its outputs are throttle and steering. Training has two steps:
   * **imitation**: clone the optimized follower's actions on 12 training
     maps, with steering noise so the data shows how to recover from mistakes;
   * **evolution strategies**: improve lap time directly (antithetic
     sampling, rank-shaped fitness, Adam), scoring each generation on 3 maps
     and keeping the best checkpoint.

   `solve --policy` fine-tunes the driver on the target map and keeps
   whichever run is faster.

Every result is checked by replaying the recorded throttle and steering
inputs open-loop through the physics. The replay must give the same time.

## Usage

```bash
pip install -r requirements.txt
```

Find the fastest run on today's map (about 45 s on one CPU core):

```bash
python -m optimalcar solve
```

Use a specific day or seed, and also try the trained neural driver:

```bash
python -m optimalcar solve --date 2026-12-07 --policy models/driver.npz --out out   # ~1.5 min
```

Train the neural driver again:

```bash
python -m optimalcar train-policy --maps 12 --generations 150 --out models/driver.npz
```

Draw a map and its A* route:

```bash
python -m optimalcar show --seed 7
```

`solve` writes `out/run.png` (the map with the run coloured by speed) and
`out/run.json`. The JSON holds the time, the per-tick `throttle`/`steer`
inputs, the driven path, and each search's learning curve. Use `-v` to print
every generation, and `--generations` / `--population` to trade time for
quality.

## Example: daily map 2026-12-07

| method | time |
| --- | --- |
| A\* route, default driving style | 25.72 s |
| road centre line, default driving style | 23.03 s |
| CEM from A\* | 21.22 s |
| CEM from wide A\* | 19.92 s |
| CEM from road | 19.48 s |
| **neural driver, fine-tuned with ES (best)** | **18.79 s** |

![fastest run on 2026-12-07](docs/2026-12-07.png)

The training maps did not include this one. The A\* shortcut across sand looks
shorter but is slower once acceleration and cornering count. The CEM line
stays on the road and cuts the inside of each hairpin. The neural driver
finds a better compromise: it jumps across the grass over the first hairpin
and takes the rest on the road.

The shipped `models/driver.npz` was trained in about 8 minutes. The cloned
network averaged 30.3 s over its 12 training maps, and ES brought that to
15.9 s, faster than the 17.5 s of the expert it imitated.

## Tests

```bash
python -m pytest -q
```

The tests cover deterministic maps, the physics, collision-free A\* routes,
batch versus single rollouts being identical, exact open-loop replay, CEM
improving on its first generation, and behaviour cloning beating an untrained
network.
