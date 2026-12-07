import numpy as np

from optimalcar.mapgen import generate
from optimalcar.physics import World
from optimalcar.optimize import cem
from optimalcar.planner import astar
from optimalcar import policy


def test_cem_improves_on_its_first_generation():
    w = World(generate(2))
    r = cem(w, astar(w), generations=8, population=24, seed=0)
    assert r.finished
    assert r.time <= r.history[0]
    assert r.history == sorted(r.history, reverse=True)  # best-so-far never gets worse
    assert r.time < r.history[0] - 0.5


def test_behaviour_clone_beats_an_untrained_network():
    w = World(generate(10_000))
    route = policy.Route(w)
    X, Y, expert = policy.collect_demonstrations(w, route, expert_generations=4, seed=0)
    assert X.shape[1] == policy.N_OBS and len(X) == len(Y)
    net = policy.behaviour_clone(X, Y, epochs=30)
    untrained = policy.MLP.init(np.random.default_rng(0))
    cost, _, _ = policy.rollout(w, route, np.stack([net.flat(), untrained.flat()]))
    assert cost[0] < cost[1] - 10, cost  # cloned driver gets much further / finishes
    assert np.isfinite(expert)


def test_mlp_roundtrip(tmp_path):
    net = policy.MLP.init(np.random.default_rng(0))
    path = tmp_path / "n.npz"
    net.save(str(path))
    assert np.array_equal(policy.MLP.load(str(path)).flat(), net.flat())
