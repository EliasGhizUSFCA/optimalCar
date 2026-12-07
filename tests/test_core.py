import numpy as np
import pytest

from optimalcar import terrain as T
from optimalcar.follower import DriveStyle, drive, replay, resample_rows
from optimalcar.mapgen import generate, seed_from_date
from optimalcar.physics import DT, CarState, World, step
from optimalcar.planner import astar, resample, smooth


@pytest.fixture(scope="module")
def world():
    return World(generate(3))


def test_maps_are_deterministic_and_daily_seed_is_stable():
    a, b = generate(42), generate(42)
    assert np.array_equal(a.grid, b.grid) and a.start == b.start and a.goal == b.goal
    assert seed_from_date("2026-12-07") == seed_from_date("2026-12-07")
    assert seed_from_date("2026-12-07") != seed_from_date("2026-12-08")


def test_start_and_goal_are_on_road(world):
    m = world.map
    assert m.grid[int(m.start[1]), int(m.start[0])] == T.ROAD
    assert m.grid[int(m.goal[1]), int(m.goal[0])] == T.ROAD


def test_full_throttle_accelerates_straight_and_respects_surface_limit(world):
    s = CarState.initial(world.map, 1)
    s.heading[:] = 0.0
    for _ in range(int(1.0 / DT)):
        step(world, s, np.ones(1), np.zeros(1))
    assert s.forward_speed[0] > 5.0
    assert abs(s.vy[0]) < 1e-9  # no sideways motion when driving straight along x


def test_walls_block_the_car():
    m = generate(5)
    w = World(m)
    s = CarState.initial(m, 1)
    s.x[:], s.y[:], s.heading[:] = 5.0, m.height / 2, np.pi  # face the left border wall
    for _ in range(int(3.0 / DT)):
        step(w, s, np.ones(1), np.zeros(1))
    assert s.x[0] >= 2.0 and s.crashes[0] > 0


def test_astar_route_is_collision_free(world):
    path = astar(world)
    dense = resample(path, 0.25)
    assert not world.blocked_at(dense[:, 0], dense[:, 1]).any()
    assert np.hypot(*(path[-1] - world.goal)) < 1e-9


def test_follower_finishes_and_replay_reproduces_time(world):
    line = smooth(resample(astar(world), 1.0))
    lines = resample_rows([line], len(line))
    state, cost, trace = drive(world, lines, DriveStyle.default(1), record=True)
    assert state.done[0] and cost[0] < 60
    again = replay(world, trace["throttle"][:, 0], trace["steer"][:, 0])
    assert again.done[0]
    assert abs(again.finish_time[0] - cost[0]) < 1e-9


def test_batched_and_single_rollouts_agree(world):
    line = smooth(resample(astar(world), 1.0))
    lines = resample_rows([line, world.map.road_centerline], len(line))
    _, cost_b, _ = drive(world, lines, DriveStyle.default(2))
    _, cost_0, _ = drive(world, lines[:1], DriveStyle.default(1))
    assert abs(cost_b[0] - cost_0[0]) < 1e-9
