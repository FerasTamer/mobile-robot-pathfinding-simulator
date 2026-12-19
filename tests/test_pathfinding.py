import itertools

import pytest

from robot_sim.grid_map import GridMap
from robot_sim.pathfinding import astar, manhattan_distance, path_to_waypoints


def make_grid(obstacles=()):
    return GridMap(cols=5, rows=5, cell_size=1.0, obstacles=set(obstacles))


def assert_valid_path(grid, path, start, goal):
    assert path[0] == start
    assert path[-1] == goal
    for a, b in itertools.pairwise(path):
        assert manhattan_distance(a, b) == 1
        assert grid.is_free(b)


def test_straight_path_on_empty_grid_is_shortest():
    grid = make_grid()
    path = astar(grid, (0, 0), (4, 0))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)]


def test_path_goes_around_a_wall():
    wall = [(2, 0), (2, 1), (2, 2), (2, 3)]
    grid = make_grid(wall)
    path = astar(grid, (0, 0), (4, 0))
    assert path is not None
    assert_valid_path(grid, path, (0, 0), (4, 0))
    assert len(path) - 1 == 12  # down to row 4, across, back up
    assert not set(path) & set(wall)


def test_returns_none_when_goal_is_enclosed():
    grid = make_grid([(3, 0), (3, 1), (4, 1)])
    assert astar(grid, (0, 0), (4, 0)) is None


def test_returns_none_for_blocked_or_out_of_bounds_endpoints():
    grid = make_grid([(1, 1)])
    assert astar(grid, (1, 1), (4, 4)) is None
    assert astar(grid, (0, 0), (9, 9)) is None


def test_start_equal_to_goal_returns_single_cell():
    assert astar(make_grid(), (2, 2), (2, 2)) == [(2, 2)]


def test_waypoints_skip_start_and_contain_goal_once():
    grid = make_grid()
    path = astar(grid, (0, 0), (2, 0))
    waypoints = path_to_waypoints(grid, path)
    assert waypoints == [grid.cell_center((1, 0)), grid.cell_center((2, 0))]
    assert waypoints.count(grid.cell_center((2, 0))) == 1
    assert grid.cell_center((0, 0)) not in waypoints


@pytest.mark.parametrize("cell", [(0, 0), (4, 4), (1, 3)])
def test_cell_center_and_cell_at_round_trip(cell):
    grid = GridMap(cols=5, rows=5, cell_size=0.5)
    assert grid.cell_at(*grid.cell_center(cell)) == cell


def test_world_frame_has_y_pointing_up():
    grid = GridMap(cols=5, rows=5, cell_size=1.0)
    top_row_y = grid.cell_center((0, 0))[1]
    bottom_row_y = grid.cell_center((0, 4))[1]
    assert top_row_y > bottom_row_y
