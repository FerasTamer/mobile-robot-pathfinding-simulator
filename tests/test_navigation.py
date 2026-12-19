import math

import pytest

from robot_sim.controller import ControllerConfig, WaypointFollower
from robot_sim.grid_map import GridMap
from robot_sim.kinematics import Pose, RobotParams
from robot_sim.pathfinding import astar, path_to_waypoints
from robot_sim.simulation import NavigationSimulation

ROBOT = RobotParams(wheelbase=0.3, max_wheel_speed=0.8)


def run_until_finished(sim, max_time=60.0):
    while not sim.is_finished and sim.elapsed < max_time:
        sim.step()
    return sim


def test_follower_rejects_empty_waypoint_list():
    with pytest.raises(ValueError):
        WaypointFollower([], ROBOT)


def test_follower_advances_within_tolerance_not_on_exact_match():
    config = ControllerConfig(waypoint_tolerance=0.1)
    follower = WaypointFollower([(1.0, 0.0), (2.0, 0.0)], ROBOT, config)
    follower.compute_command(Pose(0.95, 0.03, 0.0))  # 0.058 m away: inside tolerance
    assert follower.index == 1


def test_robot_turns_the_short_way_round():
    # Robot heading is ~177 deg, target bearing is ~-174 deg (= 186 deg).
    # Raw difference is -351 deg (clockwise); wrapped it is +9 deg (counter-clockwise).
    follower = WaypointFollower([(-1.0, -0.1)], ROBOT)
    wheels = follower.compute_command(Pose(0.0, 0.0, math.pi - 0.05))
    # Short CCW turn -> right wheel faster, and the robot still drives forward.
    assert wheels.right > wheels.left > 0


def test_target_behind_robot_turns_in_place():
    follower = WaypointFollower([(-1.0, 0.0)], ROBOT)
    wheels = follower.compute_command(Pose(0.0, 0.0, 0.0))
    assert wheels.left == pytest.approx(-wheels.right)


def test_wheel_commands_respect_speed_limit():
    follower = WaypointFollower([(3.0, 2.0)], ROBOT)
    wheels = follower.compute_command(Pose(0.0, 0.0, 0.3))
    assert max(abs(wheels.left), abs(wheels.right)) <= ROBOT.max_wheel_speed + 1e-12


def test_simulation_reaches_goal_and_visits_waypoints_in_order():
    grid = GridMap(10, 10, 0.5, obstacles={(4, r) for r in range(0, 8)})
    start, goal = (1, 1), (8, 1)
    path = astar(grid, start, goal)
    assert path is not None

    sim = NavigationSimulation(Pose(*grid.cell_center(start), 0.0), path_to_waypoints(grid, path), ROBOT)
    visited_indices = []
    while not sim.is_finished and sim.elapsed < 60.0:
        sim.step()
        visited_indices.append(sim.follower.index)
        # The robot's centre must never enter an obstacle cell.
        assert grid.is_free(grid.cell_at(sim.pose.x, sim.pose.y))

    assert sim.is_finished
    assert visited_indices == sorted(visited_indices)  # waypoints processed sequentially
    goal_x, goal_y = grid.cell_center(goal)
    assert math.hypot(sim.pose.x - goal_x, sim.pose.y - goal_y) <= ControllerConfig().goal_tolerance


def test_motion_is_independent_of_render_frame_rate():
    """Same simulated time at 30 FPS and 144 FPS must give the same pose."""

    def simulate(frame_dt):
        sim = NavigationSimulation(Pose(0.0, 0.0, 0.0), [(1.0, 1.0), (2.0, 0.0)], ROBOT)
        for _ in range(round(2.0 / frame_dt)):
            sim.advance(frame_dt)
        return sim

    slow, fast = simulate(1 / 30), simulate(1 / 144)
    assert abs(slow.elapsed - fast.elapsed) <= slow.time_step + 1e-9
    assert slow.pose.x == pytest.approx(fast.pose.x, abs=0.01)
    assert slow.pose.y == pytest.approx(fast.pose.y, abs=0.01)


def test_wheels_stop_after_arrival():
    sim = run_until_finished(NavigationSimulation(Pose(0, 0, 0), [(0.5, 0.0)], ROBOT))
    assert sim.is_finished
    sim.advance(0.5)
    assert (sim.wheels.left, sim.wheels.right) == (0.0, 0.0)
