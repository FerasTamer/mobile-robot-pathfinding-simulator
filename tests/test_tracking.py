import math

import pytest

from robot_sim.grid_map import GridMap
from robot_sim.kinematics import Pose, RobotParams
from robot_sim.tracking.controllers import (
    KanayamaController,
    PurePursuitController,
    StanleyController,
    TrackingConfig,
)
from robot_sim.tracking.metrics import settling_time
from robot_sim.tracking.planning import path_from_plan
from robot_sim.tracking.reference_path import (
    circle_path,
    figure_eight_path,
    lane_change_path,
    straight_path,
)
from robot_sim.tracking.simulate import TrackingSimulationConfig, run_tracking

ROBOT = RobotParams(wheelbase=0.3, max_wheel_speed=0.8)
CONTROLLERS = [PurePursuitController, StanleyController, KanayamaController]


@pytest.mark.parametrize("controller_cls", CONTROLLERS)
def test_on_path_robot_drives_forward_without_turning(controller_cls):
    path = straight_path(length=3.0)
    controller = controller_cls(path, TrackingConfig(reference_speed=0.4))
    v, omega = controller.command(Pose(0.0, 0.0, 0.0), time=0.0)
    assert v > 0
    assert omega == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("controller_cls", CONTROLLERS)
def test_robot_left_of_path_turns_right(controller_cls):
    path = straight_path(length=5.0)
    controller = controller_cls(path, TrackingConfig(reference_speed=0.4))
    controller.command(Pose(0.0, 0.0, 0.0), time=0.0)
    # At t = 1.25 s the Kanayama reference has moved to s = 0.5, level with the robot.
    _, omega = controller.command(Pose(0.5, 0.3, 0.0), time=1.25)
    assert omega < 0


@pytest.mark.parametrize("controller_cls", CONTROLLERS)
def test_converges_from_lateral_and_heading_offset(controller_cls):
    path = straight_path(length=6.0)
    result = run_tracking(
        path,
        controller_cls(path, TrackingConfig(reference_speed=0.4)),
        Pose(0.0, 0.4, math.radians(30)),
        ROBOT,
    )
    assert result.reached_goal
    assert abs(result.cross_track[-1]) < 0.02
    assert settling_time(result.time, result.cross_track, band=0.05) < 8.0


@pytest.mark.parametrize("controller_cls", CONTROLLERS)
def test_tracks_circle_with_small_error(controller_cls):
    path = circle_path(radius=1.5)
    start_x, start_y, start_heading = path.point_at(0.0)
    result = run_tracking(
        path,
        controller_cls(path, TrackingConfig(reference_speed=0.3)),
        Pose(start_x, start_y, start_heading),
        ROBOT,
    )
    assert result.reached_goal
    assert result.metrics.max_cross_track < 0.08


def test_kanayama_lyapunov_function_never_increases_without_saturation():
    # Use a robot with very high wheel limits so the control law is never saturated:
    # then V = (ex^2 + ey^2)/2 + (1 - cos e_theta)/k_y must be non-increasing.
    path = lane_change_path(length=8.0, offset=1.0)
    config = TrackingConfig(reference_speed=0.3, max_angular_speed=1e6)  # no yaw-rate clamp
    controller = KanayamaController(path, config)
    result = run_tracking(
        path,
        controller,
        Pose(0.0, -0.3, 0.4),
        RobotParams(wheelbase=0.3, max_wheel_speed=100.0),
        TrackingSimulationConfig(time_step=1 / 500),
    )
    values = result.lyapunov
    assert len(values) > 100
    # V must never increase while the robot is still converging. Once V is at the
    # ~1e-7 floor set by the piecewise-linear path (its heading jumps slightly at
    # every 2 cm vertex), tiny discretisation wiggles are allowed.
    noise_floor = 1e-4 * values[0]
    for before, after in zip(values, values[1:], strict=False):
        assert after <= before or (before < noise_floor and after < 2 * noise_floor)
    assert values[-1] < 1e-3 * values[0]


def test_actuator_lag_is_applied():
    path = straight_path(length=2.0)
    fast = run_tracking(path, PurePursuitController(path, TrackingConfig()), Pose(0, 0, 0), ROBOT)
    slow = run_tracking(
        path,
        PurePursuitController(path, TrackingConfig()),
        Pose(0, 0, 0),
        ROBOT,
        TrackingSimulationConfig(actuator_time_constant=0.3),
    )
    assert slow.speed[5] < fast.speed[5]


def test_simulation_stops_at_time_limit_when_goal_unreachable():
    path = straight_path(length=50.0)
    result = run_tracking(
        path,
        PurePursuitController(path, TrackingConfig()),
        Pose(0, 0, 0),
        ROBOT,
        TrackingSimulationConfig(max_time=2.0),
    )
    assert not result.reached_goal
    assert result.time[-1] == pytest.approx(2.0, abs=0.02)


def test_settling_time_definition():
    time = [0.0, 1.0, 2.0, 3.0, 4.0]
    error = [0.5, 0.01, 0.2, 0.01, 0.0]
    # Error leaves the band at t=2, so it only settles for good at t=3.
    assert settling_time(time, error, band=0.05) == 3.0
    assert settling_time(time, [0.5] * 5, band=0.05) == math.inf


def test_tracking_config_validation():
    with pytest.raises(ValueError):
        TrackingConfig(reference_speed=0.0)


def test_pose_noise_is_reproducible_and_changes_the_run():
    path = straight_path(length=3.0)

    def run(noise: float, seed: int):
        return run_tracking(
            path,
            StanleyController(path, TrackingConfig()),
            Pose(0, 0, 0),
            ROBOT,
            TrackingSimulationConfig(position_noise_std=noise, heading_noise_std=noise, seed=seed),
        )

    clean, noisy_a, noisy_b = run(0.0, 0), run(0.02, 7), run(0.02, 7)
    assert noisy_a.omega == noisy_b.omega
    assert noisy_a.metrics.control_effort > clean.metrics.control_effort


def test_simulation_config_rejects_negative_noise():
    with pytest.raises(ValueError):
        TrackingSimulationConfig(position_noise_std=-0.1)


def test_reference_path_from_astar_plan_starts_at_start_and_ends_at_goal():
    grid = GridMap(cols=6, rows=6, cell_size=0.5, obstacles={(2, 1), (2, 2), (2, 3)})
    path = path_from_plan(grid, (0, 2), (5, 2))
    assert path is not None
    assert path.point_at(0.0)[:2] == pytest.approx(grid.cell_center((0, 2)))
    assert path.point_at(path.length)[:2] == pytest.approx(grid.cell_center((5, 2)))
    blocked = GridMap(cols=3, rows=1, cell_size=0.5, obstacles={(1, 0)})
    assert path_from_plan(blocked, (0, 0), (2, 0)) is None


@pytest.mark.parametrize("controller_cls", CONTROLLERS)
def test_closed_path_starting_at_its_own_end_is_tracked_from_the_start(controller_cls):
    # The figure eight starts and ends at the crossing point, so the start pose is equally
    # close to s = 0, s = L/2 and s = L. Progress must still begin at the start of the path.
    path = figure_eight_path(size=1.5)
    controller = controller_cls(path, TrackingConfig())
    noisy_start = Pose(0.0047, -0.007, path.point_at(0.0)[2])  # projects onto s = L/2 globally
    controller.command(noisy_start, time=0.0)
    assert controller.progress < 0.1  # not s = L/2 (other branch) or s = L (end)
    result = run_tracking(
        path,
        controller_cls(path, TrackingConfig()),
        Pose(0.0, 0.0, path.point_at(0.0)[2]),
        ROBOT,
        TrackingSimulationConfig(position_noise_std=0.005, heading_noise_std=0.01, seed=0),
    )
    assert result.reached_goal
    assert result.metrics.rms_cross_track < 0.03


@pytest.mark.parametrize("controller_cls", [PurePursuitController, StanleyController])
def test_path_followers_do_not_stall_beside_the_goal(controller_cls):
    # The projection reaches the path end while the robot is still 0.3 m to the side.
    path = straight_path(length=0.5)
    result = run_tracking(
        path,
        controller_cls(path, TrackingConfig()),
        Pose(0.0, 0.3, math.radians(60)),
        ROBOT,
        TrackingSimulationConfig(max_time=20.0),
    )
    assert result.reached_goal


def test_stalled_run_ends_early_and_reports_failure():
    # Kanayama's reference stops at the end (v_r = 0), so the law can no longer remove
    # lateral error: a known limitation. The run must end early instead of idling.
    path = straight_path(length=0.3)
    result = run_tracking(
        path,
        KanayamaController(path, TrackingConfig()),
        Pose(0.0, 0.2, 0.0),
        ROBOT,
        TrackingSimulationConfig(max_time=60.0),
    )
    assert not result.reached_goal
    assert result.stalled
    assert result.time[-1] < 10.0
