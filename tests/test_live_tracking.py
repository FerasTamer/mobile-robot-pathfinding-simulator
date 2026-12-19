import pytest

from robot_sim.kinematics import Pose, RobotParams
from robot_sim.tracking.controllers import KanayamaController, PurePursuitController, TrackingConfig
from robot_sim.tracking.live import LiveTrackingSimulation
from robot_sim.tracking.reference_path import straight_path

ROBOT = RobotParams(wheelbase=0.3, max_wheel_speed=0.8)


def make_sim(controller_cls=PurePursuitController, length=1.0):
    path = straight_path(length=length)
    return LiveTrackingSimulation(path, controller_cls(path, TrackingConfig()), Pose(0.0, 0.1, 0.0), ROBOT)


def test_rejects_non_positive_time_step():
    path = straight_path(length=1.0)
    with pytest.raises(ValueError):
        LiveTrackingSimulation(path, PurePursuitController(path), Pose(0, 0, 0), ROBOT, time_step=0.0)


def test_initial_cross_track_error_is_measured():
    assert make_sim().cross_track == pytest.approx(0.1)


def test_advance_uses_fixed_steps_and_keeps_remainder():
    sim = make_sim()
    assert sim.advance(sim.time_step * 2.5) == 2
    assert sim.advance(sim.time_step * 0.6) == 1  # 0.5 left over + 0.6 = 1.1 steps
    assert sim.elapsed == pytest.approx(3 * sim.time_step)


def test_runs_to_goal_and_stops():
    sim = make_sim()
    for _ in range(60 * 20):
        sim.advance(1 / 60)
        if sim.is_finished:
            break
    assert sim.is_finished
    assert abs(sim.cross_track) < 0.02
    assert sim.advance(1.0) == 0
    assert (sim.wheels.left, sim.wheels.right) == (0.0, 0.0)


def test_exposes_reference_point_only_for_kanayama():
    assert make_sim(PurePursuitController).reference_point is None
    sim = make_sim(KanayamaController, length=3.0)
    sim.advance(0.5)
    x, y = sim.reference_point
    assert x > 0.0 and y == pytest.approx(0.0)


def test_stall_is_detected_and_ends_the_run():
    path = straight_path(length=0.3)
    sim = LiveTrackingSimulation(path, KanayamaController(path), Pose(0.0, 0.2, 0.0), ROBOT)
    for _ in range(60 * 20):
        sim.advance(1 / 60)
        if sim.is_finished:
            break
    assert sim.is_finished
    assert sim.stalled
    assert not sim.reached_goal


def test_reaching_the_goal_is_not_a_stall():
    sim = make_sim()
    while not sim.is_finished:
        sim.advance(1 / 60)
    assert sim.reached_goal and not sim.stalled
