import math

import pytest

from robot_sim.kinematics import (
    Pose,
    RobotParams,
    WheelSpeeds,
    integrate_pose,
    normalize_angle,
    saturate_wheel_speeds,
    twist_from_wheel_speeds,
    wheel_speeds_from_twist,
)

WHEELBASE = 0.3


@pytest.mark.parametrize(
    ("angle", "expected"),
    [
        (0.0, 0.0),
        (math.pi / 2, math.pi / 2),
        (3 * math.pi / 2, -math.pi / 2),
        (-3 * math.pi / 2, math.pi / 2),
        (2 * math.pi + 0.1, 0.1),
        (-2 * math.pi - 0.1, -0.1),
    ],
)
def test_normalize_angle_wraps_into_minus_pi_pi(angle, expected):
    assert normalize_angle(angle) == pytest.approx(expected)
    assert -math.pi <= normalize_angle(angle) <= math.pi


def test_inverse_kinematics_uses_full_wheelbase():
    wheels = wheel_speeds_from_twist(v=0.5, omega=2.0, wheelbase=WHEELBASE)
    assert wheels.left == pytest.approx(0.5 - 2.0 * WHEELBASE / 2)
    assert wheels.right == pytest.approx(0.5 + 2.0 * WHEELBASE / 2)


@pytest.mark.parametrize(("v", "omega"), [(0.4, 0.0), (0.0, 1.5), (0.3, -2.2), (-0.2, 0.7)])
def test_forward_and_inverse_kinematics_round_trip(v, omega):
    wheels = wheel_speeds_from_twist(v, omega, WHEELBASE)
    assert twist_from_wheel_speeds(wheels, WHEELBASE) == pytest.approx((v, omega))


def test_equal_wheel_speeds_drive_straight():
    pose = integrate_pose(Pose(1.0, 2.0, math.pi / 2), WheelSpeeds(0.5, 0.5), WHEELBASE, dt=2.0)
    assert (pose.x, pose.y, pose.theta) == pytest.approx((1.0, 3.0, math.pi / 2))


def test_opposite_wheel_speeds_rotate_in_place():
    # omega = (0.15 - -0.15) / 0.3 = 1 rad/s, v = 0
    pose = integrate_pose(Pose(0.0, 0.0, 0.0), WheelSpeeds(-0.15, 0.15), WHEELBASE, dt=1.0)
    assert (pose.x, pose.y) == pytest.approx((0.0, 0.0))
    assert pose.theta == pytest.approx(1.0)


def test_faster_right_wheel_turns_left_counter_clockwise():
    pose = integrate_pose(Pose(0.0, 0.0, 0.0), WheelSpeeds(0.2, 0.4), WHEELBASE, dt=0.5)
    assert pose.theta > 0
    assert pose.y > 0


def test_constant_wheel_speeds_follow_exact_circle():
    v, omega = 0.3, 1.0  # radius 0.3 m
    wheels = wheel_speeds_from_twist(v, omega, WHEELBASE)
    pose = Pose(0.0, 0.0, 0.0)
    for _ in range(1000):
        pose = integrate_pose(pose, wheels, WHEELBASE, dt=0.001)
    # After 1 s on a circle centred at (0, 0.3) the robot is at angle 1 rad.
    assert pose.x == pytest.approx(0.3 * math.sin(1.0))
    assert pose.y == pytest.approx(0.3 - 0.3 * math.cos(1.0))
    assert pose.theta == pytest.approx(1.0)


def test_integration_is_independent_of_step_size():
    wheels = WheelSpeeds(0.25, 0.55)
    coarse = integrate_pose(Pose(0, 0, 0), wheels, WHEELBASE, dt=1.0)
    fine = Pose(0, 0, 0)
    for _ in range(100):
        fine = integrate_pose(fine, wheels, WHEELBASE, dt=0.01)
    assert (fine.x, fine.y, fine.theta) == pytest.approx((coarse.x, coarse.y, coarse.theta))


def test_saturation_preserves_curvature():
    wheels = WheelSpeeds(0.5, 1.6)
    saturated = saturate_wheel_speeds(wheels, max_speed=0.8)
    assert max(abs(saturated.left), abs(saturated.right)) == pytest.approx(0.8)
    assert saturated.right / saturated.left == pytest.approx(wheels.right / wheels.left)


def test_saturation_leaves_small_speeds_untouched():
    wheels = WheelSpeeds(0.1, -0.2)
    assert saturate_wheel_speeds(wheels, 0.8) == wheels


def test_negative_dt_is_rejected():
    with pytest.raises(ValueError):
        integrate_pose(Pose(0, 0, 0), WheelSpeeds(0, 0), WHEELBASE, dt=-0.1)


def test_invalid_robot_params_are_rejected():
    with pytest.raises(ValueError):
        RobotParams(wheelbase=0)
