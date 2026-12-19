"""Real-time, fixed-time-step tracking simulation for the interactive front-end.

Same stepping rules as :class:`robot_sim.simulation.NavigationSimulation`
(fixed physics step, time accumulator), but driven by one of the path-tracking
controllers and reporting the cross-track error for on-screen telemetry.
"""

from __future__ import annotations

import math

from robot_sim.kinematics import (
    Pose,
    RobotParams,
    WheelSpeeds,
    integrate_pose,
    saturate_wheel_speeds,
    wheel_speeds_from_twist,
)
from robot_sim.simulation import DEFAULT_TIME_STEP, MAX_FRAME_TIME
from robot_sim.tracking.controllers import KanayamaController
from robot_sim.tracking.reference_path import ReferencePath
from robot_sim.tracking.simulate import STALL_SPEED, STALL_TIME, TrackingController

DEFAULT_GOAL_TOLERANCE = 0.05  # m


class LiveTrackingSimulation:
    """Moves a differential-drive robot along a reference path, one fixed step at a time."""

    def __init__(
        self,
        path: ReferencePath,
        controller: TrackingController,
        start_pose: Pose,
        robot: RobotParams | None = None,
        time_step: float = DEFAULT_TIME_STEP,
        goal_tolerance: float = DEFAULT_GOAL_TOLERANCE,
    ) -> None:
        if time_step <= 0 or goal_tolerance <= 0:
            raise ValueError("time_step and goal_tolerance must be positive")
        self.path = path
        self.controller = controller
        self.robot = robot or RobotParams()
        self.time_step = time_step
        self.goal_tolerance = goal_tolerance
        self.pose = start_pose
        self.wheels = WheelSpeeds(0.0, 0.0)
        self.elapsed = 0.0
        self._accumulator = 0.0
        self._finished = False
        self._reached_goal = False
        self._idle_time = 0.0
        self._projection = path.project(start_pose.x, start_pose.y, hint=0)
        self._end = path.point_at(path.length)[:2]

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def reached_goal(self) -> bool:
        return self._reached_goal

    @property
    def stalled(self) -> bool:
        """True when the run ended because the controller stopped short of the goal."""
        return self._finished and not self._reached_goal

    @property
    def cross_track(self) -> float:
        """Signed distance from the path (m), positive when the robot is left of it."""
        return self._projection.lateral_error

    @property
    def progress(self) -> float:
        """Arc length of the robot's projection onto the path (m)."""
        return self._projection.s

    @property
    def reference_point(self) -> tuple[float, float] | None:
        """Position of Kanayama's virtual reference robot, or None for other controllers."""
        if not isinstance(self.controller, KanayamaController):
            return None
        x, y, _ = self.path.point_at(self.controller.reference_s)
        return x, y

    def step(self) -> None:
        """Advance the simulation by exactly one fixed time step."""
        v, omega = self.controller.command(self.pose, self.elapsed)
        is_idle = abs(v) < STALL_SPEED and abs(omega) < STALL_SPEED
        self._idle_time = self._idle_time + self.time_step if is_idle else 0.0
        if self._idle_time >= STALL_TIME:
            self._finished = True
            self.wheels = WheelSpeeds(0.0, 0.0)
            return
        self.wheels = saturate_wheel_speeds(
            wheel_speeds_from_twist(v, omega, self.robot.wheelbase), self.robot.max_wheel_speed
        )
        self.pose = integrate_pose(self.pose, self.wheels, self.robot.wheelbase, self.time_step)
        self.elapsed += self.time_step
        self._projection = self.path.project(self.pose.x, self.pose.y, hint=self._projection.segment)
        near_end = self.path.length - self._projection.s <= self.goal_tolerance
        distance_to_end = math.hypot(self._end[0] - self.pose.x, self._end[1] - self.pose.y)
        if near_end and distance_to_end <= self.goal_tolerance:
            self._finished = self._reached_goal = True
            self.wheels = WheelSpeeds(0.0, 0.0)

    def advance(self, real_dt: float) -> int:
        """Consume ``real_dt`` seconds of wall-clock time in fixed steps; return the step count."""
        self._accumulator += min(max(real_dt, 0.0), MAX_FRAME_TIME)
        steps = 0
        while self._accumulator >= self.time_step and not self._finished:
            self.step()
            self._accumulator -= self.time_step
            steps += 1
        if self._finished:
            self._accumulator = 0.0
        return steps
