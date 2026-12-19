"""Time-stepped navigation simulation (no rendering, no Pygame dependency)."""

from __future__ import annotations

from collections.abc import Sequence

from robot_sim.controller import ControllerConfig, Point, WaypointFollower
from robot_sim.kinematics import Pose, RobotParams, WheelSpeeds, integrate_pose

# Fixed physics step. Rendering may run at any frame rate; the simulation always
# advances in increments of this size, so motion does not depend on the FPS.
DEFAULT_TIME_STEP = 1.0 / 120.0

# Upper bound on real time consumed per frame, so a long stall (e.g. dragging
# the window) does not trigger hundreds of catch-up steps.
MAX_FRAME_TIME = 0.25


class NavigationSimulation:
    """Moves a differential-drive robot along waypoints with a fixed time step."""

    def __init__(
        self,
        start_pose: Pose,
        waypoints: Sequence[Point],
        robot: RobotParams | None = None,
        controller: ControllerConfig | None = None,
        time_step: float = DEFAULT_TIME_STEP,
    ) -> None:
        if time_step <= 0:
            raise ValueError("time_step must be positive")
        self.robot = robot or RobotParams()
        self.follower = WaypointFollower(waypoints, self.robot, controller)
        self.time_step = time_step
        self.pose = start_pose
        self.wheels = WheelSpeeds(0.0, 0.0)
        self.elapsed = 0.0
        self._accumulator = 0.0

    @property
    def is_finished(self) -> bool:
        return self.follower.is_finished

    def step(self) -> None:
        """Advance the simulation by exactly one fixed time step."""
        self.wheels = self.follower.compute_command(self.pose)
        self.pose = integrate_pose(self.pose, self.wheels, self.robot.wheelbase, self.time_step)
        self.elapsed += self.time_step

    def advance(self, real_dt: float) -> int:
        """Consume ``real_dt`` seconds of wall-clock time in fixed-size steps.

        Leftover time smaller than one step is kept for the next call
        (fixed-timestep accumulator). Returns the number of steps taken.
        """
        self._accumulator += min(max(real_dt, 0.0), MAX_FRAME_TIME)
        steps = 0
        while self._accumulator >= self.time_step:
            if self.is_finished:
                self._accumulator = 0.0
                self.wheels = WheelSpeeds(0.0, 0.0)
                break
            self.step()
            self._accumulator -= self.time_step
            steps += 1
        return steps
