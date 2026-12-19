"""Path-tracking controllers (Pure Pursuit, Stanley, Kanayama/Lyapunov) and their evaluation."""

from robot_sim.tracking.controllers import (
    KanayamaController,
    KanayamaGains,
    PurePursuitController,
    PurePursuitGains,
    StanleyController,
    StanleyGains,
    TrackingConfig,
)
from robot_sim.tracking.metrics import TrackingMetrics, compute_metrics, settling_time
from robot_sim.tracking.reference_path import (
    Projection,
    ReferencePath,
    chaikin_smooth,
    circle_path,
    figure_eight_path,
    lane_change_path,
    straight_path,
)
from robot_sim.tracking.simulate import TrackingResult, TrackingSimulationConfig, run_tracking

__all__ = [
    "KanayamaController",
    "KanayamaGains",
    "Projection",
    "PurePursuitController",
    "PurePursuitGains",
    "ReferencePath",
    "StanleyController",
    "StanleyGains",
    "TrackingConfig",
    "TrackingMetrics",
    "TrackingResult",
    "TrackingSimulationConfig",
    "chaikin_smooth",
    "circle_path",
    "compute_metrics",
    "figure_eight_path",
    "lane_change_path",
    "run_tracking",
    "settling_time",
    "straight_path",
]
