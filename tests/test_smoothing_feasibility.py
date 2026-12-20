"""Pins the README claim: 3 Chaikin iterations is the fewest that make the benchmark A* path
followable at the nominal speed without wheel saturation."""

import importlib.util
import math
from pathlib import Path

import pytest

from robot_sim.tracking.planning import DEFAULT_SMOOTHING_ITERATIONS

_SPEC = importlib.util.spec_from_file_location(
    "tracking_benchmark", Path(__file__).parents[1] / "experiments" / "tracking_benchmark.py"
)
benchmark = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(benchmark)


def test_feasible_curvature_formula():
    # u_max = 0.8 m/s, L = 0.3 m, v = 0.4 m/s -> 2 * 0.4 / (0.3 * 0.4)
    assert benchmark.max_feasible_curvature(0.4) == pytest.approx(20 / 3)


def test_feasible_curvature_shrinks_with_speed():
    assert benchmark.max_feasible_curvature(0.2) > benchmark.max_feasible_curvature(0.6)


def test_default_smoothing_is_the_fewest_feasible_iterations():
    limit = benchmark.max_feasible_curvature(benchmark.NOMINAL_SPEED)
    peaks = {row["iterations"]: row["max_curvature"] for row in benchmark.smoothing_table(4)}
    assert math.isinf(peaks[0])
    assert all(peaks[k] > limit for k in range(1, DEFAULT_SMOOTHING_ITERATIONS))
    assert peaks[DEFAULT_SMOOTHING_ITERATIONS] < limit


def test_smoothing_shortens_the_path_monotonically():
    lengths = [row["length"] for row in benchmark.smoothing_table(4)]
    assert lengths == sorted(lengths, reverse=True)
