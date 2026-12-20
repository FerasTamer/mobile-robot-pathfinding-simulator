"""Benchmark Pure Pursuit, Stanley and the Kanayama (Lyapunov) controller.

Runs five experiments on the headless tracking simulation and writes figures,
a CSV of every run and a Markdown summary to ``docs/tracking/``:

1. Nominal tracking of three reference paths at 0.4 m/s, including a smoothed
   A* plan on the simulator's 10 x 10 grid.
2. Speed sweep on the A* path (0.2 - 0.7 m/s), where wheel-speed saturation bites.
3. Recovery from an initial 0.5 m / 30 deg offset on a straight line.
4. Robustness to a first-order wheel-speed lag (tau = 0 - 0.3 s).
5. Sensitivity to localisation noise in the measured pose.

Usage (from the repository root):  python experiments/tracking_benchmark.py
"""

from __future__ import annotations

import csv
import logging
import math
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_sim.grid_map import GridMap  # noqa: E402
from robot_sim.kinematics import Pose, RobotParams  # noqa: E402
from robot_sim.pathfinding import astar  # noqa: E402
from robot_sim.tracking import (  # noqa: E402
    KanayamaController,
    PurePursuitController,
    ReferencePath,
    StanleyController,
    TrackingConfig,
    TrackingResult,
    TrackingSimulationConfig,
    figure_eight_path,
    lane_change_path,
    run_tracking,
    straight_path,
)
from robot_sim.tracking.planning import path_from_plan  # noqa: E402
from robot_sim.tracking.reference_path import chaikin_smooth  # noqa: E402

LOG = logging.getLogger("tracking_benchmark")
OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "tracking"
ROBOT = RobotParams(wheelbase=0.30, max_wheel_speed=0.80)
NOMINAL_SPEED = 0.4
SPEEDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)
LAGS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3)
NOISE_LEVELS = (0.0, 0.005, 0.01, 0.02, 0.03)  # position std (m); heading std = 2 rad/m * this
HEADING_NOISE_PER_METRE = 2.0
LYAPUNOV_PLOT_FLOOR = 1e-12
NOISE_SEEDS = range(5)

# The simulator's 10 x 10 grid (0.5 m cells) with a few walls, planned with A*.
MAZE = GridMap(
    cols=10,
    rows=10,
    cell_size=0.5,
    obstacles={(3, r) for r in range(0, 7)} | {(6, r) for r in range(3, 10)} | {(8, 2), (8, 3)},
)
MAZE_START, MAZE_GOAL = (1, 8), (8, 8)

# Categorical slots 1-3 of the validated reference palette (light surface), fixed order.
CONTROLLERS: dict[str, tuple[Callable, str]] = {
    "Pure Pursuit": (PurePursuitController, "#257de0"),
    "Stanley": (StanleyController, "#f47230"),
    "Kanayama (Lyapunov)": (KanayamaController, "#00b894"),
}
INK, INK_2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"

PATHS: dict[str, Callable[[], ReferencePath]] = {
    "A* plan (smoothed)": lambda: _maze_path(),
    "Lane change (1 m)": lambda: lane_change_path(length=8.0, offset=1.0),
    "Figure eight": lambda: figure_eight_path(size=1.5),
}


def _maze_path() -> ReferencePath:
    path = path_from_plan(MAZE, MAZE_START, MAZE_GOAL)
    if path is None:
        raise RuntimeError("benchmark maze has no path")
    return path


def _draw_maze(ax) -> None:
    size = MAZE.cell_size
    for col, row in MAZE.obstacles:
        x, y = MAZE.cell_center((col, row))
        ax.add_patch(plt.Rectangle((x - size / 2, y - size / 2), size, size, color="#d9d9d9", lw=0))
    ax.set_xlim(0, MAZE.width)
    ax.set_ylim(0, MAZE.height)


def max_feasible_curvature(speed: float, robot: RobotParams = ROBOT) -> float:
    """Largest |κ| the robot can follow at forward speed ``speed`` without saturating a wheel.

    Wheel speeds are v ± ωL/2 ≤ u_max, so |ω| ≤ 2(u_max − v)/L and |κ| = |ω|/v.
    """
    return 2 * (robot.max_wheel_speed - speed) / (robot.wheelbase * speed)


def smoothing_table(max_iterations: int = 5) -> list[dict]:
    """Length and peak curvature of the maze path after 0..max_iterations of Chaikin smoothing."""
    cells = astar(MAZE, MAZE_START, MAZE_GOAL)
    if cells is None:
        raise RuntimeError("benchmark maze has no path")
    centres = [MAZE.cell_center(c) for c in cells]
    raw_length = sum(math.dist(a, b) for a, b in zip(centres, centres[1:], strict=False))
    rows = [{"iterations": 0, "length": raw_length, "max_curvature": math.inf}]
    for k in range(1, max_iterations + 1):
        path = ReferencePath.from_polyline(chaikin_smooth(centres, k))
        samples = [i * path.length / 2000 for i in range(2001)]
        peak = max(abs(path.curvature_at(s)) for s in samples)
        rows.append({"iterations": k, "length": path.length, "max_curvature": peak})
    return rows


def experiment_smoothing() -> list[dict]:
    """Raw A* polyline vs Chaikin-smoothed paths, and their curvature against the robot's limit."""
    cells = astar(MAZE, MAZE_START, MAZE_GOAL)
    if cells is None:
        raise RuntimeError("benchmark maze has no path")
    centres = [MAZE.cell_center(c) for c in cells]
    limit = max_feasible_curvature(NOMINAL_SPEED)
    smoothed = {k: ReferencePath.from_polyline(chaikin_smooth(centres, k)) for k in (1, 3)}
    colours = {1: "#f47230", 3: "#257de0"}  # categorical slots 2 and 1

    fig, (ax_m, ax_k) = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw={"width_ratios": [1, 1.4]})
    _draw_maze(ax_m)
    ax_m.plot(
        *zip(*centres, strict=True),
        color=REF,
        lw=2,
        ls="--",
        marker="s",
        markersize=4,
        label="A* raw (κ = ∞ at corners)",
    )
    for k, path in smoothed.items():
        pts = [path.point_at(i * path.length / 400)[:2] for i in range(401)]
        label = f"Chaikin ×{k}" + (" (used)" if k == 3 else "")
        ax_m.plot(*zip(*pts, strict=True), color=colours[k], lw=2, label=label)
    ax_m.set_aspect("equal")
    ax_m.set(xlabel="x (m)", ylabel="y (m)")
    ax_m.set_title("A* plan before and after smoothing", loc="left")
    ax_m.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)

    for k, path in smoothed.items():
        s = [i * path.length / 2000 for i in range(2001)]
        ax_k.plot(s, [abs(path.curvature_at(v)) for v in s], color=colours[k], lw=1.6, label=f"Chaikin ×{k}")
    ax_k.axhline(
        limit,
        color=INK,
        lw=1.2,
        ls="--",
        label=f"wheel-limit curvature at {NOMINAL_SPEED} m/s ({limit:.1f} 1/m)",
    )
    ax_k.set(xlabel="arc length s (m)", ylabel="|κ| (1/m)")
    ax_k.set_title("Curvature the controller must follow", loc="left")
    ax_k.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8)
    _save(fig, "astar_smoothing.png")
    return smoothing_table()


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 140,
            "font.size": 10,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.titlecolor": INK,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
        }
    )


def _run(
    path: ReferencePath,
    name: str,
    speed: float,
    start: Pose | None = None,
    lag: float = 0.0,
    noise: float = 0.0,
    seed: int = 0,
) -> TrackingResult:
    controller_cls, _ = CONTROLLERS[name]
    if start is None:
        x, y, heading = path.point_at(0.0)
        start = Pose(x, y, heading)
    controller = controller_cls(path, TrackingConfig(reference_speed=speed))
    sim_config = TrackingSimulationConfig(
        max_time=90.0,
        actuator_time_constant=lag,
        position_noise_std=noise,
        heading_noise_std=HEADING_NOISE_PER_METRE * noise,
        seed=seed,
    )
    return run_tracking(path, controller, start, ROBOT, sim_config)


def _row(experiment: str, scenario: str, value: float, result: TrackingResult) -> dict:
    assert result.metrics is not None
    return {
        "experiment": experiment,
        "scenario": scenario,
        "parameter": value,
        "controller": result.controller,
        "reached_goal": result.reached_goal,
        **asdict(result.metrics),
    }


def experiment_nominal(rows: list[dict]) -> None:
    fig_paths, axes_paths = plt.subplots(1, 3, figsize=(13, 4.4))
    fig_err, axes_err = plt.subplots(3, 1, figsize=(10, 7.5), sharex=False)
    for (path_name, make_path), ax_p, ax_e in zip(PATHS.items(), axes_paths, axes_err, strict=True):
        path = make_path()
        if path_name.startswith("A*"):
            _draw_maze(ax_p)
        ax_p.plot(*zip(*path.points, strict=True), color=REF, lw=3, ls="--", label="Reference")
        for name, (_, color) in CONTROLLERS.items():
            result = _run(path, name, NOMINAL_SPEED)
            rows.append(_row("nominal", path_name, NOMINAL_SPEED, result))
            ax_p.plot(result.x, result.y, color=color, label=name)
            ax_e.plot(result.time, [100 * e for e in result.cross_track], color=color, label=name)
        ax_p.set_title(path_name)
        ax_p.set_aspect("equal", adjustable="box" if path_name.startswith("Lane") else "datalim")
        ax_p.set_xlabel("x (m)")
        ax_e.set_title(f"{path_name}: cross-track error at {NOMINAL_SPEED} m/s", loc="left")
        ax_e.set_ylabel("error (cm)")
        ax_e.axhline(0, color=INK_2, lw=0.8)
    axes_paths[0].set_ylabel("y (m)")
    axes_paths[0].legend(loc="upper left", fontsize=8)
    handles, labels = axes_err[0].get_legend_handles_labels()
    fig_err.legend(handles, labels, loc="upper right", fontsize=8, ncol=3)
    axes_err[-1].set_xlabel("time (s)")
    _save(fig_paths, "trajectories.png")
    _save(fig_err, "cross_track_nominal.png", top=0.96)


def _sweep(
    rows: list[dict],
    experiment: str,
    scenario: str,
    values,
    run_one,
    xlabel: str,
    title: str,
    filename: str,
) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, (_, color) in CONTROLLERS.items():
        rms = []
        for value in values:
            result = run_one(name, value)
            rows.append(_row(experiment, scenario, value, result))
            rms.append(100 * result.metrics.rms_cross_track)
        ax.plot(values, rms, color=color, marker="o", markersize=7, markeredgecolor="white", label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("RMS cross-track error (cm)")
    ax.set_title(title, loc="left")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8)
    _save(fig, filename)


def experiment_speed(rows: list[dict]) -> None:
    path = _maze_path()
    _sweep(
        rows,
        "speed_sweep",
        "A* plan (smoothed)",
        SPEEDS,
        lambda name, speed: _run(path, name, speed),
        "reference speed (m/s)",
        "A* plan: tracking error vs speed",
        "speed_sweep.png",
    )


def experiment_lag(rows: list[dict]) -> None:
    path = figure_eight_path(size=1.5)
    _sweep(
        rows,
        "actuator_lag",
        "Figure eight",
        LAGS,
        lambda name, lag: _run(path, name, NOMINAL_SPEED, lag=lag),
        "wheel-speed time constant τ (s)",
        f"Figure eight at {NOMINAL_SPEED} m/s: robustness to motor lag",
        "actuator_lag.png",
    )


def experiment_noise(rows: list[dict]) -> None:
    """Mean RMS error and control effort over several noise seeds (two panels, one axis each)."""
    path = figure_eight_path(size=1.5)
    fig, (ax_e, ax_u) = plt.subplots(1, 2, figsize=(12, 4.2))
    noise_cm = [100 * n for n in NOISE_LEVELS]
    for name, (_, color) in CONTROLLERS.items():
        rms, effort = [], []
        for noise in NOISE_LEVELS:
            runs = [_run(path, name, NOMINAL_SPEED, noise=noise, seed=seed) for seed in NOISE_SEEDS]
            for result in runs:
                rows.append(_row("pose_noise", "Figure eight", noise, result))
            rms.append(100 * sum(r.metrics.rms_cross_track for r in runs) / len(runs))
            effort.append(sum(r.metrics.control_effort for r in runs) / len(runs))
        style = {"color": color, "marker": "o", "markersize": 7, "markeredgecolor": "white", "label": name}
        ax_e.plot(noise_cm, rms, **style)
        ax_u.plot(noise_cm, effort, **style)
    xlabel = f"position noise σ (cm); heading σ = {HEADING_NOISE_PER_METRE:g} rad/m × position σ"
    ax_e.set(xlabel=xlabel, ylabel="RMS cross-track error (cm)", ylim=(0, None))
    ax_e.set_title(f"Figure eight: error vs pose noise ({len(NOISE_SEEDS)} seeds)", loc="left")
    ax_u.set(xlabel=xlabel, ylabel="control effort ∫ω² dt (rad²/s)", ylim=(0, None))
    ax_u.set_title("Control effort vs localisation noise", loc="left")
    ax_e.legend(fontsize=8)
    _save(fig, "pose_noise.png")


def experiment_recovery(rows: list[dict]) -> None:
    path = straight_path(length=8.0)
    start = Pose(0.0, 0.5, math.radians(30))
    fig, (ax_e, ax_v) = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, (_, color) in CONTROLLERS.items():
        result = _run(path, name, NOMINAL_SPEED, start=start)
        rows.append(_row("recovery", "Straight, 0.5 m / 30° offset", NOMINAL_SPEED, result))
        ax_e.plot(result.time, [100 * e for e in result.cross_track], color=color, label=name)
        if result.lyapunov:
            ax_v.semilogy(result.time[: len(result.lyapunov)], result.lyapunov, color=color, label=name)
    ax_e.axhspan(-5, 5, color=GRID, zorder=0, label="±5 cm settling band")
    ax_e.set_title("Recovery from a 0.5 m / 30° initial offset", loc="left")
    ax_e.set_xlabel("time (s)")
    ax_e.set_ylabel("cross-track error (cm)")
    ax_e.legend(fontsize=8)
    ax_v.set_title("Kanayama: Lyapunov function V(t)", loc="left")
    ax_v.set_xlabel("time (s)")
    ax_v.set_ylabel("V  (log scale)")
    # Below ~1e-12 the curve only shows floating-point round-off, not the dynamics.
    ax_v.set_ylim(LYAPUNOV_PLOT_FLOOR, None)
    _save(fig, "recovery.png")


def _save(fig, filename: str, top: float = 1.0) -> None:
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(OUT_DIR / filename, facecolor="white")
    plt.close(fig)
    LOG.info("wrote %s", OUT_DIR / filename)


def _fmt(value: float, scale: float = 1.0, digits: int = 1) -> str:
    return "—" if math.isinf(value) else f"{value * scale:.{digits}f}"


def write_outputs(rows: list[dict]) -> None:
    with open(OUT_DIR / "results.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Path-tracking benchmark results",
        "",
        "Generated by `experiments/tracking_benchmark.py`. Errors in mm, times in s, "
        "effort = ∫ω² dt (rad²/s). — = not reached / never settled.",
        "",
        "| Experiment | Scenario | Param | Controller | RMS e | Max e | Settling | Completion | Effort |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['experiment']} | {r['scenario']} | {r['parameter']} | {r['controller']} | "
            f"{_fmt(r['rms_cross_track'], 1000)} | {_fmt(r['max_cross_track'], 1000)} | "
            f"{_fmt(r['settling_time'])} | {_fmt(r['completion_time'])} | {_fmt(r['control_effort'], 1, 2)} |"
        )
    (OUT_DIR / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    LOG.info("wrote %s and results.csv", OUT_DIR / "results.md")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _style()
    rows: list[dict] = []
    experiment_nominal(rows)
    experiment_recovery(rows)
    experiment_speed(rows)
    experiment_lag(rows)
    experiment_noise(rows)
    for row in experiment_smoothing():
        LOG.info("chaikin %(iterations)d: length %(length).2f m, max |k| %(max_curvature).2f 1/m", row)
    write_outputs(rows)


if __name__ == "__main__":
    main()
