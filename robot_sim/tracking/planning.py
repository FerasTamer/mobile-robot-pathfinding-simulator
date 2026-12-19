"""Bridge from the grid planner (A*) to a smooth reference path for tracking."""

from __future__ import annotations

from collections.abc import Sequence

from robot_sim.grid_map import Cell, GridMap
from robot_sim.pathfinding import astar
from robot_sim.tracking.reference_path import ReferencePath, chaikin_smooth

DEFAULT_SMOOTHING_ITERATIONS = 3


def path_from_plan(
    grid: GridMap,
    start: Cell,
    goal: Cell,
    smoothing_iterations: int = DEFAULT_SMOOTHING_ITERATIONS,
) -> ReferencePath | None:
    """Plan with A* and turn the cell path into a smooth reference path.

    The cell centres form a polyline with 90-degree corners, which no
    differential-drive robot can follow at constant speed. Chaikin corner
    cutting rounds the corners while keeping the start and goal fixed.
    Returns ``None`` when A* finds no path.
    """
    cells = astar(grid, start, goal)
    return None if cells is None else path_from_cells(grid, cells, smoothing_iterations)


def path_from_cells(
    grid: GridMap,
    cells: Sequence[Cell],
    smoothing_iterations: int = DEFAULT_SMOOTHING_ITERATIONS,
) -> ReferencePath | None:
    """Smooth reference path through the centres of ``cells``; ``None`` if fewer than two."""
    if len(cells) < 2:
        return None
    centres = [grid.cell_center(cell) for cell in cells]
    return ReferencePath.from_polyline(chaikin_smooth(centres, smoothing_iterations))
