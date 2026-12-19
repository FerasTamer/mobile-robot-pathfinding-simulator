"""A* path planning on a 4-connected occupancy grid.

Every move between neighbouring cells costs 1 and the heuristic is the
Manhattan distance, which is admissible and consistent for 4-connected grids,
so the returned path is a shortest path.
"""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Sequence

from robot_sim.grid_map import Cell, GridMap


def manhattan_distance(a: Cell, b: Cell) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def _reconstruct_path(came_from: dict[Cell, Cell], goal: Cell) -> list[Cell]:
    """Walk the parent links back from ``goal`` and return start -> goal."""
    path = [goal]
    current = goal
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar(grid: GridMap, start: Cell, goal: Cell) -> list[Cell] | None:
    """Return the shortest path from ``start`` to ``goal`` (both inclusive).

    Returns ``None`` when the goal cannot be reached, or when start / goal are
    outside the grid or inside an obstacle.
    """
    if not (grid.is_free(start) and grid.is_free(goal)):
        return None

    tie_breaker = itertools.count()  # keeps heap ordering stable (FIFO on equal f)
    open_heap: list[tuple[int, int, Cell]] = [(manhattan_distance(start, goal), 0, start)]
    came_from: dict[Cell, Cell] = {}
    g_score: dict[Cell, int] = {start: 0}
    closed: set[Cell] = set()

    while open_heap:
        _, _, current = heapq.heappop(open_heap)
        if current == goal:
            return _reconstruct_path(came_from, goal)
        if current in closed:
            continue  # stale heap entry
        closed.add(current)

        for neighbour in grid.neighbours(current):
            tentative_g = g_score[current] + 1
            if tentative_g < g_score.get(neighbour, float("inf")):
                came_from[neighbour] = current
                g_score[neighbour] = tentative_g
                f_score = tentative_g + manhattan_distance(neighbour, goal)
                heapq.heappush(open_heap, (f_score, next(tie_breaker), neighbour))

    return None


def path_to_waypoints(grid: GridMap, path: Sequence[Cell]) -> list[tuple[float, float]]:
    """Convert a cell path into world-frame waypoints for the controller.

    The first cell is the robot's own start cell, so it is skipped: the robot
    should never be asked to drive to where it already is. The goal cell is the
    last element of ``path`` and therefore appears exactly once.
    """
    return [grid.cell_center(cell) for cell in path[1:]]
