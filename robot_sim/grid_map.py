"""Occupancy-grid representation of the robot's environment.

Cells are addressed as ``(col, row)``: ``col`` grows to the right and ``row``
grows downwards, matching how the grid is drawn on screen. The world frame used
by the kinematics has ``y`` pointing up, so :meth:`GridMap.cell_center` performs
that conversion.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field

Cell = tuple[int, int]

# 4-connected neighbourhood (right, left, down, up), as in the original simulator.
_NEIGHBOUR_OFFSETS: tuple[Cell, ...] = ((1, 0), (-1, 0), (0, 1), (0, -1))


@dataclass
class GridMap:
    """A rectangular grid of free / obstacle cells.

    Attributes:
        cols: Number of columns.
        rows: Number of rows.
        cell_size: Edge length of one square cell in metres.
        obstacles: Set of cells that are blocked.
    """

    cols: int
    rows: int
    cell_size: float
    obstacles: set[Cell] = field(default_factory=set)

    def __post_init__(self) -> None:
        if self.cols <= 0 or self.rows <= 0:
            raise ValueError("grid dimensions must be positive")
        if self.cell_size <= 0:
            raise ValueError("cell_size must be positive")

    @property
    def width(self) -> float:
        return self.cols * self.cell_size

    @property
    def height(self) -> float:
        return self.rows * self.cell_size

    def in_bounds(self, cell: Cell) -> bool:
        col, row = cell
        return 0 <= col < self.cols and 0 <= row < self.rows

    def is_free(self, cell: Cell) -> bool:
        return self.in_bounds(cell) and cell not in self.obstacles

    def add_obstacle(self, cell: Cell) -> None:
        if self.in_bounds(cell):
            self.obstacles.add(cell)

    def remove_obstacle(self, cell: Cell) -> None:
        self.obstacles.discard(cell)

    def clear(self) -> None:
        self.obstacles.clear()

    def neighbours(self, cell: Cell) -> Iterator[Cell]:
        """Yield the free 4-connected neighbours of ``cell``."""
        col, row = cell
        for d_col, d_row in _NEIGHBOUR_OFFSETS:
            candidate = (col + d_col, row + d_row)
            if self.is_free(candidate):
                yield candidate

    def cell_center(self, cell: Cell) -> tuple[float, float]:
        """World coordinates (x right, y up) of the centre of ``cell``."""
        col, row = cell
        x = (col + 0.5) * self.cell_size
        y = (self.rows - row - 0.5) * self.cell_size
        return x, y

    def cell_at(self, x: float, y: float) -> Cell:
        """Cell that contains the world point ``(x, y)`` (may be out of bounds)."""
        col = int(x // self.cell_size)
        row = int((self.height - y) // self.cell_size)
        return col, row
