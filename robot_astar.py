"""Interactive Pygame front-end for the mobile robot pathfinding simulator.

Draw obstacles on a grid, place a start and a goal cell, plan a path with A*
and watch a differential-drive robot follow it.

Controls
--------
Left click          place start, then goal, then obstacles (drag to paint obstacles)
Right click         erase a cell (drag to erase obstacles)
SPACE               plan a path with A*
S                   start / pause the robot
R                   reset the robot to the start (keeps the map and path)
C                   clear everything
ESC                 quit
"""

from __future__ import annotations

import logging
import math
from enum import Enum, auto
from pathlib import Path

import pygame

from robot_sim import (
    Cell,
    ControllerConfig,
    GridMap,
    NavigationSimulation,
    Pose,
    RobotParams,
    astar,
    path_to_waypoints,
    twist_from_wheel_speeds,
)

LOGGER = logging.getLogger(__name__)

# --- Layout -------------------------------------------------------------------
ARENA_PX = 700  # square drawing area for the grid
STATUS_BAR_PX = 72  # text panel under the grid
WINDOW_SIZE = (ARENA_PX, ARENA_PX + STATUS_BAR_PX)
FPS = 60  # render rate only; physics uses a fixed time step

# --- Environment / robot (SI units) -------------------------------------------
GRID_CELLS = 10
CELL_SIZE_M = 0.5  # 10 x 10 cells -> 5 m x 5 m arena
PIXELS_PER_METRE = ARENA_PX / (GRID_CELLS * CELL_SIZE_M)
ROBOT_PARAMS = RobotParams(wheelbase=0.30, max_wheel_speed=0.80)
CONTROLLER_CONFIG = ControllerConfig()
ROBOT_DRAW_SIZE_M = 0.36
TRAIL_MAX_POINTS = 2000

ASSET_DIR = Path(__file__).resolve().parent / "assets"
ROBOT_IMAGE_PATH = ASSET_DIR / "robot.png"

# --- Colours (kept from the original simulator) --------------------------------
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREY = (128, 128, 128)
PURPLE = (128, 0, 128)
ORANGE = (255, 165, 0)
TURQUOISE = (64, 224, 208)
BLUE = (30, 90, 220)
DARK_GREY = (40, 40, 40)
LIGHT_PURPLE = (200, 160, 220)
PANEL_BG = (235, 235, 240)
ERROR_RED = (190, 30, 30)


class SimState(Enum):
    EDITING = auto()  # map is being edited, no valid plan
    READY = auto()  # path planned, robot waiting at start
    RUNNING = auto()
    PAUSED = auto()
    ARRIVED = auto()


def world_to_screen(x: float, y: float) -> tuple[int, int]:
    """Convert world metres (y up) to screen pixels (y down)."""
    return round(x * PIXELS_PER_METRE), round(ARENA_PX - y * PIXELS_PER_METRE)


def screen_to_cell(pos: tuple[int, int]) -> Cell | None:
    """Return the grid cell under a mouse position, or None outside the arena."""
    px, py = pos
    if not (0 <= px < ARENA_PX and 0 <= py < ARENA_PX):
        return None
    cell_px = ARENA_PX / GRID_CELLS
    return int(px // cell_px), int(py // cell_px)


def load_robot_image(path: Path, size_px: int) -> pygame.Surface | None:
    """Load and scale the robot sprite; return None so a fallback can be drawn."""
    try:
        image = pygame.image.load(str(path))
    except (FileNotFoundError, pygame.error) as exc:
        LOGGER.warning("Robot image not available (%s); using vector fallback.", exc)
        return None
    return pygame.transform.smoothscale(image, (size_px, size_px))


class SimulatorApp:
    """Owns the editor state, the planner output and the running simulation."""

    def __init__(self, robot_image: pygame.Surface | None = None) -> None:
        self.grid = GridMap(GRID_CELLS, GRID_CELLS, CELL_SIZE_M)
        self.robot_image = robot_image
        self.start: Cell | None = None
        self.goal: Cell | None = None
        self.path: list[Cell] | None = None
        self.simulation: NavigationSimulation | None = None
        self.trail: list[tuple[float, float]] = []
        self.state = SimState.EDITING
        self.message = "Left click: place START, then GOAL, then obstacles."
        self.message_is_error = False
        self._drag_mode: str | None = None  # "paint" | "erase" | None
        self._last_drag_cell: Cell | None = None

    # ------------------------------------------------------------------ messages
    def _info(self, text: str) -> None:
        self.message, self.message_is_error = text, False

    def _error(self, text: str) -> None:
        self.message, self.message_is_error = text, True

    # ------------------------------------------------------------------ editing
    @property
    def is_editable(self) -> bool:
        return self.state in (SimState.EDITING, SimState.READY, SimState.ARRIVED)

    def _invalidate_plan(self) -> None:
        self.path = None
        self.simulation = None
        self.trail = []
        self.state = SimState.EDITING

    def left_click(self, cell: Cell) -> None:
        """Place start, then goal, then obstacles. Starts a paint drag on obstacles."""
        if cell == self.start or cell == self.goal:
            return
        if self.start is None:
            self.grid.remove_obstacle(cell)
            self.start = cell
            self._info("Start placed. Now place the GOAL.")
        elif self.goal is None:
            self.grid.remove_obstacle(cell)
            self.goal = cell
            self._info("Goal placed. Draw obstacles, then press SPACE to plan.")
        else:
            self.grid.add_obstacle(cell)
            self._drag_mode = "paint"
        self._last_drag_cell = cell
        self._invalidate_plan()

    def right_click(self, cell: Cell) -> None:
        """Erase whatever occupies the cell. Starts an erase drag."""
        changed = True
        if cell == self.start:
            self.start = None
            self._info("Start removed. Left click to place a new START.")
        elif cell == self.goal:
            self.goal = None
            self._info("Goal removed. Left click to place a new GOAL.")
        elif cell in self.grid.obstacles:
            self.grid.remove_obstacle(cell)
        else:
            changed = False  # empty cell: keep the current plan
        self._drag_mode = "erase"
        self._last_drag_cell = cell
        if changed:
            self._invalidate_plan()

    def drag_to(self, cell: Cell) -> None:
        """Continue a paint / erase drag; acts once per newly entered cell."""
        if self._drag_mode is None or cell == self._last_drag_cell or not self.is_editable:
            return
        self._last_drag_cell = cell
        if cell in (self.start, self.goal):
            return
        if self._drag_mode == "paint" and cell not in self.grid.obstacles:
            self.grid.add_obstacle(cell)
        elif self._drag_mode == "erase" and cell in self.grid.obstacles:
            self.grid.remove_obstacle(cell)
        else:
            return  # nothing changed: keep the current plan
        self._invalidate_plan()

    def end_drag(self) -> None:
        self._drag_mode = None
        self._last_drag_cell = None

    # ------------------------------------------------------------------ planning
    def plan(self) -> None:
        """Run A* and, on success, place the robot at the start cell."""
        if self.start is None or self.goal is None:
            self._error("Place both a START and a GOAL before planning.")
            return
        path = astar(self.grid, self.start, self.goal)
        if path is None:
            self._invalidate_plan()
            self._error("No path found: the goal is blocked by obstacles. Edit the map.")
            return
        self.path = path
        self._reset_robot()
        self._info(f"Path found: {len(path) - 1} moves. Press S to start the robot.")

    def _reset_robot(self) -> None:
        assert self.path is not None and self.start is not None
        start_x, start_y = self.grid.cell_center(self.start)
        self.simulation = NavigationSimulation(
            start_pose=Pose(start_x, start_y, 0.0),
            waypoints=path_to_waypoints(self.grid, self.path),
            robot=ROBOT_PARAMS,
            controller=CONTROLLER_CONFIG,
        )
        self.trail = [(start_x, start_y)]
        self.state = SimState.READY

    def reset_robot(self) -> None:
        if self.path is None:
            self._error("Nothing to reset: plan a path first (SPACE).")
            return
        self._reset_robot()
        self._info("Robot reset to start. Press S to run.")

    def clear(self) -> None:
        self.grid.clear()
        self.start = None
        self.goal = None
        self._invalidate_plan()
        self._info("Cleared. Left click: place START, then GOAL, then obstacles.")

    def toggle_run(self) -> None:
        if self.state in (SimState.READY, SimState.PAUSED):
            self.state = SimState.RUNNING
            self._info("Running. S: pause  R: reset")
        elif self.state == SimState.RUNNING:
            self.state = SimState.PAUSED
            self._info("Paused. S: resume  R: reset")
        elif self.state == SimState.ARRIVED:
            self._info("Goal already reached. Press R to replay or edit the map.")
        else:
            self._error("Plan a path first: press SPACE.")

    # ------------------------------------------------------------------ events
    def handle_event(self, event: pygame.event.Event) -> bool:
        """Process one Pygame event. Returns False when the app should quit."""
        if event.type == pygame.QUIT:
            return False
        if event.type == pygame.KEYDOWN:
            return self._handle_key(event.key)
        if event.type == pygame.MOUSEBUTTONUP:
            self.end_drag()
        elif event.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEMOTION):
            self._handle_mouse(event)
        return True

    def _handle_key(self, key: int) -> bool:
        if key == pygame.K_ESCAPE:
            return False
        if key == pygame.K_SPACE:
            if self.is_editable:
                self.plan()
            else:
                self._error("Reset (R) or clear (C) before re-planning.")
        elif key == pygame.K_s:
            self.toggle_run()
        elif key == pygame.K_r:
            self.reset_robot()
        elif key == pygame.K_c:
            self.clear()
        return True

    def _handle_mouse(self, event: pygame.event.Event) -> None:
        cell = screen_to_cell(event.pos)
        if cell is None:
            return
        if event.type == pygame.MOUSEMOTION:
            self.drag_to(cell)
            return
        if event.button not in (1, 3):
            return  # ignore wheel / middle button
        if not self.is_editable:
            self._error("Robot is running or paused: press R (reset) or C (clear) before editing.")
            return
        if event.button == 1:
            self.left_click(cell)
        else:
            self.right_click(cell)

    # ------------------------------------------------------------------ update
    def update(self, real_dt: float) -> None:
        if self.state != SimState.RUNNING or self.simulation is None:
            return
        if self.simulation.advance(real_dt) > 0:
            self.trail.append((self.simulation.pose.x, self.simulation.pose.y))
            del self.trail[:-TRAIL_MAX_POINTS]
        if self.simulation.is_finished:
            self.state = SimState.ARRIVED
            self._info(f"Goal reached in {self.simulation.elapsed:.2f} s (simulated).")

    # ------------------------------------------------------------------ drawing
    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        screen.fill(WHITE)
        self._draw_cells(screen)
        self._draw_grid_lines(screen)
        self._draw_path_and_trail(screen)
        if self.simulation is not None:
            self._draw_robot(screen, self.simulation.pose)
        self._draw_status(screen, font)

    def _cell_rect(self, cell: Cell) -> pygame.Rect:
        cell_px = ARENA_PX / GRID_CELLS
        col, row = cell
        return pygame.Rect(round(col * cell_px), round(row * cell_px), math.ceil(cell_px), math.ceil(cell_px))

    def _draw_cells(self, screen: pygame.Surface) -> None:
        for cell in self.path or []:
            pygame.draw.rect(screen, LIGHT_PURPLE, self._cell_rect(cell))
        for cell in self.grid.obstacles:
            pygame.draw.rect(screen, BLACK, self._cell_rect(cell))
        if self.start is not None:
            pygame.draw.rect(screen, ORANGE, self._cell_rect(self.start))
        if self.goal is not None:
            pygame.draw.rect(screen, TURQUOISE, self._cell_rect(self.goal))

    def _draw_grid_lines(self, screen: pygame.Surface) -> None:
        cell_px = ARENA_PX / GRID_CELLS
        for i in range(GRID_CELLS + 1):
            offset = round(i * cell_px)
            pygame.draw.line(screen, GREY, (0, offset), (ARENA_PX, offset))
            pygame.draw.line(screen, GREY, (offset, 0), (offset, ARENA_PX))

    def _draw_path_and_trail(self, screen: pygame.Surface) -> None:
        if self.path and len(self.path) > 1:
            points = [world_to_screen(*self.grid.cell_center(c)) for c in self.path]
            pygame.draw.lines(screen, PURPLE, False, points, 3)
        if len(self.trail) > 1:
            pygame.draw.lines(screen, BLUE, False, [world_to_screen(*p) for p in self.trail], 2)

    def _draw_robot(self, screen: pygame.Surface, pose: Pose) -> None:
        center = world_to_screen(pose.x, pose.y)
        if self.robot_image is not None:
            # Sprite faces +x; pygame rotates counter-clockwise, as does theta (y up).
            rotated = pygame.transform.rotate(self.robot_image, math.degrees(pose.theta))
            screen.blit(rotated, rotated.get_rect(center=center))
            return
        self._draw_fallback_robot(screen, pose, center)

    def _draw_fallback_robot(self, screen: pygame.Surface, pose: Pose, center: tuple[int, int]) -> None:
        """Vector drawing used when the sprite is missing: body, wheels and heading."""
        radius = round(ROBOT_DRAW_SIZE_M / 2 * PIXELS_PER_METRE)
        pygame.draw.circle(screen, BLUE, center, radius)
        cos_t, sin_t = math.cos(pose.theta), math.sin(pose.theta)
        half_l, wheel_half = ROBOT_PARAMS.wheelbase / 2, 0.06
        for side in (-1, 1):  # right (-1) and left (+1) wheel, on the axle
            wx, wy = pose.x - side * half_l * sin_t, pose.y + side * half_l * cos_t
            a = world_to_screen(wx - wheel_half * cos_t, wy - wheel_half * sin_t)
            b = world_to_screen(wx + wheel_half * cos_t, wy + wheel_half * sin_t)
            pygame.draw.line(screen, DARK_GREY, a, b, 8)
        nose = world_to_screen(pose.x + 0.16 * cos_t, pose.y + 0.16 * sin_t)
        pygame.draw.line(screen, WHITE, center, nose, 3)

    def _draw_status(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        panel = pygame.Rect(0, ARENA_PX, ARENA_PX, STATUS_BAR_PX)
        pygame.draw.rect(screen, PANEL_BG, panel)
        colour = ERROR_RED if self.message_is_error else DARK_GREY
        screen.blit(font.render(self.message, True, colour), (10, ARENA_PX + 8))
        screen.blit(font.render(self._telemetry_text(), True, DARK_GREY), (10, ARENA_PX + 30))
        help_text = "SPACE plan | S start/pause | R reset | C clear | ESC quit"
        screen.blit(font.render(help_text, True, GREY), (10, ARENA_PX + 50))

    def _telemetry_text(self) -> str:
        sim = self.simulation
        if sim is None:
            return f"State: {self.state.name}"
        v, omega = twist_from_wheel_speeds(sim.wheels, sim.robot.wheelbase)
        return (
            f"State: {self.state.name}  t={sim.elapsed:5.2f}s  "
            f"vL={sim.wheels.left:+.2f}  vR={sim.wheels.right:+.2f} m/s  "
            f"v={v:+.2f} m/s  w={omega:+.2f} rad/s  "
            f"wp {min(sim.follower.index + 1, len(sim.follower.waypoints))}/{len(sim.follower.waypoints)}"
        )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    pygame.init()
    screen = pygame.display.set_mode(WINDOW_SIZE)
    pygame.display.set_caption("Mobile Robot Pathfinding Simulator (A* + differential drive)")
    font = pygame.font.Font(None, 22)
    clock = pygame.time.Clock()

    robot_px = round(ROBOT_DRAW_SIZE_M * PIXELS_PER_METRE)
    app = SimulatorApp(load_robot_image(ROBOT_IMAGE_PATH, robot_px))

    running = True
    while running:
        real_dt = clock.tick(FPS) / 1000.0
        for event in pygame.event.get():
            running = app.handle_event(event) and running
        app.update(real_dt)
        app.draw(screen, font)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
