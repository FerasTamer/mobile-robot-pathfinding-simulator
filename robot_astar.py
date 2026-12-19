"""Interactive Pygame front-end for the mobile robot pathfinding simulator.

Draw obstacles on a grid, place a start and a goal cell, plan a path with A*
and watch a differential-drive robot follow it with one of four controllers.

Controls
--------
Left click          place start, then goal, then obstacles (drag to paint obstacles)
Right click         erase a cell (drag to erase obstacles)
SPACE               plan a path with A*
S                   start / pause the robot
R                   reset the robot to the start (keeps the map and path)
C                   clear everything
0 / 1 / 2 / 3       controller: go-to-point / Pure Pursuit / Stanley / Kanayama (Lyapunov)
ESC                 quit
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable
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
from robot_sim.tracking import (
    KanayamaController,
    PurePursuitController,
    ReferencePath,
    StanleyController,
    TrackingConfig,
)
from robot_sim.tracking.live import LiveTrackingSimulation
from robot_sim.tracking.planning import path_from_cells

LOGGER = logging.getLogger(__name__)

# --- Layout -------------------------------------------------------------------
ARENA_PX = 700  # square drawing area for the grid
STATUS_BAR_PX = 96  # text panel under the grid
WINDOW_SIZE = (ARENA_PX, ARENA_PX + STATUS_BAR_PX)
FPS = 60  # render rate only; physics uses a fixed time step

# --- Environment / robot (SI units) -------------------------------------------
GRID_CELLS = 10
CELL_SIZE_M = 0.5  # 10 x 10 cells -> 5 m x 5 m arena
PIXELS_PER_METRE = ARENA_PX / (GRID_CELLS * CELL_SIZE_M)
ROBOT_PARAMS = RobotParams(wheelbase=0.30, max_wheel_speed=0.80)
CONTROLLER_CONFIG = ControllerConfig()
TRACKING_CONFIG = TrackingConfig(reference_speed=0.4)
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
REFERENCE_PATH_COLOUR = (90, 20, 110)
REFERENCE_POINT_COLOUR = (240, 110, 30)


class ControllerMode:
    """One selectable controller: its key, its label and how to build its tracker."""

    def __init__(self, label: str, factory: Callable[[ReferencePath], object] | None) -> None:
        self.label = label
        self.factory = factory  # None = the original go-to-point waypoint follower


CONTROLLER_MODES: dict[str, ControllerMode] = {
    "go_to_point": ControllerMode("Go-to-point (waypoints)", None),
    "pure_pursuit": ControllerMode("Pure Pursuit", lambda p: PurePursuitController(p, TRACKING_CONFIG)),
    "stanley": ControllerMode("Stanley", lambda p: StanleyController(p, TRACKING_CONFIG)),
    "kanayama": ControllerMode("Kanayama (Lyapunov)", lambda p: KanayamaController(p, TRACKING_CONFIG)),
}
MODE_KEYS = {
    pygame.K_0: "go_to_point",
    pygame.K_1: "pure_pursuit",
    pygame.K_2: "stanley",
    pygame.K_3: "kanayama",
}
DEFAULT_MODE = "kanayama"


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
        self.reference: ReferencePath | None = None  # smoothed path for the tracking controllers
        self.controller_mode = DEFAULT_MODE
        self.simulation: NavigationSimulation | LiveTrackingSimulation | None = None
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

    def _next_step(self) -> str:
        """What the user has to do next to get a runnable plan."""
        if self.start is None:
            return "Left click to place the START."
        if self.goal is None:
            return "Left click to place the GOAL."
        return "Press SPACE to plan a path."

    def _invalidate_plan(self) -> None:
        if self.path is not None:
            self._info(f"Map changed, so the old path was cleared. {self._next_step()}")
        self.path = None
        self.reference = None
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
            self._error(f"Cannot plan yet. {self._next_step()}")
            return
        path = astar(self.grid, self.start, self.goal)
        if path is None:
            self._invalidate_plan()
            self._error("No path found: the goal is blocked by obstacles. Edit the map.")
            return
        self.path = path
        self.reference = path_from_cells(self.grid, path)
        self._reset_robot()
        self._info(f"Path found: {len(path) - 1} moves. Press S to start the robot.")

    def _reset_robot(self) -> None:
        assert self.path is not None and self.start is not None and self.reference is not None
        start_x, start_y = self.grid.cell_center(self.start)
        # The robot starts aligned with the first leg of the path.
        start_pose = Pose(start_x, start_y, self.reference.point_at(0.0)[2])
        factory = CONTROLLER_MODES[self.controller_mode].factory
        if factory is None:
            self.simulation = NavigationSimulation(
                start_pose=start_pose,
                waypoints=path_to_waypoints(self.grid, self.path),
                robot=ROBOT_PARAMS,
                controller=CONTROLLER_CONFIG,
            )
        else:
            controller = factory(self.reference)
            self.simulation = LiveTrackingSimulation(self.reference, controller, start_pose, ROBOT_PARAMS)
        self.trail = [(start_x, start_y)]
        self.state = SimState.READY

    def select_controller(self, mode: str) -> None:
        """Switch the controller; a planned robot is reset to the start with the new one."""
        self.controller_mode = mode
        label = CONTROLLER_MODES[mode].label
        if self.path is None:
            self._info(f"Controller: {label}. {self._next_step()}")
            return
        self._reset_robot()
        self._info(f"Controller: {label}. Robot reset to start. Press S to run.")

    def reset_robot(self) -> None:
        if self.path is None:
            self._error(f"Nothing to reset: no path is planned. {self._next_step()}")
            return
        self._reset_robot()
        self._info("Robot reset to start. Press S to run.")

    def clear(self) -> None:
        self.grid.clear()
        self.start = None
        self.goal = None
        self._invalidate_plan()
        self._info("Cleared. Left click: place START, then GOAL, then obstacles.")

    def recover_from_error(self, exc: Exception) -> None:
        """Stop the run after an unexpected error and return to a safe, editable state.

        The map, start and goal are kept so the user can simply re-plan.
        """
        self.end_drag()
        self.path = None
        self.reference = None
        self.simulation = None
        self.trail = []
        self.state = SimState.EDITING
        self._error(f"Unexpected error ({type(exc).__name__}: {exc}). Run stopped; details in the console.")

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
            self._error(f"Cannot start: no path is planned. {self._next_step()}")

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
        elif key in MODE_KEYS:
            self.select_controller(MODE_KEYS[key])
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
        if not self.simulation.is_finished:
            return
        self.state = SimState.ARRIVED
        if getattr(self.simulation, "stalled", False):
            self._error(f"Controller stopped short of the goal after {self.simulation.elapsed:.2f} s.")
        else:
            self._info(f"Goal reached in {self.simulation.elapsed:.2f} s (simulated).")

    # ------------------------------------------------------------------ drawing
    def draw(self, screen: pygame.Surface, font: pygame.font.Font) -> None:
        screen.fill(WHITE)
        self._draw_cells(screen)
        self._draw_grid_lines(screen)
        self._draw_path_and_trail(screen)
        if self.simulation is not None:
            self._draw_robot(screen, self.simulation.pose)
        self._draw_reference_point(screen)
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
        is_tracking = CONTROLLER_MODES[self.controller_mode].factory is not None
        if is_tracking and self.reference is not None:
            # Tracking controllers follow the smoothed path, so draw that instead of the cell polyline.
            points = [world_to_screen(*p) for p in self.reference.points]
            pygame.draw.lines(screen, REFERENCE_PATH_COLOUR, False, points, 3)
        elif self.path and len(self.path) > 1:
            points = [world_to_screen(*self.grid.cell_center(c)) for c in self.path]
            pygame.draw.lines(screen, PURPLE, False, points, 3)
        if len(self.trail) > 1:
            pygame.draw.lines(screen, BLUE, False, [world_to_screen(*p) for p in self.trail], 2)

    def _draw_reference_point(self, screen: pygame.Surface) -> None:
        """Kanayama's virtual reference robot, drawn on top so the sprite never hides it."""
        reference_point = getattr(self.simulation, "reference_point", None)
        if reference_point is not None:
            pygame.draw.circle(screen, REFERENCE_POINT_COLOUR, world_to_screen(*reference_point), 7, 3)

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
        controller_text = (
            f"Controller [{self._mode_key_label()}]: {CONTROLLER_MODES[self.controller_mode].label}"
            "   (0 go-to-point | 1 Pure Pursuit | 2 Stanley | 3 Kanayama)"
        )
        screen.blit(font.render(controller_text, True, DARK_GREY), (10, ARENA_PX + 52))
        help_text = "SPACE plan | S start/pause | R reset | C clear | ESC quit"
        screen.blit(font.render(help_text, True, GREY), (10, ARENA_PX + 74))

    def _mode_key_label(self) -> str:
        return next(pygame.key.name(k) for k, mode in MODE_KEYS.items() if mode == self.controller_mode)

    def _telemetry_text(self) -> str:
        sim = self.simulation
        if sim is None:
            return f"State: {self.state.name}"
        v, omega = twist_from_wheel_speeds(sim.wheels, sim.robot.wheelbase)
        common = (
            f"State: {self.state.name}  t={sim.elapsed:5.2f}s  "
            f"vL={sim.wheels.left:+.2f}  vR={sim.wheels.right:+.2f}  "
            f"v={v:+.2f} m/s  w={omega:+.2f} rad/s  "
        )
        if isinstance(sim, LiveTrackingSimulation):
            return common + f"e={100 * sim.cross_track:+5.1f} cm"
        waypoints = len(sim.follower.waypoints)
        return common + f"wp {min(sim.follower.index + 1, waypoints)}/{waypoints}"


def run_frame(
    app: SimulatorApp,
    events: list[pygame.event.Event],
    real_dt: float,
    screen: pygame.Surface,
    font: pygame.font.Font,
) -> bool:
    """Process one frame. Returns False when the app should quit.

    Any unexpected exception is logged with its traceback and shown in the status
    bar; the simulator then returns to a safe editing state instead of crashing.
    """
    running = True
    try:
        for event in events:
            running = app.handle_event(event) and running
        app.update(real_dt)
    except Exception as exc:  # noqa: BLE001 - last-resort guard of the GUI loop
        LOGGER.exception("Unexpected error in the simulator loop")
        app.recover_from_error(exc)
    app.draw(screen, font)
    return running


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
        running = run_frame(app, pygame.event.get(), real_dt, screen, font)
        pygame.display.flip()
    pygame.quit()


if __name__ == "__main__":
    main()
