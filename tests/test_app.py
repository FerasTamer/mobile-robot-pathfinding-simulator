"""Headless smoke tests for the Pygame front-end (uses SDL's dummy video driver)."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

import robot_astar  # noqa: E402
from robot_astar import ROBOT_IMAGE_PATH, SimState, SimulatorApp, load_robot_image  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode(robot_astar.WINDOW_SIZE)
    yield
    pygame.quit()


def click(app, cell, button=1):
    cell_px = robot_astar.ARENA_PX / robot_astar.GRID_CELLS
    pos = (int((cell[0] + 0.5) * cell_px), int((cell[1] + 0.5) * cell_px))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=pos))


def key(app, k):
    return app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k))


def test_robot_image_loads_from_any_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_robot_image(ROBOT_IMAGE_PATH, 50) is not None


def test_missing_image_returns_none_for_fallback(tmp_path):
    assert load_robot_image(tmp_path / "missing.png", 50) is None


def test_click_places_start_goal_then_obstacle_once():
    app = SimulatorApp()
    click(app, (1, 1))
    click(app, (8, 8))
    click(app, (5, 5))
    click(app, (5, 5))  # clicking an existing obstacle again changes nothing
    assert (app.start, app.goal) == ((1, 1), (8, 8))
    assert app.grid.obstacles == {(5, 5)}


def test_right_click_erases_start():
    app = SimulatorApp()
    click(app, (1, 1))
    click(app, (1, 1), button=3)
    assert app.start is None


def test_unreachable_goal_shows_error_instead_of_crashing():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 9))
    for cell in [(8, 9), (9, 8), (8, 8)]:
        click(app, cell)
    key(app, pygame.K_SPACE)
    assert app.path is None
    assert app.message_is_error
    assert "No path" in app.message


def test_full_run_reaches_goal_and_renders():
    app = SimulatorApp(robot_image=None)  # exercise the fallback drawing
    click(app, (0, 0))
    click(app, (9, 0))
    key(app, pygame.K_SPACE)
    assert app.state is SimState.READY
    key(app, pygame.K_s)
    screen = pygame.display.get_surface()
    font = pygame.font.Font(None, 22)
    for _ in range(60 * 30):
        app.update(1 / 60)
        if app.state is SimState.ARRIVED:
            break
    app.draw(screen, font)
    assert app.state is SimState.ARRIVED


def test_editing_is_blocked_while_running():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 0))
    key(app, pygame.K_SPACE)
    key(app, pygame.K_s)
    click(app, (5, 5))
    assert (5, 5) not in app.grid.obstacles
    assert app.state is SimState.RUNNING


def test_clear_resets_everything():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 0))
    click(app, (4, 4))
    key(app, pygame.K_c)
    assert app.start is None and app.goal is None and not app.grid.obstacles


def test_escape_quits():
    assert key(SimulatorApp(), pygame.K_ESCAPE) is False


def test_right_click_on_empty_cell_keeps_plan():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 0))
    key(app, pygame.K_SPACE)
    click(app, (5, 5), button=3)
    assert app.path is not None
    assert app.state is SimState.READY


def run_to_end(app, seconds=40):
    for _ in range(60 * seconds):
        app.update(1 / 60)
        if app.state is not SimState.RUNNING:
            break


@pytest.mark.parametrize("mode_key", [pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3])
def test_every_controller_drives_an_astar_plan_to_the_goal(mode_key):
    app = SimulatorApp(robot_image=None)
    click(app, (0, 9))
    click(app, (9, 0))
    for row in range(2, 10):
        click(app, (4, row))  # wall with a gap at the top forces two turns
    key(app, mode_key)
    key(app, pygame.K_SPACE)
    key(app, pygame.K_s)
    run_to_end(app)
    app.draw(pygame.display.get_surface(), pygame.font.Font(None, 22))
    assert app.state is SimState.ARRIVED, app.message


def test_switching_controller_resets_the_robot_and_keeps_the_plan():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 0))
    key(app, pygame.K_SPACE)
    key(app, pygame.K_s)
    app.update(0.2)
    key(app, pygame.K_1)
    assert app.controller_mode == "pure_pursuit"
    assert app.path is not None
    assert app.state is SimState.READY
    assert app.simulation.elapsed == 0.0
    assert "Pure Pursuit" in app.message


def test_tracking_modes_report_cross_track_error_in_telemetry():
    app = SimulatorApp()
    click(app, (0, 0))
    click(app, (9, 0))
    key(app, pygame.K_2)
    key(app, pygame.K_SPACE)
    assert "e=" in app._telemetry_text()
    key(app, pygame.K_0)
    assert "wp " in app._telemetry_text()
