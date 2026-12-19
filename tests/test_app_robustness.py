"""Robustness tests for the GUI: random input sequences must never crash or corrupt state."""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import random  # noqa: E402

import pygame  # noqa: E402
import pytest  # noqa: E402

import robot_astar  # noqa: E402
from robot_astar import SimState, SimulatorApp  # noqa: E402

KEYS = [
    pygame.K_SPACE,
    pygame.K_s,
    pygame.K_r,
    pygame.K_c,
    pygame.K_0,
    pygame.K_1,
    pygame.K_2,
    pygame.K_3,
    pygame.K_a,  # an unused key must be ignored
]


@pytest.fixture(scope="module", autouse=True)
def pygame_session():
    pygame.init()
    pygame.display.set_mode(robot_astar.WINDOW_SIZE)
    yield
    pygame.quit()


def random_event(rng: random.Random) -> pygame.event.Event:
    kind = rng.random()
    # Positions include points outside the arena (status bar and beyond).
    width, height = robot_astar.WINDOW_SIZE
    pos = (rng.randint(-20, width + 20), rng.randint(-20, height + 20))
    if kind < 0.35:
        return pygame.event.Event(pygame.KEYDOWN, key=rng.choice(KEYS))
    if kind < 0.6:
        return pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=rng.choice([1, 1, 3, 2, 4]), pos=pos)
    if kind < 0.8:
        return pygame.event.Event(pygame.MOUSEMOTION, pos=pos, rel=(0, 0), buttons=(1, 0, 0))
    return pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=pos)


def assert_consistent(app: SimulatorApp) -> None:
    assert app.start is None or app.start not in app.grid.obstacles
    assert app.goal is None or app.goal not in app.grid.obstacles
    assert app.start is None or app.start != app.goal
    if app.state is SimState.EDITING:
        assert app.path is None and app.simulation is None
    else:
        assert app.path is not None and app.reference is not None and app.simulation is not None
        assert app.path[0] == app.start and app.path[-1] == app.goal
    assert app.message  # the user always sees some guidance


@pytest.mark.parametrize("seed", range(40))
def test_random_input_never_crashes_and_keeps_state_consistent(seed):
    rng = random.Random(seed)
    app = SimulatorApp(robot_image=None)
    screen = pygame.display.get_surface()
    font = pygame.font.Font(None, 22)
    for _ in range(400):
        assert app.handle_event(random_event(rng)) is True
        app.update(rng.choice([0.0, 1 / 60, 0.1, 0.5, -0.1]))
        assert_consistent(app)
    app.draw(screen, font)


def click(app, cell, button=1):
    cell_px = robot_astar.ARENA_PX / robot_astar.GRID_CELLS
    pos = (int((cell[0] + 0.5) * cell_px), int((cell[1] + 0.5) * cell_px))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=button, pos=pos))
    app.handle_event(pygame.event.Event(pygame.MOUSEBUTTONUP, button=button, pos=pos))


def key(app, k):
    return app.handle_event(pygame.event.Event(pygame.KEYDOWN, key=k))


def planned_app():
    app = SimulatorApp()
    click(app, (1, 1))
    click(app, (8, 8))
    key(app, pygame.K_SPACE)
    assert app.state is SimState.READY
    return app


# ------------------------------------------------------------- guidance messages
def test_editing_the_map_says_the_old_plan_was_cleared():
    app = planned_app()
    click(app, (5, 5))
    assert app.state is SimState.EDITING
    assert "cleared" in app.message and "SPACE" in app.message


@pytest.mark.parametrize("action", [pygame.K_r, pygame.K_s])
def test_reset_or_start_without_plan_names_what_is_missing(action):
    app = SimulatorApp()
    key(app, action)
    assert app.message_is_error and "START" in app.message
    click(app, (1, 1))
    key(app, action)
    assert app.message_is_error and "GOAL" in app.message and "START" not in app.message
    click(app, (8, 8))
    click(app, (5, 5))
    key(app, action)
    assert app.message_is_error and "SPACE" in app.message and "place" not in app.message.lower()


def test_switching_controller_without_plan_gives_the_next_step():
    app = SimulatorApp()
    click(app, (1, 1))
    click(app, (8, 8))
    key(app, pygame.K_2)
    assert "Stanley" in app.message and "SPACE" in app.message and "START" not in app.message


def test_planning_names_the_missing_endpoint():
    app = SimulatorApp()
    click(app, (1, 1))
    key(app, pygame.K_SPACE)
    assert app.message_is_error and "GOAL" in app.message


# ------------------------------------------------------------- scenario fuzzing
SCENARIO_ACTIONS = ["run", "run", "run", "pause", "reset", "controller", "edit", "plan", "clear"]


def random_scenario(rng: random.Random) -> SimulatorApp:
    app = SimulatorApp(robot_image=None)
    cells = [(c, r) for c in range(10) for r in range(10)]
    start, goal = rng.sample(cells, 2)
    click(app, start)
    click(app, goal)
    for cell in rng.sample(cells, rng.randint(0, 30)):
        click(app, cell)
    key(app, rng.choice([pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3]))
    key(app, pygame.K_SPACE)
    return app


def apply_scenario_action(app: SimulatorApp, action: str, rng: random.Random) -> None:
    if action == "run":
        if app.state is not SimState.RUNNING:
            key(app, pygame.K_s)
        for _ in range(rng.randint(1, 900)):
            app.update(1 / 60)
    elif action == "pause":
        key(app, pygame.K_s)
    elif action == "reset":
        key(app, pygame.K_r)
    elif action == "controller":
        key(app, rng.choice([pygame.K_0, pygame.K_1, pygame.K_2, pygame.K_3]))
    elif action == "edit":
        click(app, (rng.randrange(10), rng.randrange(10)), button=rng.choice([1, 3]))
    elif action == "plan":
        key(app, pygame.K_SPACE)
    else:
        key(app, pygame.K_c)


def test_scenario_fuzzing_covers_every_state_without_crashing():
    visited = set()
    screen = pygame.display.get_surface()
    font = pygame.font.Font(None, 22)
    for seed in range(30):
        rng = random.Random(seed)
        app = random_scenario(rng)
        for _ in range(25):
            apply_scenario_action(app, rng.choice(SCENARIO_ACTIONS), rng)
            assert_consistent(app)
            visited.add(app.state)
            app.draw(screen, font)
    assert visited == set(SimState)  # the fuzzing really reached RUNNING, PAUSED and ARRIVED


def test_erasing_the_start_after_planning_asks_for_a_new_start():
    app = planned_app()
    click(app, (1, 1), button=3)
    assert app.start is None
    assert "START" in app.message and "SPACE" not in app.message


# ------------------------------------------------------------- main-loop safety net
def test_unexpected_error_is_logged_shown_and_recovered(monkeypatch, caplog):
    app = planned_app()
    key(app, pygame.K_s)

    def broken_update(real_dt):
        raise RuntimeError("simulated failure")

    monkeypatch.setattr(app, "update", broken_update)
    screen = pygame.display.get_surface()
    font = pygame.font.Font(None, 22)
    with caplog.at_level("ERROR"):
        keep_running = robot_astar.run_frame(app, [], 1 / 60, screen, font)
    assert keep_running is True  # the window stays open
    assert "simulated failure" in caplog.text  # full details go to the log
    assert app.message_is_error and "RuntimeError" in app.message
    assert app.state is SimState.EDITING and app.simulation is None  # safe state, map kept
    assert app.start == (1, 1) and app.goal == (8, 8)


def test_quit_event_still_ends_the_loop():
    app = SimulatorApp()
    screen = pygame.display.get_surface()
    font = pygame.font.Font(None, 22)
    assert robot_astar.run_frame(app, [pygame.event.Event(pygame.QUIT)], 0.0, screen, font) is False
