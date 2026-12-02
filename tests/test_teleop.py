import time
import pytest
from piper_pi05.teleop import KeyboardState, Watchdog
from piper_pi05.mock_hardware import MockRobot
from piper_pi05.types import HardwareError


def test_key_edges_and_focus():
    keys = KeyboardState()
    assert keys.event('down', 'n') == 'toggle_record'
    assert keys.event('down', 'n') is None
    assert keys.event('up', 'n') is None
    keys.event('down', 'left shift')
    keys.event('down', 'w')
    assert keys.focused and 'w' in keys.held
    keys.event('up', 'w')
    assert 'w' not in keys.held
    assert keys.event('up', 'left shift') is None
    keys.event('down', 'left shift')
    assert keys.event('focus_lost') == 'halt'
    assert not keys.focused and not keys.held
    keys.event('down', 'w')
    assert not keys.held
    keys.event('focus_gained')
    assert keys.focused and not keys.held
    assert keys.event('down', 'escape') == 'quit'


def test_pygame_real_event_queue(monkeypatch, tmp_path):
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    from piper_pi05.visualization import LocalWindow
    window, keys = LocalWindow(), KeyboardState()
    pg = window.pg
    try:
        window.poll(keys)
        pg.event.post(pg.event.Event(pg.KEYDOWN, key=pg.K_w))
        assert window.poll(keys) == []
        assert keys.focused and 'w' in keys.held
        pg.event.post(pg.event.Event(pg.KEYUP, key=pg.K_w))
        window.poll(keys)
        assert 'w' not in keys.held
        pg.event.post(pg.event.Event(pg.WINDOWFOCUSLOST))
        assert window.poll(keys) == ['halt']
        assert not keys.focused
        from conftest import observation
        window.draw(observation(0).cameras, lines=['Mock preview test'])
        pg.image.save(window.screen, str(tmp_path / 'window.png'))
    finally:
        window.close()


def test_watchdog_stops_independently(config):
    robot = MockRobot(config['robot'])
    watchdog = Watchdog(robot, .05)
    robot.connect()
    robot.enable()
    watchdog.start()
    try:
        deadline = time.monotonic() + .5
        while robot.armed and time.monotonic() < deadline:
            time.sleep(.01)
        assert not robot.armed and robot.holds == 1
        with pytest.raises(HardwareError, match='watchdog'):
            watchdog.check()
    finally:
        watchdog.close()
