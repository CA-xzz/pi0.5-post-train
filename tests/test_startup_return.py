from types import SimpleNamespace
import time

import numpy as np
import pytest

from piper_pi05.cli import collect, hardware
from piper_pi05.start_pose import save_pose


@pytest.mark.parametrize('input_mode', ['keyboard', 'gamepad'])
@pytest.mark.parametrize('outcome', ['complete', 'stop', 'missing_pose', 'skip'])
def test_startup_return_without_recording(config, tmp_path, monkeypatch, input_mode, outcome):
    import piper_pi05.cli as cli
    import piper_pi05.visualization as visualization
    from piper_pi05.gamepad import GamepadMapper

    config['teleop']['mode'] = 'eef'
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    robot, cameras = hardware(config, mock=True)
    robot.opening = .003
    robot.joints[0] += .03
    target = robot.joints.copy()
    pose_path = tmp_path / 'start.json'
    if outcome != 'missing_pose':
        save_pose(robot, config, pose_path, mock=True)
    robot.joints[0] -= .03
    monkeypatch.setattr(cli, 'hardware', lambda *a: (robot, cameras))
    windows = []

    class Window:
        def __init__(self):
            self.gamepad = None
            self.recorder = None
            self.done = False
            self.first_poll = True
            self.cancelled = False
            self.saw_return = False
            self.started = time.monotonic()
            windows.append(self)

        def use_gamepad(self, index, profile):
            self.gamepad = SimpleNamespace(mapper=GamepadMapper(profile), metadata={'profile': profile})

        def poll(self, keys):
            assert time.monotonic() - self.started < 10, 'Startup workflow stalled'
            if self.gamepad:
                self.gamepad.mapper.update(keys, np.zeros(6))
            if self.done:
                return ['quit']
            if outcome == 'stop' and self.saw_return and robot.commands and not self.cancelled:
                self.cancelled = True
                return ['halt']
            if self.first_poll:
                self.first_poll = False
                # An accidental start button during startup must not record.
                return [] if outcome == 'skip' else ['toggle_record']
            return []

        def draw(self, **kwargs):
            if any('CONTROL ERROR' in line for line in kwargs.get('lines', ())):
                self.done = True

        def show_state(self, frames, sample, recorder, message, task, saving=False):
            self.recorder = recorder
            assert not recorder.recording and recorder.episode is None
            assert recorder.recording_elapsed_s == 0
            self.saw_return |= recorder.returning
            if not recorder.returning:
                if outcome == 'complete':
                    assert '启动回位完成' in message
                    np.testing.assert_allclose(robot.joints, target, atol=np.deg2rad(.5))
                    assert robot.opening <= .001
                elif outcome in ('stop', 'missing_pose'):
                    assert message.startswith('CONTROL ERROR')
                self.done = True

        def close(self):
            pass

    monkeypatch.setattr(visualization, 'LocalWindow', Window)
    args = SimpleNamespace(task='Startup test', mock=True, demo_episodes=0, input=input_mode,
                           start_pose=str(pose_path), no_startup_return=outcome == 'skip')
    assert collect(args, config) == 0
    assert windows[0].done and not robot.armed
    assert not list((tmp_path / 'dataset.raw' / 'episodes').glob('*/episode.json'))
    if outcome in ('missing_pose', 'skip'):
        assert not robot.commands
    elif outcome == 'stop':
        assert windows[0].cancelled
