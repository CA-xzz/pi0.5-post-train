from types import SimpleNamespace
import json
import time

import numpy as np
import pytest


@pytest.mark.parametrize('input_mode', ['keyboard', 'gamepad'])
@pytest.mark.parametrize('cancel', [False, True])
def test_discard_returns_without_recording_or_restoring_episode(config, tmp_path, monkeypatch, input_mode, cancel):
    import piper_pi05.cli as cli
    import piper_pi05.visualization as visualization
    from piper_pi05.gamepad import GamepadMapper
    from piper_pi05.start_pose import save_pose

    config['teleop']['mode'] = 'eef'
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    robot, cameras = cli.hardware(config, mock=True)
    robot.opening = .003
    robot.joints[0] += .03
    target = robot.joints.copy()
    pose_path = tmp_path / 'start.json'
    save_pose(robot, config, pose_path, mock=True)
    robot.joints[0] -= .03
    monkeypatch.setattr(cli, 'hardware', lambda *a: (robot, cameras))
    windows = []

    class Window:
        def __init__(self):
            self.gamepad = None
            self.recorder = None
            self.phase = 'start'
            self.saw_return = False
            self.cancelled = False
            self.started = time.monotonic()
            windows.append(self)

        def use_gamepad(self, index, profile):
            self.gamepad = SimpleNamespace(mapper=GamepadMapper(profile), metadata={'profile': profile})

        def poll(self, keys):
            assert time.monotonic() - self.started < 10, self.phase
            if self.gamepad:
                self.gamepad.mapper.update(keys, np.zeros(6))
            if self.phase == 'start':
                self.phase = 'record'
                return ['toggle_record']
            if self.phase == 'record' and self.recorder and self.recorder.episode.count >= 2:
                self.count = self.recorder.episode.count
                self.phase = 'return'
                if self.gamepad:
                    return self.gamepad.mapper.update(keys, np.zeros(6), {'back', 'y'})
                return [keys.event('down', 'backspace')]
            if self.phase == 'return' and cancel and self.saw_return and robot.armed and not self.cancelled:
                self.cancelled = True
                return ['halt']
            return ['quit'] if self.phase == 'done' else []

        def draw(self, *args, **kwargs):
            pass

        def show_state(self, frames, sample, recorder, message, task, saving=False):
            self.recorder = recorder
            if self.phase == 'return':
                assert recorder.episode is None and not recorder.recording
                assert recorder.recording_elapsed_s == 0
                assert recorder.last_result['state'] == 'discarded'
                self.saw_return |= recorder.returning
                if not recorder.returning:
                    assert self.saw_return
                    if cancel:
                        assert self.cancelled and '片段已丢弃，回位未完成' in message
                    else:
                        assert '片段已丢弃并完成回位' in message
                        np.testing.assert_allclose(robot.joints, target, atol=np.deg2rad(.5))
                        assert robot.opening <= .001
                    self.phase = 'done'

        def close(self):
            pass

    monkeypatch.setattr(visualization, 'LocalWindow', Window)
    args = SimpleNamespace(task='Discard test', mock=True, demo_episodes=0, input=input_mode,
                           start_pose=str(pose_path), no_startup_return=True)
    assert cli.collect(args, config) == 0
    assert windows[0].phase == 'done' and not robot.armed
    raw = tmp_path / 'dataset.raw'
    episodes = list((raw / 'episodes').glob('*/episode.json'))
    assert len(episodes) == 1
    meta = json.loads(episodes[0].read_text())
    assert meta['state'] == 'discarded'
    assert meta['observations'] == windows[0].count
    assert json.loads((raw / 'manifest.json').read_text())['approved_episodes'] == []
