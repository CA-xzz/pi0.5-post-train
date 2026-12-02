import pytest
from piper_pi05.cli import main, configure
from piper_pi05.config import load_config
from types import SimpleNamespace


def test_mock_root_is_separate():
    args = SimpleNamespace(config=None, dataset_root=None, mock=True)
    config = configure(args)
    assert config['dataset_root'] != load_config()['dataset_root']
    assert config['cameras']['image']['device'] != config['cameras']['image2']['device']


def test_auto_motion_prohibited_on_hardware():
    assert main(['collect', '--task', 'task', '--demo-episodes', '1']) == 2


def test_obsolete_cli_removed():
    with pytest.raises(SystemExit):
        main(['check-compatibility'])
    with pytest.raises(SystemExit):
        main(['collect', '--task', 'task', '--preview'])


@pytest.mark.parametrize('control_mode', ['joint', 'eef'])
def test_complete_pygame_mock_session_save_discard_save(config, monkeypatch, control_mode, tmp_path):
    config['teleop']['mode'] = control_mode
    import time
    from piper_pi05.cli import collect
    from piper_pi05.visualization import LocalWindow
    from piper_pi05.validator import validate_dataset
    import piper_pi05.visualization as visualization
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    instances = []
    from piper_pi05.start_pose import save_pose
    from piper_pi05.mock_hardware import MockRobot
    pose_path = tmp_path / 'start.json'
    save_pose(MockRobot(config['robot']), config, pose_path, mock=True)

    class ScriptedWindow(LocalWindow):
        def __init__(self):
            super().__init__()
            self.phase = 'enable'
            self.round = 0
            self.recorder = None
            self.saving = False
            self.started = time.monotonic()
            instances.append(self)

        def tap(self, key):
            self.pg.event.post(self.pg.event.Event(self.pg.KEYDOWN, key=key))
            self.pg.event.post(self.pg.event.Event(self.pg.KEYUP, key=key))

        def poll(self, keys):
            if time.monotonic() - self.started > 20:
                self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                raise AssertionError(f'UI workflow stalled at {self.phase}')
            r = self.recorder
            if r is not None and r.returning:
                return super().poll(keys)
            if self.phase == 'enable':
                self.tap(self.pg.K_e)
                self.phase = 'record'
            elif self.phase == 'record' and r is not None and r.robot.armed:
                self.pg.event.post(self.pg.event.Event(self.pg.KEYDOWN, key=self.pg.K_w))
                self.tap(self.pg.K_n)
                self.phase = 'end'
            elif self.phase == 'end' and r is not None and r.episode is not None and r.episode.count >= 4:
                self.tap(self.pg.K_p)
                self.phase = 'decide'
            elif self.phase == 'decide' and r is not None and not r.recording:
                self.tap(self.pg.K_BACKSPACE if self.round == 1 else self.pg.K_RETURN)
                self.phase = 'wait'
            elif self.phase == 'wait' and r is not None and r.episode is None and not self.saving:
                self.round += 1
                self.phase = 'enable'
                if self.round == 3:
                    self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                    self.phase = 'done'
            return super().poll(keys)

        def show_state(self, frames, robot, recorder, message, task, saving=False):
            self.recorder, self.saving = recorder, saving
            super().show_state(frames, robot, recorder, message, task, saving)

    monkeypatch.setattr(visualization, 'LocalWindow', ScriptedWindow)
    args = SimpleNamespace(task='Pick and place', batch_size=1, mock=True, demo_episodes=0, no_startup_return=True,
                           start_pose=str(pose_path))
    assert collect(args, config) == 0
    assert instances[0].phase == 'done'
    result = validate_dataset(config['dataset_root'])
    assert result['episodes'] == 2 and result['frames'] >= 8


@pytest.mark.parametrize('failure', ['tracking', 'feedback'])
def test_control_fault_stops_but_keeps_window_and_episode(config, monkeypatch, failure):
    import time
    from piper_pi05.cli import collect
    from piper_pi05.visualization import LocalWindow
    from piper_pi05.validator import validate_dataset
    import piper_pi05.visualization as visualization
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    windows = []

    class FaultWindow(LocalWindow):
        def __init__(self):
            super().__init__()
            self.phase = 'enable'
            self.recorder = None
            self.started = time.monotonic()
            self.saw_fault = False
            windows.append(self)

        def tap(self, key):
            self.pg.event.post(self.pg.event.Event(self.pg.KEYDOWN, key=key))
            self.pg.event.post(self.pg.event.Event(self.pg.KEYUP, key=key))

        def poll(self, keys):
            assert time.monotonic() - self.started < 15, self.phase
            r = self.recorder
            if self.phase == 'enable':
                self.tap(self.pg.K_e)
                self.phase = 'record'
            elif self.phase == 'record' and r is not None and r.robot.armed:
                self.tap(self.pg.K_n)
                self.phase = 'inject'
            elif self.phase == 'inject' and r is not None and r.episode is not None and r.episode.count >= 3:
                if failure == 'tracking':
                    r.robot.joints[4] = 1.22 + .08
                else:
                    r.robot.fault_after = r.robot.reads
                self.phase = 'fault'
            elif self.phase == 'save':
                self.tap(self.pg.K_RETURN)
                self.phase = 'wait_saved'
            elif self.phase == 'wait_saved' and r.episode is None:
                self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                self.phase = 'done'
            return super().poll(keys)

        def draw(self, frames=None, *, lines=()):
            if getattr(self, 'phase', '') == 'fault' and any('CONTROL ERROR' in str(line) for line in lines):
                r = self.recorder
                assert not r.robot.armed and not r.recording
                assert r.episode is not None and r.episode.count >= 3
                self.saw_fault = True
                # Persistent feedback faults must also allow saving and quitting.
                self.phase = 'save'
            super().draw(frames, lines=lines)

        def show_state(self, frames, robot, recorder, message, task, saving=False):
            self.recorder = recorder
            super().show_state(frames, robot, recorder, message, task, saving)

    monkeypatch.setattr(visualization, 'LocalWindow', FaultWindow)
    args = SimpleNamespace(task='Pick and place', batch_size=1, mock=True, demo_episodes=0, no_startup_return=True)
    assert collect(args, config) == 0
    assert windows[0].saw_fault and windows[0].phase == 'done'
    assert validate_dataset(config['dataset_root'])['episodes'] == 1


@pytest.mark.parametrize('cancel,stop_before_n', [(None, None), ('space', None), ('focus', None),
                                                (None, 'p'), (None, 'space'), (None, 'focus')])
def test_n_toggle_returns_without_recording_return_and_remains_stoppable(config, tmp_path, monkeypatch, cancel, stop_before_n):
    import time
    import numpy as np
    from piper_pi05.cli import collect
    from piper_pi05.mock_hardware import MockRobot
    from piper_pi05.start_pose import save_pose
    from piper_pi05.visualization import LocalWindow
    from piper_pi05.validator import validate_dataset
    import piper_pi05.visualization as visualization
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    reference = MockRobot(config['robot'])
    pose_path = tmp_path / 'start.json'
    save_pose(reference, config, pose_path, mock=True)
    windows = []

    class ToggleWindow(LocalWindow):
        def __init__(self):
            super().__init__()
            self.phase = 'start'
            self.recorder = None
            self.started = time.monotonic()
            self.return_frames = None
            self.saw_return = False
            self.cancel_sent = False
            windows.append(self)

        def tap(self, key):
            self.pg.event.post(self.pg.event.Event(self.pg.KEYDOWN, key=key))
            self.pg.event.post(self.pg.event.Event(self.pg.KEYUP, key=key))

        def poll(self, keys):
            assert time.monotonic() - self.started < 20, self.phase
            r = self.recorder
            if self.phase == 'start':
                # N explicitly enables and starts a fresh episode without a separate E.
                self.tap(self.pg.K_n)
                self.phase = 'record'
            elif self.phase == 'record' and r is not None and r.recording:
                self.pg.event.post(self.pg.event.Event(self.pg.KEYDOWN, key=self.pg.K_w))
                self.phase = 'end'
            elif self.phase == 'end' and r.episode.count >= 3:
                if stop_before_n:
                    if stop_before_n == 'focus':
                        self.pg.event.post(self.pg.event.Event(self.pg.WINDOWFOCUSLOST))
                    else:
                        self.tap(self.pg.K_p if stop_before_n == 'p' else self.pg.K_SPACE)
                    self.phase = 'stopped'
                else:
                    self.tap(self.pg.K_n)
                    self.phase = 'return'
            elif self.phase == 'stopped' and not r.recording:
                assert r.episode is not None
                if stop_before_n == 'focus':
                    self.pg.event.post(self.pg.event.Event(self.pg.WINDOWFOCUSGAINED))
                self.tap(self.pg.K_n)
                self.phase = 'return'
            elif self.phase == 'return' and r is not None and r.returning:
                self.saw_return = True
                assert not r.recording
                if self.return_frames is None:
                    self.return_frames = r.episode.count
                assert r.episode.count == self.return_frames
                if cancel and r.robot.control_gripper and r.robot.armed and not self.cancel_sent:
                    if cancel == 'space':
                        self.tap(self.pg.K_SPACE)
                    else:
                        self.pg.event.post(self.pg.event.Event(self.pg.WINDOWFOCUSLOST))
                    self.cancel_sent = True
            elif self.phase == 'save':
                self.tap(self.pg.K_RETURN)
                self.phase = 'wait_saved'
            elif self.phase == 'wait_saved' and r.episode is None:
                self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                self.phase = 'done'
            return super().poll(keys)

        def show_state(self, frames, robot, recorder, message, task, saving=False):
            self.recorder = recorder
            if self.phase == 'return' and self.saw_return and not recorder.returning:
                assert not recorder.robot.armed and not recorder.recording
                assert recorder.episode.count == self.return_frames
                if cancel:
                    assert self.cancel_sent and 'cancelled' in message
                    assert recorder.robot.opening > .001
                    self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                    self.phase = 'done'
                else:
                    assert recorder.robot.opening <= .001
                    np.testing.assert_allclose(recorder.robot.joints, reference.joints, atol=np.deg2rad(.5))
                    self.phase = 'save'
            super().show_state(frames, robot, recorder, message, task, saving)

    monkeypatch.setattr(visualization, 'LocalWindow', ToggleWindow)
    args = SimpleNamespace(task='Pick and place', batch_size=1, mock=True, demo_episodes=0, start_pose=str(pose_path), no_startup_return=True)
    assert collect(args, config) == 0
    assert windows[0].saw_return and windows[0].phase == 'done'
    if not cancel:
        result = validate_dataset(config['dataset_root'])
        assert result['episodes'] == 1 and result['frames'] == windows[0].return_frames
