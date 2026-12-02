import time
import pytest
from piper_pi05.mock_hardware import MockRobot
from piper_pi05.recorder import Recorder
from piper_pi05.dataset_writer import DatasetWriter, read_rows
from piper_pi05.teleop import KeyboardState
from piper_pi05.types import CameraFrame, HardwareError
import numpy as np


class MockPair:
    def __init__(self):
        self.sequence = 0
        self.fail = False
    def start(self):
        pass
    def close(self):
        pass
    def sample(self, target, require_new=True):
        if self.fail:
            raise HardwareError('Injected camera disconnect')
        self.sequence += 1
        return {name: CameraFrame(np.full((256, 256, 3), self.sequence, dtype=np.uint8), target, self.sequence)
                for name in ('image', 'image2')}


def setup(config):
    robot, cameras = MockRobot(config['robot']), MockPair()
    recorder = Recorder(robot, cameras, DatasetWriter(config), config)
    keys = KeyboardState()
    recorder.connect()
    return recorder, keys


def test_current_command_alignment_and_safety(config):
    recorder, keys = setup(config)
    try:
        recorder.tick(keys)
        assert not recorder.robot.commands
        with pytest.raises(ValueError, match='Press E'):
            recorder.start('task', keys)
        recorder.enable(keys)
        keys.event('down', 'w')
        recorder.start('task', keys)
        before = recorder.robot.joints.copy()
        _, _, observation = recorder.tick(keys)
        np.testing.assert_array_equal(observation.state[:6], before.astype(np.float32))
        np.testing.assert_array_equal(observation.action, recorder.robot.commands[-1].target)
        assert observation.robot.timestamp <= observation.command_timestamp
        assert observation.action[0] > recorder.robot.joints[0] > observation.state[0]
        def release():
            keys.event('focus_lost')
            recorder.halt('focus_lost')
        count = len(recorder.robot.commands)
        recorder.tick(keys, before_send=release)
        assert not recorder.robot.armed and not recorder.recording
        assert len(recorder.robot.commands) == count
        rows = read_rows(recorder.episode.path)
        assert len(rows) == 1
        np.testing.assert_array_equal(rows[0]['action'], observation.action)
        recorder.discard()
        assert recorder.episode is None
    finally:
        recorder.close()


def test_fault_cleanup_and_enable_released_keys(config):
    recorder, keys = setup(config)
    try:
        keys.event('down', 'w')
        with pytest.raises(ValueError, match='release movement keys'):
            recorder.enable(keys)
        keys.clear()
        recorder.enable(keys)
        recorder.start('task', keys)
        recorder.cameras.fail = True
        with pytest.raises(HardwareError):
            recorder.tick(keys)
    finally:
        recorder.close()
    assert not recorder.robot.armed and not recorder.robot.connected


@pytest.mark.parametrize('mode', ['joint', 'eef'])
def test_record_and_move_without_shift_and_ignore_shift_release(config, mode):
    config['teleop']['mode'] = mode
    recorder, keys = setup(config)
    try:
        recorder.enable(keys)
        recorder.start('No Shift required', keys)
        keys.event('down', 'w')
        _, _, observation = recorder.tick(keys)
        assert observation is not None and recorder.recording
        assert np.max(np.abs(observation.action[:6] - observation.state[:6])) > 1e-5
        keys.event('down', 'left shift')
        assert keys.event('up', 'left shift') is None
        time.sleep(.05)
        _, _, observation = recorder.tick(keys)
        assert observation is not None and recorder.recording and recorder.robot.armed
        keys.event('up', 'w')
        time.sleep(.05)
        _, _, observation = recorder.tick(keys)
        np.testing.assert_allclose(observation.action[:6], observation.state[:6], atol=1e-5)
        assert recorder.recording
    finally:
        recorder.close()


@pytest.mark.parametrize('stop_event', [('down', 'space'), ('focus_lost', None)])
def test_stop_requires_explicit_reenable_without_shift(config, stop_event):
    recorder, keys = setup(config)
    try:
        recorder.enable(keys)
        recorder.start('No Shift required', keys)
        keys.event('down', 'w')
        recorder.tick(keys)
        assert keys.event(*stop_event) == 'halt'
        recorder.halt()
        assert not recorder.recording and not recorder.robot.armed
        keys.event('focus_gained')
        count = len(recorder.robot.commands)
        keys.event('down', 'w')
        recorder.tick(keys)
        assert len(recorder.robot.commands) == count
        keys.clear()
        recorder.enable(keys)
        assert recorder.robot.armed
    finally:
        recorder.close()


@pytest.mark.parametrize('mode', ['joint', 'eef'])
@pytest.mark.parametrize('joint,value', [(1, -.08), (2, .08)])
def test_no_reachable_bounded_target_rejected_before_motor_enable(config, monkeypatch, mode, joint, value):
    config['teleop']['mode'] = mode
    recorder, keys = setup(config)
    try:
        recorder.robot.joints[joint] = value
        def unexpected_enable():
            pytest.fail('Motor enable must not run with out-of-range measured joints')
        monkeypatch.setattr(recorder.robot, 'enable', unexpected_enable)
        with pytest.raises(ValueError, match='tracking bound'):
            recorder.enable(keys)
        assert not recorder.robot.armed and not recorder.robot.commands
        # Passive preview remains usable while the operator resolves the posture.
        sample, frames, observation = recorder.tick(keys)
        assert sample.joints[joint] == value and len(frames) == 2 and observation is None
    finally:
        recorder.close()


@pytest.mark.parametrize('mode', ['joint', 'eef'])
def test_measured_q5_overshoot_does_not_interrupt_collection(config, mode):
    config['teleop']['mode'] = mode
    recorder, keys = setup(config)
    try:
        recorder.robot.joints = np.deg2rad([-2.34, 54.007, -72.263, -1.513, 69.97, 4.014])
        recorder.enable(keys)
        recorder.start('Boundary feedback regression', keys)
        # Reproduce real feedback beyond the configured boundary during recording.
        recorder.robot.joints[4] = np.deg2rad(69.97)
        sample, frames, observation = recorder.tick(keys)
        assert recorder.recording and recorder.robot.armed and observation is not None
        assert sample.joints[4] == pytest.approx(np.deg2rad(69.97))
        limits = np.asarray(config['teleop']['joint_limits_rad'])
        for command in recorder.robot.commands:
            assert np.all(command.target[:6] >= limits[:, 0] - 2e-5)
            assert np.all(command.target[:6] <= limits[:, 1] + 2e-5)
    finally:
        recorder.close()


def test_recording_timer_only_runs_during_each_episode(config, monkeypatch):
    now = [100.]
    monkeypatch.setattr('piper_pi05.recorder.time.monotonic', lambda: now[0])
    robot = MockRobot(config['robot'])
    recorder = Recorder(robot, MockPair(), DatasetWriter(config), config)
    keys = KeyboardState()
    try:
        assert recorder.recording_elapsed_s == 0
        now[0] += 20
        assert recorder.recording_elapsed_s == 0
        robot.armed = True
        recorder.start('Timer test', keys)
        assert recorder.recording_elapsed_s == 0
        now[0] += 3.5
        assert recorder.recording_elapsed_s == 3.5
        recorder.stop()
        assert recorder.recording_elapsed_s == 0
        now[0] += 60
        recorder.returning = True
        assert recorder.recording_elapsed_s == 0
        recorder.returning = False
        recorder.discard()
        robot.armed = True
        recorder.start('Second episode', keys)
        assert recorder.recording_elapsed_s == 0
        now[0] += 1.25
        assert recorder.recording_elapsed_s == 1.25
        recorder.halt('focus_lost')
        assert recorder.recording_elapsed_s == 0
    finally:
        recorder.close()
