import numpy as np
import pytest
from piper_pi05.gamepad import GamepadState, GamepadMapper, load_profile, shape_axis
from piper_pi05.control import JointJog
from piper_pi05.types import HardwareError


@pytest.fixture
def pad():
    state, mapper = GamepadState(), GamepadMapper(load_profile())
    assert mapper.update(state, np.zeros(6)) == []
    assert state.input_ready
    return state, mapper


def test_deadzone_and_proportional_speed():
    assert shape_axis(.14, .15, 1.7) == 0
    assert 0 < shape_axis(.4, .15, 1.7) < shape_axis(.8, .15, 1.7) < 1
    assert shape_axis(-1, .15, 1.7) == -1


def test_startup_requires_neutral_and_new_button_press():
    state, mapper = GamepadState(), GamepadMapper(load_profile())
    assert mapper.update(state, [0, -1, 0, 0, 0, 0], {'a'}) == []
    assert not state.input_ready and not state.motion.any()
    assert mapper.update(state, np.zeros(6), {'a'}) == []
    assert not state.input_ready
    assert mapper.update(state, np.zeros(6)) == []
    assert mapper.update(state, np.zeros(6), {'a'}) == ['toggle_record']
    assert mapper.update(state, np.zeros(6), {'a'}) == []


@pytest.mark.parametrize('axis,value,output,sign', [(1,-1,0,1),(0,-1,1,1),(3,-1,2,1),(2,-1,5,1),
                                                   (4,1,6,-1),(5,1,6,1)])
def test_axes_and_triggers(pad, axis, value, output, sign):
    state, mapper = pad
    a = np.zeros(6); a[axis] = value
    for _ in range(20): mapper.update(state, a)
    assert state.motion[output] == sign
    assert np.count_nonzero(state.motion) == 1
    mapper.update(state, np.zeros(6))
    assert not state.motion.any()


def test_precision_speed_for_dpad_rotation(pad):
    state, mapper = pad
    for _ in range(20):
        mapper.update(state, np.zeros(6), {'dpad_right','dpad_down','rightshoulder'})
    assert state.motion[3] > 0 and state.motion[4] > 0
    assert np.linalg.norm(state.motion[3:6]) == pytest.approx(.3)
    assert state.motion[2] == state.motion[5] == 0


def test_stop_wins_and_disconnect_focus_loss(pad):
    state, mapper = pad
    assert mapper.update(state, np.zeros(6), {'a','b','x'}) == ['halt']
    assert not state.motion.any()
    mapper.update(state, np.zeros(6))
    mapper.update(state, [0,-1,0,0,0,0])
    assert mapper.update(state, None) == ['halt']
    assert not state.input_ready and not state.motion.any()
    assert mapper.update(state, None) == []
    assert mapper.update(state, np.zeros(6), {'a'}) == []
    assert not state.input_ready
    mapper.update(state, np.zeros(6))
    assert state.event('focus_lost') == 'halt'
    assert mapper.update(state, [0,-1,0,0,0,0], {'a'}) == []
    assert not state.motion.any()
    state.event('focus_gained')
    mapper.update(state, [0,-1,0,0,0,0])
    assert not state.input_ready


def test_short_taps_and_discard_combo(pad):
    state, mapper = pad
    assert mapper.update(state, np.zeros(6), taps={'a'}) == ['toggle_record']
    assert mapper.update(state, np.zeros(6)) == []
    assert mapper.update(state, np.zeros(6), {'y'}) == ['enable']
    mapper.update(state, np.zeros(6))
    assert mapper.update(state, np.zeros(6), {'back','y'}) == ['discard']


def test_keyboard_motion_ignored_but_keyboard_stop_retained(pad):
    state, _ = pad
    state.event('down','w')
    assert not state.held
    assert state.event('down','space') == 'halt'
    assert not state.input_ready


def test_velocity_ramp_reversal_and_invalid_input(pad):
    state, mapper = pad
    mapper.update(state, [0,-1,0,0,0,0])
    assert state.motion[0] == pytest.approx(.08)
    mapper.update(state, [0,-1,0,0,0,0])
    assert state.motion[0] == pytest.approx(.16)
    mapper.update(state, [0,1,0,0,0,0])
    assert state.motion[0] == 0
    mapper.update(state, [0,1,0,0,0,0])
    assert state.motion[0] < 0
    assert mapper.update(state, [0,np.nan,0,0,0,0]) == ['halt']
    assert not state.motion.any()


def test_analog_joint_path_and_validation(config):
    jog = JointJog(config['teleop'])
    q = np.array([0,.3,-.3,0,0,0,.5], dtype=np.float32)
    motion = np.array([.25,0,0,0,0,0,-.5])
    target = jog.next(q, set(), .02, motion=motion)
    assert target[0] == pytest.approx(.25 * config['teleop']['joint_speed_rad_s'] * .02)
    assert target[6] == pytest.approx(.5 - .5 * config['teleop']['gripper_speed_s'] * .02)
    np.testing.assert_allclose(jog.next(q, set(), .02, motion=np.zeros(7))[:6], q[:6])
    with pytest.raises(HardwareError): jog.next(q, set(), .02, motion=[2]*7)


def test_enable_and_record_require_neutral(config):
    from piper_pi05.recorder import Recorder
    from piper_pi05.mock_hardware import MockRobot
    from piper_pi05.dataset_writer import DatasetWriter
    from test_recorder import MockPair
    state = GamepadState()
    robot = MockRobot(config['robot'])
    recorder = Recorder(robot, MockPair(), DatasetWriter(config), config)
    try:
        with pytest.raises(ValueError, match='松开摇杆'): recorder.enable(state)
        robot.armed = True
        with pytest.raises(ValueError, match='松开摇杆'): recorder.start('task', state)
        assert recorder.episode is None
    finally: recorder.close()


class VirtualPad:
    """Exercise the actual SDL event/axis path without a physical controller."""
    def __init__(self, pg):
        import ctypes
        from pathlib import Path
        from pygame._sdl2 import controller
        self.pg = pg
        controller.init()
        paths = list((Path(pg.__file__).parent.parent / 'pygame.libs').glob('libSDL2-2*.so*'))
        if not paths:
            pytest.skip('SDL shared library not available for virtual controller test')
        self.sdl = ctypes.CDLL(str(paths[0]))
        signatures = {
            'SDL_JoystickAttachVirtual': ([ctypes.c_int]*4, ctypes.c_int),
            'SDL_JoystickDetachVirtual': ([ctypes.c_int], ctypes.c_int),
            'SDL_JoystickOpen': ([ctypes.c_int], ctypes.c_void_p),
            'SDL_JoystickClose': ([ctypes.c_void_p], None),
            'SDL_JoystickSetVirtualAxis': ([ctypes.c_void_p, ctypes.c_int, ctypes.c_int16], ctypes.c_int),
            'SDL_JoystickSetVirtualButton': ([ctypes.c_void_p, ctypes.c_int, ctypes.c_uint8], ctypes.c_int),
        }
        for name, (args, result) in signatures.items():
            method = getattr(self.sdl, name); method.argtypes = args; method.restype = result
        self.index = self.sdl.SDL_JoystickAttachVirtual(1, 6, 15, 1)
        assert self.index >= 0
        self.handle = self.sdl.SDL_JoystickOpen(self.index)
        assert self.handle
        pg.event.pump()

    def axis(self, index, value):
        assert self.sdl.SDL_JoystickSetVirtualAxis(self.handle, index, value) == 0
        self.pg.event.pump()

    def tap(self, button):
        assert self.sdl.SDL_JoystickSetVirtualButton(self.handle, button, 1) == 0
        self.pg.event.pump()
        assert self.sdl.SDL_JoystickSetVirtualButton(self.handle, button, 0) == 0
        self.pg.event.pump()

    def detach(self):
        if self.index is not None:
            self.sdl.SDL_JoystickDetachVirtual(self.index)
            self.index = None

    def close(self):
        self.sdl.SDL_JoystickClose(self.handle)
        self.detach()


def test_real_sdl_mapping_short_tap_motion_and_unplug(monkeypatch):
    import time
    from piper_pi05.visualization import LocalWindow
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
    window = LocalWindow()
    device = VirtualPad(window.pg)
    try:
        window.use_gamepad(device.index)
        state = GamepadState()
        window.poll(state)
        assert state.input_ready
        device.tap(0)
        assert window.poll(state) == ['toggle_record']
        assert window.poll(state) == []
        device.axis(1, -32768)
        time.sleep(.02)
        window.poll(state)
        assert state.motion[0] > 0 and state.motion_frame == 'base' and not state.input_neutral
        device.axis(1, 0)
        window.poll(state)
        assert not state.motion.any()
        device.detach()
        assert 'halt' in window.poll(state)
        assert not state.motion.any() and not state.input_ready
    finally:
        device.close()
        window.close()


@pytest.mark.parametrize('cancel', [None, 'b', 'disconnect'])
def test_gamepad_record_return_save_uses_existing_pipeline(config, tmp_path, monkeypatch, cancel):
    import time
    import json
    from types import SimpleNamespace
    from piper_pi05.cli import collect
    from piper_pi05.visualization import LocalWindow
    from piper_pi05.mock_hardware import MockRobot
    from piper_pi05.start_pose import save_pose
    from piper_pi05.validator import validate_dataset
    import piper_pi05.visualization as visualization
    monkeypatch.setenv('SDL_VIDEODRIVER', 'dummy')
    monkeypatch.setenv('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS', '1')
    config['teleop']['mode'] = 'eef'
    for name in config['cameras']:
        config['cameras'][name] = {'backend': 'mock', 'device': name, 'width': 64, 'height': 48, 'fps': 30}
    pose_path = tmp_path / 'start.json'
    reference = MockRobot(config['robot'])
    save_pose(reference, config, pose_path, mock=True)
    windows = []

    class ScriptedWindow(LocalWindow):
        def __init__(self):
            super().__init__()
            self.virtual = VirtualPad(self.pg)
            self.phase, self.recorder = 'neutral', None
            self.started = time.monotonic()
            self.return_frames = None
            self.saw_return = False
            self.cancel_sent = False
            windows.append(self)

        def use_gamepad(self, index=0, profile=None):
            super().use_gamepad(self.virtual.index, profile)

        def poll(self, keys):
            assert time.monotonic() - self.started < 20, self.phase
            r = self.recorder
            if self.phase == 'neutral' and keys.input_ready:
                self.virtual.tap(0)
                self.phase = 'record'
            elif self.phase == 'record' and r is not None and r.recording:
                self.virtual.axis(1, -16000)
                self.phase = 'move'
            elif self.phase == 'move' and r.episode.count >= 4:
                self.virtual.axis(1, 0)
                self.virtual.tap(0)
                self.phase = 'return'
            elif self.phase == 'return' and r is not None and r.returning:
                self.saw_return = True
                assert not r.recording
                if self.return_frames is None: self.return_frames = r.episode.count
                assert r.episode.count == self.return_frames
                if cancel and r.robot.armed and not self.cancel_sent:
                    if cancel == 'b': self.virtual.tap(1)
                    else: self.virtual.detach()
                    self.cancel_sent = True
            elif self.phase == 'save' and keys.input_ready:
                self.virtual.tap(2)
                self.phase = 'saving'
            elif self.phase == 'saving' and r.episode is None:
                self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                self.phase = 'done'
            return super().poll(keys)

        def show_state(self, frames, robot, recorder, message, task, saving=False):
            self.recorder = recorder
            if self.phase == 'return' and self.saw_return and not recorder.returning:
                assert not recorder.robot.armed
                if cancel:
                    assert self.cancel_sent and 'cancelled' in message
                    assert not recorder.recording
                    self.pg.event.post(self.pg.event.Event(self.pg.QUIT))
                    self.phase = 'done'
                else:
                    assert recorder.robot.opening <= .001
                    self.phase = 'save'
            super().show_state(frames, robot, recorder, message, task, saving)

        def close(self):
            self.virtual.close()
            super().close()

    monkeypatch.setattr(visualization, 'LocalWindow', ScriptedWindow)
    args = SimpleNamespace(task='Gamepad pick and place', batch_size=1, mock=True, input='gamepad', no_startup_return=True,
                           demo_episodes=0, start_pose=str(pose_path))
    assert collect(args, config) == 0
    assert windows[0].phase == 'done' and windows[0].saw_return
    if not cancel:
        result = validate_dataset(config['dataset_root'])
        assert result['episodes'] == 1 and result['frames'] == windows[0].return_frames
    raw = tmp_path / 'dataset.raw' / 'episodes'
    meta = json.loads(next(raw.glob('*/episode.json')).read_text())
    assert meta['input_device']['type'] == 'sdl_gamepad'
    assert meta['input_device']['profile']['layout'] == 'agilex'
    assert meta['input_device']['upstream']['commit'] == 'aa00c80e100d687a5f4a386b79b83ece06b3a30f'
    assert meta['state'] == ('pending' if cancel else 'approved')
    rows = [json.loads(line) for line in next(raw.glob('*/observations.jsonl')).read_text().splitlines()]
    assert np.linalg.norm(np.array(rows[-1]['action'][:6]) - rows[0]['action'][:6]) > .0001


def test_analog_speed_changes_keep_cartesian_progress_under_feedback_lag(config):
    from piper_pi05.kinematics import PiperKinematics
    from piper_pi05.control import CartesianJog
    kinematics = PiperKinematics(config['teleop'])
    try:
        jog = CartesianJog(config['teleop'], kinematics)
        state = np.r_[np.deg2rad([-15.571,86.715,-52.776,1.763,44.763,-8.972]), .5].astype(np.float32)
        initial = kinematics.forward(state[:6])[2,3]
        heights = []
        for magnitude in np.linspace(.5, 1., 8):
            motion = np.array([0,0,magnitude,0,0,0,0])
            target = jog.next(state, set(), .02, motion=motion)
            heights.append(kinematics.forward(target[:6])[2,3] - initial)
            assert np.max(np.abs(target[:6]-state[:6])) <= config['teleop']['max_target_lead_rad'] + 1e-6
        assert heights[-1] > heights[0] * 4
        assert np.min(np.diff(heights)) > -2e-5
        np.testing.assert_array_equal(jog.next(state,set(),.02,motion=np.zeros(7))[:6], state[:6])
    finally:
        kinematics.close()


def test_analog_release_during_solve_uses_measured_hold(config, monkeypatch):
    from test_recorder import setup
    from piper_pi05.gamepad import GamepadState, GamepadMapper
    config['teleop']['mode'] = 'eef'
    recorder, _ = setup(config)
    keys = GamepadState()
    mapper = GamepadMapper(load_profile())
    try:
        mapper.update(keys,np.zeros(6))
        recorder.enable(keys)
        recorder.start('Analog release',keys)
        keys.motion[0] = .8
        original = recorder.jog.next
        def release(*args, **kwargs):
            target = original(*args, **kwargs)
            keys.motion[:] = 0
            return target
        monkeypatch.setattr(recorder.jog,'next',release)
        _, _, observation = recorder.tick(keys)
        np.testing.assert_allclose(observation.action[:6],observation.state[:6],atol=1e-5)
        assert recorder.recording
    finally:
        recorder.close()
