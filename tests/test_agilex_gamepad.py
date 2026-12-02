import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from piper_pi05._vendor.gamepad_piper import pose_input, integrate_tool_pose
from piper_pi05.gamepad import GamepadMapper, GamepadState, load_profile


@pytest.mark.parametrize('axes,buttons,index,sign', [
    ([0,-1,0,0,0,0], set(), 0, 1),
    ([-1,0,0,0,0,0], set(), 1, 1),
    ([0,0,0,-1,0,0], set(), 2, 1),
    ([0,0,1,0,0,0], set(), 5, -1),
    ([0]*6, {'dpad_right'}, 3, 1),
    ([0]*6, {'dpad_left'}, 3, -1),
    ([0]*6, {'dpad_up'}, 4, -1),
    ([0]*6, {'dpad_down'}, 4, 1),
    ([0,0,0,0,1,0], set(), 6, -1),
    ([0,0,0,0,0,1], set(), 6, 1),
])
def test_fixed_base_directions(axes, buttons, index, sign):
    state = GamepadState()
    mapper = GamepadMapper(load_profile('config/gamepad_agilex.yaml'))
    mapper.update(state,np.zeros(6))
    for _ in range(20): mapper.update(state, axes, buttons)
    assert state.motion_frame == 'base'
    assert state.motion[index] == sign
    assert np.count_nonzero(state.motion) == 1
    mapper.update(state,np.zeros(6))
    assert not state.motion.any()


def test_tutorial_dpad_blocks_enable_until_released():
    state = GamepadState()
    mapper = GamepadMapper(load_profile('config/gamepad_agilex.yaml'))
    assert mapper.update(state,np.zeros(6),{'dpad_right','y'}) == []
    assert not state.input_ready
    # Opposing dpad buttons must not count as physically neutral either.
    mapper.update(state,np.zeros(6),{'dpad_right','dpad_left'})
    assert not state.input_ready
    mapper.update(state,np.zeros(6))
    assert state.input_ready
    assert mapper.update(state,np.zeros(6),{'y'}) == ['enable']


def test_tool_translation_follows_orientation_and_rotation_is_postmultiplied():
    current = np.eye(4)
    current[:3,:3] = Rotation.from_euler('z',90,degrees=True).as_matrix()
    current[:3,3] = [.2,.1,.3]
    result = integrate_tool_pose(current,[.01,0,0],[.1,0,0])
    np.testing.assert_allclose(result[:3,3],[.2,.11,.3],atol=1e-12)
    expected = current[:3,:3] @ Rotation.from_euler('x',.1).as_matrix()
    np.testing.assert_allclose(result[:3,:3],expected,atol=1e-12)
    assert not np.allclose(result[:3,:3],Rotation.from_euler('x',.1).as_matrix() @ current[:3,:3])
    np.testing.assert_allclose(current[:3,3],[.2,.1,.3])


def test_pure_upstream_input_does_not_need_sdk_or_gui():
    np.testing.assert_allclose(pose_input([.2,.3,.4,.5],(-1,1),(.7,.2)),
                               [.3,-.2,-.5,-1,-1,.4,-.5])


@pytest.mark.parametrize('frame', ['base', 'tool'])
def test_jog_produces_correct_ik_target_with_existing_bounds(config, frame):
    from piper_pi05.control import CartesianJog
    from piper_pi05.kinematics import PiperKinematics
    k = PiperKinematics(config['teleop'])
    try:
        jog = CartesianJog(config['teleop'], k)
        state = np.r_[np.deg2rad([-15.571,86.715,-52.776,1.763,44.763,-8.972]), .5].astype(np.float32)
        before = k.forward(state[:6])
        target = jog.next(state,set(),.02,motion=[.4,0,0,0,0,0,0],frame=frame)
        assert jog.step_scale > 0
        from piper_pi05.ui_text import chinese
        if frame == 'tool':
            assert '相对夹爪坐标系' in chinese(jog.status)
        displacement = [.4*config['teleop']['translation_speed_m_s']*.02*jog.step_scale,0,0]
        if frame == 'tool':
            expected = integrate_tool_pose(before,displacement,[0,0,0])
        else:
            expected = before.copy()
            expected[:3,3] += displacement
            # This posture's TCP axes differ from the base axes. Forward must
            # still move along base X, with no Y/Z drift or orientation change.
            assert not np.allclose(before[:3,:3], np.eye(3))
        after = k.forward(target[:6])
        assert np.linalg.norm(after[:3,3]-expected[:3,3]) <= config['teleop']['ik']['position_tolerance_m']
        assert Rotation.from_matrix(after[:3,:3] @ before[:3,:3].T).magnitude() <= config['teleop']['ik']['rotation_tolerance_rad']
        assert np.max(np.abs(target[:6]-state[:6])) <= config['teleop']['joint_speed_rad_s']*.02 + 1e-6
        np.testing.assert_array_equal(jog.next(state,set(),.02,motion=np.zeros(7),frame=frame)[:6],state[:6])
    finally:k.close()


def test_sdl_dpad_uses_standard_mapping_not_raw_axis_indices(monkeypatch):
    from test_gamepad import VirtualPad
    from piper_pi05.visualization import LocalWindow
    import time
    monkeypatch.setenv('SDL_VIDEODRIVER','dummy')
    monkeypatch.setenv('SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS','1')
    window = LocalWindow()
    virtual = VirtualPad(window.pg)
    try:
        window.use_gamepad(virtual.index,load_profile('config/gamepad_agilex.yaml'))
        keys = GamepadState()
        window.poll(keys)
        # SDL virtual controller button 14 = dpad right, unlike physical joystick axes.
        virtual.sdl.SDL_JoystickSetVirtualButton(virtual.handle,14,1)
        time.sleep(.02)
        window.poll(keys)
        assert keys.motion[3] > 0 and keys.motion_frame == 'base'
        virtual.sdl.SDL_JoystickSetVirtualButton(virtual.handle,14,0)
        window.poll(keys)
        assert not keys.motion.any()
    finally:
        virtual.close()
        window.close()
