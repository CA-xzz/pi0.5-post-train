import copy
import time
import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from piper_pi05.kinematics import PiperKinematics
from piper_pi05.control import CartesianJog
from piper_pi05.types import HardwareError

READY = np.array([0., 1.1228, -.28893, 0., -.74666, 1.5708])


@pytest.fixture
def kinematics(config):
    k = PiperKinematics(config['teleop'])
    yield k
    k.close()


def test_sdk_fk_and_nearby_ik_roundtrips(config, kinematics):
    from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
    sdk = C_PiperForwardKinematics(1)
    kinematics.verify_sdk_model(1)
    rng = np.random.default_rng(124)
    limits = np.asarray(config['teleop']['joint_limits_rad'])
    for q in rng.uniform(limits[:, 0] + .02, limits[:, 1] - .02, (100, 6)):
        flange = kinematics.forward(q, flange=True)
        raw = np.asarray(sdk.CalFK(q.tolist())[-1])
        assert np.linalg.norm(flange[:3, 3] - raw[:3] * .001) < .0005
        r = Rotation.from_euler('xyz', raw[3:], degrees=True).as_matrix()
        assert Rotation.from_matrix(r @ flange[:3, :3].T).magnitude() < .001
        desired = kinematics.forward(q)
        seed = q + rng.uniform(-.002, .002, 6)
        solved = kinematics.solve(desired, seed)
        assert solved is not None
        actual = kinematics.forward(solved)
        assert np.linalg.norm(actual[:3, 3] - desired[:3, 3]) < 1e-5
        assert Rotation.from_matrix(actual[:3, :3] @ desired[:3, :3].T).magnitude() < 1e-5
        assert np.max(abs(solved - seed)) < .005


@pytest.mark.parametrize('axis,key,direction', [(i, key, sign) for i, pair in enumerate(
                                               [('w', 's'), ('a', 'd'), ('y', 'h'),
                                                ('u', 'o'), ('k', 'i'), ('j', 'l')])
                                               for key, sign in zip(pair, (1, -1))])
def test_twelve_cartesian_directions_with_joint_limits(config, kinematics, axis, key, direction):
    jog = CartesianJog(config['teleop'], kinematics)
    state = np.r_[READY, .7].astype(np.float32)
    jog.reset(state)
    current = kinematics.forward(state[:6])
    target = jog.next(state, {key}, .05)
    assert jog.step_scale > 0, jog.status
    assert target.shape == (7,) and target.dtype == np.float32
    assert np.max(abs(target[:6] - state[:6])) <= config['teleop']['joint_speed_rad_s'] * .05 + 1e-6
    actual = kinematics.forward(target[:6])
    expected = current.copy()
    if axis < 3:
        expected[axis, 3] += direction * config['teleop']['translation_speed_m_s'] * .05 * jog.step_scale
    else:
        rotation = np.zeros(3)
        rotation[axis-3] = direction * config['teleop']['rotation_speed_rad_s'] * .05 * jog.step_scale
        expected[:3, :3] = Rotation.from_rotvec(rotation).as_matrix() @ current[:3, :3]
    assert np.linalg.norm(actual[:3, 3] - expected[:3, 3]) < 5e-6
    assert Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude() < 5e-6
    released = jog.next(target, set(), .05)
    np.testing.assert_array_equal(released, target)


def test_unreachable_and_invalid_pose_fail_closed(kinematics):
    pose = kinematics.forward(READY)
    pose[0, 3] = 10
    assert kinematics.solve(pose, READY) is None
    pose[0, 0] = np.nan
    with pytest.raises(HardwareError, match='rigid transform'):
        kinematics.solve(pose, READY)
    with pytest.raises(HardwareError, match='differs'):
        kinematics.verify_sdk_model(0)


def test_workspace_singularity_and_discontinuous_solution_hold(config, kinematics, monkeypatch):
    jog = CartesianJog(config['teleop'], kinematics)
    state = np.r_[READY, .7].astype(np.float32)
    monkeypatch.setattr(kinematics, 'solve', lambda *args: READY + .5)
    np.testing.assert_array_equal(jog.next(state, {'w'}, .05), state)
    assert jog.step_scale == 0 and 'blocked' in jog.status
    monkeypatch.setattr(kinematics, 'solve', lambda *args: None)
    np.testing.assert_array_equal(jog.next(state, {'j'}, .05), state)
    jog.config = copy.deepcopy(jog.config)
    jog.config['workspace_m'][0] = [-.1, .1]
    np.testing.assert_array_equal(jog.next(state, {'w'}, .05), state)


def test_gripper_is_independent_of_cartesian_motion(config, kinematics):
    jog = CartesianJog(config['teleop'], kinematics)
    state = np.r_[READY, .7].astype(np.float32)
    target = jog.next(state, {'z'}, .05)
    assert target[6] == pytest.approx(.675)
    np.testing.assert_array_equal(target[:6], state[:6])
    assert jog.next(target, {'x'}, .05)[6] == pytest.approx(.7)


@pytest.mark.parametrize('recording', [False, True])
def test_focus_loss_during_ik_cannot_send_motion(config, monkeypatch, recording):
    from test_recorder import setup
    config['teleop']['mode'] = 'eef'
    recorder, keys = setup(config)
    try:
        recorder.enable(keys)
        keys.event('down', 'w')
        if recording:
            recorder.start('Cartesian task', keys)
        original = recorder.jog.next
        def release(*args):
            result = original(*args)
            keys.event('focus_lost')
            return result
        monkeypatch.setattr(recorder.jog, 'next', release)
        count = len(recorder.robot.commands)
        _, _, observation = recorder.tick(keys)
        assert observation is None and len(recorder.robot.commands) == count
        assert not recorder.recording and not recorder.robot.armed
    finally:
        recorder.close()


def test_watchdog_can_stop_while_native_solver_is_busy(config, monkeypatch):
    from test_recorder import setup
    config['teleop']['mode'] = 'eef'
    recorder, keys = setup(config)
    try:
        recorder.enable(keys)
        keys.event('down', 'w')
        def slow_solve(*args):
            time.sleep(.35)
            assert not recorder.robot.armed
            return None
        monkeypatch.setattr(recorder.jog.kinematics, 'solve', slow_solve)
        with pytest.raises(HardwareError, match='watchdog'):
            recorder.tick(keys)
    finally:
        recorder.close()


def test_direction_release_during_ik_holds_without_ending_recording(config, monkeypatch):
    from test_recorder import setup
    config['teleop']['mode'] = 'eef'
    recorder, keys = setup(config)
    try:
        recorder.enable(keys)
        keys.event('down', 'w')
        recorder.start('Cartesian task', keys)
        original = recorder.jog.next
        def release(*args):
            result = original(*args)
            keys.event('up', 'w')
            return result
        monkeypatch.setattr(recorder.jog, 'next', release)
        _, _, observation = recorder.tick(keys)
        assert observation is not None
        np.testing.assert_allclose(observation.action[:6], observation.state[:6], atol=1e-5)
        assert recorder.robot.armed and recorder.recording
    finally:
        recorder.close()


def test_cartesian_recording_saves_actual_absolute_targets(config):
    from test_recorder import setup
    from piper_pi05.validator import load_dataset, validate_dataset
    config['teleop']['mode'] = 'eef'
    recorder, keys = setup(config)
    sent = []
    try:
        recorder.enable(keys)
        keys.event('down', 'w')
        recorder.start('Move TCP along X', keys)
        deadline = time.monotonic()
        ticks_per_sample = config['control_hz'] // config['fps']
        for i in range(6 * ticks_per_sample):
            time.sleep(max(0, deadline - time.monotonic()))
            _, _, observation = recorder.tick(keys)
            if i % ticks_per_sample == 0:
                sent.append(observation.action.copy())
            deadline += 1 / config['control_hz']
        recorder.halt()
        recorder.save()
    finally:
        recorder.close()
    assert validate_dataset(config['dataset_root'])['frames'] == 6
    dataset, _ = load_dataset(config['dataset_root'])
    for i, action in enumerate(sent):
        np.testing.assert_array_equal(dataset[i]['action'].numpy(), action)
    assert np.linalg.norm(sent[-1][:6] - sent[0][:6]) > .001
