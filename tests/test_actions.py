import numpy as np
import pytest
from piper_pi05.control import JointJog, quantize_target, vector7, state_vector, KEY_PAIRS
from piper_pi05.config import validate_config
from piper_pi05.types import HardwareError
from conftest import observation


@pytest.mark.parametrize('index,pair', list(enumerate(KEY_PAIRS)))
def test_jog_keys_hold_and_release(config, index, pair):
    jog = JointJog(config['teleop'])
    state = np.array([0., .3, -.3, 0, 0, 0, .5], dtype=np.float32)
    for key, direction in zip(pair, (1, -1)):
        jog.reset(state)
        target = jog.next(state, {key}, .05)
        step = config['teleop']['joint_speed_rad_s'] * .05
        assert target[index] == pytest.approx(state[index] + direction * step)
        held = jog.next(state, {key}, .05)
        assert held[index] == pytest.approx(state[index] + direction * step * 2)
        released = jog.next(state, set(), .05)
        assert released[index] == state[index]
    jog.reset(state)
    np.testing.assert_allclose(jog.next(state, set(pair), .05), state)


def test_limits_lead_gripper_and_workspace(config):
    jog = JointJog(config['teleop'])
    state = np.array([2.617, .3, -.3, 0, 0, 0, .5], dtype=np.float32)
    for _ in range(50):
        target = jog.next(state, {'w', 'a', 'z'}, .05)
    assert target[0] <= 2.61791
    assert target[1] - state[1] <= .050001
    assert target[6] == 0
    for _ in range(50):
        target = jog.next(state, {'x'}, .05)
    assert target[6] == 1
    with pytest.raises(HardwareError, match='workspace'):
        jog.next(state, {'w'}, .05, lambda q: [2, 0, 0])
    with pytest.raises(HardwareError, match='watchdog'):
        jog.next(state, {'w'}, 1)


def test_contract_quantization_and_gripper(config):
    obs = observation(0)
    np.testing.assert_array_equal(state_vector(obs.robot, config['robot']), obs.state)
    joints, opening, target = quantize_target([.00123456, .3, -.3, 0, 0, 0, .3333333], config['robot'])
    assert target.dtype == np.float32 and target.shape == (7,)
    np.testing.assert_allclose(target[:6], np.deg2rad(joints * .001), atol=1e-8)
    assert target[6] == pytest.approx(opening / (config['robot']['gripper_open_m'] * 1e6))
    assert quantize_target([0, .3, -.3, 0, 0, 0, 0], config['robot'])[1] == 0
    assert quantize_target([0, .3, -.3, 0, 0, 0, 1], config['robot'])[1] == round(config['robot']['gripper_open_m'] * 1e6)
    for invalid in ([0] * 8, [np.nan] * 7, [0] * 6 + [1.1]):
        with pytest.raises(HardwareError):
            vector7(invalid)


def test_unknown_control_mode_rejected(config):
    config['teleop']['mode'] = 'unknown'
    with pytest.raises(ValueError, match='teleop.mode'):
        validate_config(config)


@pytest.mark.parametrize('opening', [.07, .10])
def test_full_gripper_travel_matches_configured_hardware(config, opening):
    config['robot']['gripper_open_m'] = opening
    validate_config(config)
    jog = JointJog(config['teleop'])
    state = np.array([0., .3, -.3, 0, 0, 0, 0.], dtype=np.float32)
    for _ in range(125):
        target = jog.next(state, {'x'}, .02)
    _, raw_opening, actual = quantize_target(target, config['robot'])
    assert raw_opening == round(opening * 1e6)
    assert actual[6] == 1.
    sample = observation(0).robot
    sample.opening_m = opening
    assert state_vector(sample, config['robot'])[6] == 1.
