import numpy as np
import pytest
from piper_pi05.control import CartesianJog, quantize_target
from piper_pi05.kinematics import PiperKinematics


@pytest.fixture
def controller(config):
    kinematics = PiperKinematics(config['teleop'])
    jog = CartesianJog(config['teleop'], kinematics)
    # Valid interior posture from the real arm's feedback during investigation.
    state = np.r_[np.deg2rad([-15.571, 86.715, -52.776, 1.763, 44.763, -8.972]), .5].astype(np.float32)
    jog.reset(state)
    yield jog, state
    kinematics.close()


def test_held_key_advances_target_despite_delayed_feedback(controller, config):
    jog, state = controller
    start = jog.kinematics.forward(state[:6])[:3, 3]
    heights = []
    for _ in range(8):
        target = jog.next(state, {'y'}, .02)
        # Exercise the recorder's per-command quantization and commit.
        _, _, target = quantize_target(target, config['robot'])
        jog.reset(target)
        heights.append(jog.kinematics.forward(target[:6])[2, 3] - start[2])
    assert heights[-1] > heights[0] * 4
    assert np.min(np.diff(heights)) >= -2e-5


def test_stalled_feedback_caps_lead_without_retracting_target(controller, config):
    jog, state = controller
    start = jog.kinematics.forward(state[:6])[:3, 3]
    heights = []
    limits = np.asarray(config['teleop']['joint_limits_rad'])
    previous = state.copy()
    for _ in range(100):
        target = jog.next(state, {'y'}, .02)
        assert np.max(np.abs(target[:6] - state[:6])) <= config['teleop']['max_target_lead_rad'] + 1e-6
        assert np.max(np.abs(target[:6] - previous[:6])) <= config['teleop']['joint_speed_rad_s'] * .02 + 1e-6
        assert np.all(target[:6] >= limits[:, 0]) and np.all(target[:6] <= limits[:, 1])
        heights.append(jog.kinematics.forward(target[:6])[2, 3] - start[2])
        previous = target
    assert max(heights) > config['teleop']['translation_speed_m_s'] * .02 * 4
    assert np.min(np.diff(heights)) >= -2e-5
    released = jog.next(state, set(), .02)
    np.testing.assert_array_equal(released[:6], state[:6])


def test_direction_change_rebases_on_feedback(controller):
    jog, state = controller
    for _ in range(8):
        jog.next(state, {'y'}, .02)
    start = jog.kinematics.forward(state[:6])
    reverse = jog.next(state, {'h'}, .02)
    assert jog.kinematics.forward(reverse[:6])[2, 3] < start[2, 3]


def test_temporary_ik_failure_keeps_last_bounded_target(controller, monkeypatch):
    jog, state = controller
    for _ in range(5):
        target = jog.next(state, {'y'}, .02)
    monkeypatch.setattr(jog.kinematics, 'solve', lambda *args: None)
    blocked = jog.next(state, {'y'}, .02)
    np.testing.assert_array_equal(blocked, target)
    np.testing.assert_array_equal(jog.next(state, set(), .02)[:6], state[:6])
