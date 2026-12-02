"""The CAN receive optimization must leave every FK value unchanged."""
import numpy as np
import pytest
from piper_sdk.kinematics.piper_fk import C_PiperForwardKinematics
from piper_pi05.robot import _cache_sdk_fk


@pytest.mark.parametrize('offset', [0, 1])
def test_cached_sdk_fk_exactly_matches_original_during_motion(offset):
    original = C_PiperForwardKinematics(offset)
    cached = C_PiperForwardKinematics(offset)
    _cache_sdk_fk(cached)
    rng = np.random.default_rng(23)
    feedback, command = np.zeros(6), np.zeros(6)
    for target in rng.uniform(-1.2, 1.2, (40, 6)):
        # Joint feedback arrives in three independent pairs. Also interleave
        # command FK and repeated status/driver frames, as the SDK does.
        for pair in (slice(0, 2), slice(2, 4), slice(4, 6)):
            feedback[pair] = target[pair]
            for joints in (feedback, command, feedback, command):
                assert cached.CalFK(joints.tolist()) == original.CalFK(joints.tolist())
        command = target.copy()


def test_cache_reuses_unchanged_angles_and_isolates_mutable_results():
    fk = C_PiperForwardKinematics(1)
    calculate = fk.CalFK
    calls = []

    def counted(joints):
        calls.append(tuple(joints))
        return calculate(joints)

    fk.CalFK = counted
    _cache_sdk_fk(fk)
    feedback, command = [0.] * 6, [.1] * 6
    expected = calculate(feedback)
    first = fk.CalFK(feedback)
    first[0][0] = 999
    first.append([999] * 6)
    for _ in range(100):
        assert fk.CalFK(feedback) == expected
        fk.CalFK(command)
    assert len(calls) == 2
    feedback[0] = .001
    assert fk.CalFK(feedback) == calculate(feedback)
    assert len(calls) == 3


def test_separate_dh_instances_never_share_cached_values():
    a, b = C_PiperForwardKinematics(0), C_PiperForwardKinematics(1)
    expected_a, expected_b = a.CalFK([0.] * 6), b.CalFK([0.] * 6)
    _cache_sdk_fk(a)
    _cache_sdk_fk(b)
    assert a.CalFK([0.] * 6) == expected_a
    assert b.CalFK([0.] * 6) == expected_b
