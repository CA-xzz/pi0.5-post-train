import numpy as np
import pytest

from piper_pi05.rtc_control import RTCActionTimeline
from piper_pi05.types import HardwareError


def chunk(offset=0):
    return np.repeat((np.arange(50) + offset)[:, None], 7, axis=1).astype(float)


def test_first_chunk_starts_when_ready_then_keeps_executing_during_inference():
    queue = RTCActionTimeline()
    request = queue.request(10.)
    assert request.prefix is None
    assert queue.target(10.2) is None
    assert queue.merge(chunk(), chunk(100), request, 10.3) == 0
    np.testing.assert_array_equal(queue.target(10.3), chunk()[0])
    request = queue.request(10.52)
    np.testing.assert_array_equal(request.prefix, chunk(100)[5:])
    # The old plan continues at 25 Hz while the new plan is being computed.
    np.testing.assert_array_equal(queue.target(10.59), chunk()[7])
    # Snapshot was halfway through tick 5: preserve the existing tick grid.
    assert queue.merge(chunk(200), chunk(300), request, 10.624) == 3
    np.testing.assert_array_equal(queue.target(10.624), chunk(200)[3])
    np.testing.assert_array_equal(queue.target(10.66), chunk(200)[4])


def test_stop_discards_inflight_prediction_and_reenable_starts_fresh():
    queue = RTCActionTimeline()
    queue.merge(chunk(), chunk(), queue.request(0.), 0.)
    old = queue.request(.5)
    queue.clear()
    assert queue.merge(chunk(), chunk(), old, .8) is None
    assert queue.target(.8) is None
    fresh = queue.request(.8)
    assert fresh.prefix is None
    assert queue.merge(chunk(), chunk(), fresh, 1.1) == 0


def test_prefix_and_targets_are_copies():
    queue = RTCActionTimeline()
    queue.merge(chunk(), chunk(), queue.request(0.), 0.)
    queue.request(.04).prefix[:] = -100
    queue.target(.04)[:] = -100
    assert queue.target(.04)[0] == 1
    assert queue.request(.04).prefix[0, 0] == 1


def test_old_actions_expire_even_with_long_chunk_remaining():
    queue = RTCActionTimeline()
    queue.merge(chunk(), chunk(), queue.request(0.), 0.)
    with pytest.raises(HardwareError, match="expired"):
        queue.target(1.01)
    with pytest.raises(HardwareError, match="expired"):
        queue.request(1.01)


def test_late_result_rejected():
    queue = RTCActionTimeline()
    queue.merge(chunk(), chunk(), queue.request(0.), 0.)
    request = queue.request(.5)
    with pytest.raises(HardwareError, match="execution horizon"):
        queue.merge(chunk(), chunk(), request, 1.51)


@pytest.mark.parametrize("bad", [np.zeros((49, 7)), np.full((50, 7), np.nan)])
def test_invalid_result_rejected(bad):
    queue = RTCActionTimeline()
    with pytest.raises(HardwareError, match="Invalid"):
        queue.merge(bad, chunk(), queue.request(0.), .3)


def test_late_trained_result_leaves_queue_unchanged():
    queue = RTCActionTimeline(fps=10)
    actions = np.zeros((50, 7))
    queue.merge(actions, actions, queue.request(0.), 0.)
    request = queue.request(.15)
    with pytest.raises(HardwareError, match="trained delay"):
        queue.merge(actions + 1, actions + 1, request, .41, max_delay=2)
    np.testing.assert_array_equal(queue.target(.41), actions[4])
