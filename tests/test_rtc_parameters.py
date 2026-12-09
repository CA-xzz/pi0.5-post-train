import numpy as np
import pytest

from piper_pi05.rtc_control import (RTCActionTimeline, validate_rtc_settings,
                                    DEFAULT_BLEND_STEPS, DEFAULT_REFINER_STEPS)
from piper_pi05.types import HardwareError


def queue(refiner):
    timeline = RTCActionTimeline(refiner_steps=refiner)
    assert timeline.ready_to_request(0.)
    actions = np.zeros((50, 7))
    timeline.merge(actions, actions, timeline.request(0.), .3)
    return timeline


def test_larger_refiner_requests_earlier_at_remaining_threshold():
    assert DEFAULT_REFINER_STEPS == 49
    early, later = queue(49), queue(45)
    assert not early.ready_to_request(.339)
    assert early.ready_to_request(.34)
    assert not later.ready_to_request(.499)
    assert later.ready_to_request(.5)
    assert len(early.request(.34).prefix) == 49
    assert len(later.request(.5).prefix) == 45


def test_trigger_counts_elapsed_steps_inside_new_result():
    timeline = queue(45)
    request = timeline.request(.5)
    assert timeline.merge(np.zeros((50, 7)), np.zeros((50, 7)), request, .62) == 3
    assert not timeline.ready_to_request(.699)
    assert timeline.ready_to_request(.7)
    timeline.clear()
    assert timeline.ready_to_request(.7)


def test_trigger_keeps_existing_stale_queue_timeout():
    timeline = queue(45)
    with pytest.raises(HardwareError, match="expired"):
        timeline.ready_to_request(1.31)


@pytest.mark.parametrize("refiner,blend", [(0,20),(50,20),(45,0),(45,51),(45,2.5)])
def test_invalid_steps_rejected(refiner, blend):
    with pytest.raises(ValueError):
        validate_rtc_settings(refiner, blend)


def test_blend_twenty_guides_exactly_twenty_leading_actions():
    from lerobot.policies.rtc.configuration_rtc import RTCConfig
    from lerobot.policies.rtc.modeling_rtc import RTCProcessor
    assert DEFAULT_BLEND_STEPS == 20
    weights = RTCProcessor(RTCConfig(enabled=True, execution_horizon=DEFAULT_BLEND_STEPS)).get_prefix_weights(4,20,50).numpy()
    np.testing.assert_array_equal(weights[:4], np.ones(4))
    assert ((weights[4:20] > 0) & (weights[4:20] < 1)).all()
    assert (np.diff(weights[4:20]) < 0).all()
    np.testing.assert_array_equal(weights[20:], np.zeros(30))
