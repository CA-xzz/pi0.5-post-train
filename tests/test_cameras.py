import time
import numpy as np
import pytest
from piper_pi05.cameras import CameraManager, check_sync
from piper_pi05.types import CameraFrame, HardwareError


def frames(a=10., b=10.01):
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    return {"image": CameraFrame(image, a, 0), "image2": CameraFrame(image, b, 0)}


def test_sync(config):
    check_sync(frames(), 10., config["sync"], now=10.03)


@pytest.mark.parametrize("a,b,now", [(10, 10.1, 10.1), (9, 9.01, 10), (10.2, 10.2, 10.2)])
def test_sync_rejects_old_or_misaligned(config, a, b, now):
    with pytest.raises(HardwareError):
        check_sync(frames(a, b), 10., config["sync"], now=now)


def test_repeated_content(config):
    pair = frames()
    pair["image"].repeated_content = config["sync"]["repeat_content_limit"]
    with pytest.raises(HardwareError, match="repeated image"):
        check_sync(pair, 10, config["sync"], now=10.03)


def mock_manager(config, fault_after=None):
    cameras = {n: {"backend": "mock", "device": n, "width": 64, "height": 48,
                    "fps": 30, "fault_after": fault_after} for n in ("image", "image2")}
    return CameraManager(cameras, [256, 256], config["sync"])


def test_dual_camera_processes_and_cleanup(config):
    manager = mock_manager(config)
    manager.start()
    workers = [p for p, _, _ in manager.workers.values()]
    try:
        pair = manager.sample(time.monotonic())
        assert pair["image"].rgb.shape == (256, 256, 3)
        # RGB red gradient and distinct green values identify each camera.
        assert pair["image"].rgb[0, 0, 1] == 80
        assert pair["image2"].rgb[0, 0, 1] == 160
        with pytest.raises(HardwareError, match="already used"):
            # Select the original target even if more frames arrived.
            manager.sample(pair["image"].timestamp)
    finally:
        manager.close()
    assert all(not p.is_alive() for p in workers)


def test_camera_disconnect_is_visible(config):
    manager = mock_manager(config, fault_after=8)
    try:
        manager.start()
        time.sleep(.4)
        with pytest.raises(HardwareError):
            manager.sample(time.monotonic())
    finally:
        manager.close()



def test_capture_gap_is_rejected_even_when_latest_frame_is_recent(config):
    pair = frames()
    pair['image'].capture_interval_s = .3
    pair['image'].estimated_dropped_frames = 8
    with pytest.raises(HardwareError, match='capture gap'):
        check_sync(pair, 10, config['sync'], now=10.03)
