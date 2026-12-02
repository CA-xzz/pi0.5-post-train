"""RGB capture in separate processes, so a blocked driver cannot prevent exit."""
from collections import deque
from dataclasses import asdict
import multiprocessing as mp
import queue
import time
import zlib
import cv2
import numpy as np
from .types import CameraFrame, HardwareError


class OpenCVCamera:
    def __init__(self, config):
        self.config = config
        self.capture = None

    def open(self):
        c = self.config
        if c.get('device') is None or c.get('device') == '':
            raise HardwareError('Camera device is empty; fill image/image2 in config/keyboard.yaml')
        self.capture = cv2.VideoCapture(c["device"], cv2.CAP_V4L2)
        if not self.capture.isOpened():
            raise HardwareError(f"Cannot open camera {c['device']}")
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*c.get("fourcc", "MJPG")))
        for prop, key in [(cv2.CAP_PROP_FRAME_WIDTH, "width"),
                          (cv2.CAP_PROP_FRAME_HEIGHT, "height"), (cv2.CAP_PROP_FPS, "fps")]:
            self.capture.set(prop, c[key])
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        warmup_frames = c.get('warmup_frames', 0)
        if isinstance(warmup_frames, bool) or not isinstance(warmup_frames, int) or not 0 <= warmup_frames <= 90:
            raise ValueError('warmup_frames must be an integer in [0,90]')
        warmup_started = time.monotonic()
        for _ in range(warmup_frames):
            # D435i RGB auto-exposure needs ~2s to settle after starting the stream.
            # Discard these frames before publishing timestamps or model observations.
            self.read()
        return {"backend": "opencv_v4l2", "device": c["device"],
                "width": self.capture.get(cv2.CAP_PROP_FRAME_WIDTH),
                "height": self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT),
                "fps": self.capture.get(cv2.CAP_PROP_FPS),
                "warmup_frames": warmup_frames,
                "warmup_seconds": time.monotonic() - warmup_started,
                "timestamp_source": "host_monotonic_receive; exposure timestamp unavailable"}

    def read(self):
        before = time.monotonic()
        ok, bgr = self.capture.read()
        after = time.monotonic()
        if not ok or bgr is None or bgr.size == 0:
            raise HardwareError(f"Camera disconnected: {self.config['device']}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), after, None, "host_monotonic_receive", after - before

    def close(self):
        if self.capture is not None:
            self.capture.release()


class RealSenseCamera:
    """Uses the existing librealsense Python interface when installed."""
    def __init__(self, config):
        self.config = config
        self.pipeline = None
        self.offset = None

    def open(self):
        import pyrealsense2 as rs
        c = self.config
        if not c.get("serial"):
            raise HardwareError("A distinct RealSense serial is required for each camera")
        self.pipeline = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(str(c["serial"]))
        cfg.enable_stream(rs.stream.color, c["width"], c["height"], rs.format.rgb8, c["fps"])
        profile = self.pipeline.start(cfg)
        v = profile.get_stream(rs.stream.color).as_video_stream_profile()
        return {"backend": "realsense", "serial": c["serial"], "width": v.width(),
                "height": v.height(), "fps": v.fps(),
                "timestamp_source": "device_ms mapped to monotonic at first receive"}

    def read(self):
        before = time.monotonic()
        frame = self.pipeline.wait_for_frames(timeout_ms=1000).get_color_frame()
        received = time.monotonic()
        if not frame:
            raise HardwareError("RealSense color frame is missing")
        raw_s = frame.get_timestamp() / 1000
        if self.offset is None:
            self.offset = received - raw_s
        return (np.asanyarray(frame.get_data()).copy(), raw_s + self.offset,
                frame.get_timestamp(), str(frame.get_frame_timestamp_domain()), received - before)

    def close(self):
        if self.pipeline is not None:
            self.pipeline.stop()


def _capture_worker(config, output_size, messages, stop):
    cv2.setNumThreads(1)
    camera = None
    try:
        if config["backend"] == "opencv":
            camera = OpenCVCamera(config)
        elif config["backend"] == "realsense":
            camera = RealSenseCamera(config)
        elif config["backend"] == "mock":
            from .mock_hardware import MockCamera
            camera = MockCamera(config)
        else:
            raise ValueError(f"Unknown camera backend: {config['backend']}")
        messages.put(("status", camera.open()))
        previous_crc, repeats, sequence, previous_ts = None, 0, 0, None
        while not stop.is_set():
            rgb, stamp, raw, domain, duration = camera.read()
            if previous_ts is not None and stamp <= previous_ts:
                raise HardwareError("Camera timestamp did not advance")
            interval = None if previous_ts is None else stamp - previous_ts
            dropped = max(0, round(interval * config['fps']) - 1) if interval is not None else 0
            previous_ts = stamp
            crc = zlib.crc32(rgb.tobytes())
            repeats = repeats + 1 if crc == previous_crc else 0
            previous_crc = crc
            rgb = cv2.resize(rgb, tuple(output_size), interpolation=cv2.INTER_AREA)
            frame = CameraFrame(rgb, stamp, sequence, raw, domain, time.monotonic(), repeats, duration, interval, dropped)
            sequence += 1
            try:
                messages.put(("frame", frame), timeout=0.01)
            except queue.Full:
                # The parent keeps a time window. Discard queued old frames explicitly.
                try:
                    messages.get_nowait()
                except queue.Empty:
                    pass
    except BaseException as error:
        try:
            messages.put(("error", f"{type(error).__name__}: {error}"), timeout=0.2)
        except queue.Full:
            pass
    finally:
        if camera is not None:
            camera.close()


def check_sync(frames, target, config, now=None):
    now = time.monotonic() if now is None else now
    stamps = []
    for name, frame in frames.items():
        stamps.append(frame.timestamp)
        if frame.capture_interval_s is not None and frame.capture_interval_s > config['max_age_s']:
            raise HardwareError(f'{name}: camera capture gap exceeds limit ({frame.capture_interval_s:.3f}s)')
        if now - frame.timestamp > config["max_age_s"]:
            raise HardwareError(f"{name}: stale image ({now - frame.timestamp:.3f}s)")
        if abs(frame.timestamp - target) > config["max_skew_s"]:
            raise HardwareError(f"{name}: robot-camera skew exceeds limit")
        if frame.repeated_content >= config["repeat_content_limit"]:
            raise HardwareError(f"{name}: repeated image content ({frame.repeated_content} frames)")
    if max(stamps) - min(stamps) > config["max_pair_skew_s"]:
        raise HardwareError("Camera pair timestamps exceed synchronization limit")


class CameraManager:
    def __init__(self, cameras, output_size, sync):
        self.config, self.output_size, self.sync = cameras, output_size, sync
        self.workers = {}
        self.buffers = {name: deque(maxlen=sync["buffer_frames"]) for name in cameras}
        self.status = {}
        self.last_sequence = {}

    def start(self):
        for name, c in self.config.items():
            if c['backend'] == 'opencv' and c.get('device') in (None, ''):
                raise HardwareError(f'{name}: camera device is empty; fill config/keyboard.yaml')
            if c['backend'] == 'realsense' and not c.get('serial'):
                raise HardwareError(f'{name}: RealSense serial is empty; fill config/keyboard.yaml')
        identities = [(c["backend"], str(c.get("serial", c.get("device")))) for c in self.config.values()]
        if len(set(identities)) != len(identities):
            raise HardwareError("The two cameras must use distinct devices")
        context = mp.get_context("spawn")
        try:
            for name, config in self.config.items():
                # Keep IPC queues short even while an episode is being encoded.
                messages, stop = context.Queue(maxsize=min(8, self.sync["buffer_frames"])), context.Event()
                process = context.Process(target=_capture_worker,
                                          args=(config, self.output_size, messages, stop), daemon=True)
                process.start()
                self.workers[name] = (process, messages, stop)
            deadline = time.monotonic() + 8
            while time.monotonic() < deadline:
                self._drain()
                if all(self.buffers.values()):
                    return
                time.sleep(0.02)
            raise HardwareError("Timed out waiting for both cameras")
        except BaseException:
            self.close()
            raise

    def _drain(self):
        for name, (process, messages, _) in self.workers.items():
            while True:
                try:
                    kind, value = messages.get_nowait()
                except queue.Empty:
                    break
                if kind == "error":
                    raise HardwareError(f"{name}: {value}")
                if kind == "status":
                    self.status[name] = value
                else:
                    self.buffers[name].append(value)
            if not process.is_alive():
                raise HardwareError(f"{name}: capture process exited ({process.exitcode})")

    def sample(self, target, *, require_new=True):
        # Give an in-flight capture a bounded chance to reach the buffer at this tick.
        deadline = time.monotonic() + min(0.05, self.sync["max_skew_s"])
        while True:
            self._drain()
            try:
                return self._select(target, require_new=require_new)
            except HardwareError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.002)

    def _select(self, target, *, require_new):
        frames = {}
        for name, buffer in self.buffers.items():
            if not buffer:
                raise HardwareError(f"{name}: no image available")
            frame = min(buffer, key=lambda f: abs(f.timestamp - target))
            if require_new and frame.sequence <= self.last_sequence.get(name, -1):
                raise HardwareError(f"{name}: frame was already used")
            frames[name] = frame
        check_sync(frames, target, self.sync)
        if require_new:
            self.last_sequence.update({n: f.sequence for n, f in frames.items()})
        return frames

    def close(self):
        for process, _, stop in self.workers.values():
            stop.set()
        for process, messages, _ in self.workers.values():
            process.join(timeout=1)
            if process.is_alive():
                process.terminate()
                process.join(timeout=1)
            messages.close()
            messages.cancel_join_thread()
        self.workers.clear()


def frame_metadata(frame):
    return {k: v for k, v in asdict(frame).items() if k != "rgb"}
